"""Upload web app for the Bangla plate reader.

Start it with ``python app.py`` and open the printed link
(http://127.0.0.1:7860). Every upload runs through the same pipeline as
``main.py`` - ``src.pipeline.build_components`` / ``analyze_frame`` - so the
browser, the CLI and the CSV cannot disagree about what a plate says.

The server is loopback-only, makes no network calls and serves its fonts from
``assets/fonts``: no CDN, no telemetry.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import threading
import uuid
from collections import OrderedDict
from typing import Optional

import cv2
import numpy as np
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
)

from main import PROJECT_ROOT, load_config
from src.pipeline import Components, analyze_frame, build_components
from src.utils.result_card import card as render_card
from src.utils.result_card import jpeg_bytes
from src.utils.plate_dump import save_result_card
from src.utils.plate_fields import describe

logger = logging.getLogger("plate_ocr.web")

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_ROOT, "templates"),
    static_folder=None,
)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30 MB uploads

_components: Optional[Components] = None
_components_error: Optional[str] = None
_components_lock = threading.Lock()

# Longest side of an image sent to the browser per stage. A super-resolved
# crop is otherwise a multi-MB PNG and the page crawls.
MAX_STAGE_PX = 1400

# The newest rendered cards, kept in memory so "Download JPG" hands back the
# exact pixels the page showed instead of re-running the pipeline. Bounded:
# only the last few scans are downloadable, and the file itself is also in
# the scan's output folder.
CARD_CACHE_SIZE = 8
_cards: "OrderedDict[str, tuple]" = OrderedDict()
_cards_lock = threading.Lock()


def _remember_card(token: str, filename: str, payload: bytes) -> None:
    """Keep one card for download, dropping the oldest beyond the cap."""
    with _cards_lock:
        _cards[token] = (filename, payload)
        while len(_cards) > CARD_CACHE_SIZE:
            _cards.popitem(last=False)


def _lookup_card(token: str):
    with _cards_lock:
        return _cards.get(token)

_config: Optional[dict] = None


def get_config() -> dict:
    """The project config, read once (``app.py`` and ``main.py`` share it)."""
    global _config
    if _config is None:
        _config = load_config(
            os.path.join(PROJECT_ROOT, "config", "settings.yaml")
        )
    return _config


def outputs_dir() -> str:
    """Folder every scan writes its crop, stages and reading to."""
    configured = (get_config().get("paths") or {}).get(
        "outputs_dir", "outputs"
    )
    override = os.environ.get("PLATE_OCR_OUTPUTS")
    return override or os.path.join(PROJECT_ROOT, configured)


def get_components() -> Components:
    """Build the pipeline once; every request then reuses it."""
    global _components, _components_error
    if _components is not None:
        return _components
    with _components_lock:
        if _components is None:
            try:
                _components = build_components(get_config())
                _components_error = None
            except Exception as exc:  # noqa: BLE001 - reported to the browser
                _components_error = str(exc)
                raise
    return _components


def _data_uri(
    image: Optional[np.ndarray], quality: Optional[int] = None
) -> Optional[str]:
    """Encode a BGR image as a data URI, capped at MAX_STAGE_PX.

    PNG by default (the stages are small); ``quality`` asks for a JPEG, which
    is what the full-width result card needs to stay light.
    """
    if image is None or getattr(image, "size", 0) == 0:
        return None
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > MAX_STAGE_PX:
        scale = MAX_STAGE_PX / float(longest)
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    if quality is None:
        ok, buffer = cv2.imencode(".png", image)
        mime = "image/png"
    else:
        ok, buffer = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        mime = "image/jpeg"
    if not ok:
        return None
    return f"data:{mime};base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/fonts/<path:name>")
def font(name: str):
    """Serve the bundled Bengali, UI and mono faces to the page."""
    return send_from_directory(os.path.join(PROJECT_ROOT, "assets", "fonts"), name)


@app.get("/api/status")
def status():
    ready = _components is not None
    return jsonify(
        {
            "ok": True,
            "ready": ready,
            "error": _components_error,
            "device": getattr(_components, "device", None),
            "engine": getattr(_components, "engine_label", None),
        }
    )


@app.get("/api/card/<token>")
def card_download(token: str):
    """The Pillow-rendered result card of one scan, as a JPG attachment."""
    entry = _lookup_card(token)
    if entry is None:
        return (
            jsonify({"ok": False, "error": "That card is gone; scan the photo again."}),
            404,
        )
    filename, payload = entry
    return send_file(
        io.BytesIO(payload),
        mimetype="image/jpeg",
        as_attachment=True,
        download_name=filename,
        max_age=0,
    )


@app.post("/api/analyze")
def analyze():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"ok": False, "error": "No image was uploaded."}), 400

    raw = upload.read()
    if not raw:
        return jsonify({"ok": False, "error": "That file is empty."}), 400

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(
            {"ok": False, "error": "That file is not an image the reader can open."}
        ), 400

    try:
        components = get_components()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"Pipeline unavailable: {exc}"}), 503

    try:
        analysis = analyze_frame(image, components)
    except Exception as exc:  # noqa: BLE001 - never 500 without a message
        logger.exception("Analysis failed for %s", upload.filename)
        return jsonify({"ok": False, "error": f"Analysis failed: {exc}"}), 500

    readings = analysis["readings"]
    best = max(readings, key=lambda reading: reading.confidence) if readings else None
    fields = describe(best.text if best is not None else "")

    vehicle = None
    vehicles = analysis["vehicles"]
    if vehicles:
        top = max(
            vehicles,
            key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]),
        )
        vehicle = {"label": top.label, "confidence": round(float(top.score), 3)}

    plate_crop = analysis["plate_crop"]
    enhanced = analysis["enhanced"]
    stages = [
        {
            "key": "frame",
            "title": "Frame with detections",
            "note": "green is the plate, blue is the vehicle",
            "image": _data_uri(analysis["overlay"]),
        },
        {
            "key": "crop",
            "title": "Plate crop",
            "note": (
                f"{plate_crop.shape[1]}×{plate_crop.shape[0]} px"
                if plate_crop is not None
                else "no plate box found"
            ),
            "image": _data_uri(plate_crop),
        },
        {
            "key": "ocr",
            "title": "OCR input",
            "note": "enhanced crop the readers saw",
            "image": _data_uri(enhanced if enhanced is not None else plate_crop),
        },
    ]

    record = {
        "file": upload.filename,
        "found": best is not None,
        "plate": best.text if best is not None else "",
        "confidence": round(float(best.confidence), 3) if best is not None else 0.0,
        "script": (best.script if best is not None else "") or "",
        "fields": fields,
        "vehicle": vehicle,
        "readings": [
            {
                "text": reading.text,
                "confidence": round(float(reading.confidence), 3),
                "script": reading.script,
            }
            for reading in readings
        ],
        "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "timings": {"analysis_ms": round(analysis["elapsed_ms"], 1)},
    }

    # Rendered once: the page stage, the saved file and the download use the
    # same pixels.
    elapsed = f"{analysis['elapsed_ms']:.0f} ms"
    result_card = render_card(
        analysis["work"],
        readings,
        vehicles,
        plate_crop=plate_crop,
        enhanced=enhanced if enhanced is not None else plate_crop,
        meta={
            "file": upload.filename,
            "elapsed": elapsed,
            "meta": f"{components.device} · {components.engine_label} · {elapsed}",
        },
    )
    stem = os.path.splitext(os.path.basename(upload.filename))[0] or "plate"
    card_token = uuid.uuid4().hex[:16]
    _remember_card(card_token, f"{stem}_result.jpg", jpeg_bytes(result_card))
    record["card_url"] = f"/api/card/{card_token}"
    stages.append(
        {
            "key": "card",
            "title": "Result card",
            "note": "saved as result-card.jpg",
            "image": _data_uri(result_card, quality=90),
        }
    )

    # A scan's output is one card in the outputs folder; a failed write is
    # logged, never turned into a failed request.
    try:
        saved_card = save_result_card(outputs_dir(), upload.filename, result_card)
    except Exception:  # noqa: BLE001 - storage must not break a scan
        logger.exception("Could not save the scan output")
        saved_card = None
    if saved_card is not None:
        record["saved_to"] = os.path.relpath(str(saved_card), PROJECT_ROOT)

    return jsonify(
        {
            "ok": True,
            "record": record,
            "saved_to": record.get("saved_to"),
            "stages": stages,
            "device": components.device,
            "engine": components.engine_label,
        }
    )


@app.errorhandler(413)
def too_large(_exc):
    return jsonify({"ok": False, "error": "That image is larger than 30 MB."}), 413


def run_server(host: str = "127.0.0.1", port: int = 7860) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    try:
        components = get_components()
        print(f"Pipeline ready · {components.device} · {components.engine_label}")
    except Exception as exc:  # noqa: BLE001 - the page reports it too
        print(f"Pipeline could not start: {exc}")

    # Not the generic PORT variable: some shells export PORT=0.
    final_port = int(os.environ.get("PLATE_OCR_PORT", port))
    print(f"Open http://{host}:{final_port} (Ctrl+C to stop)")
    app.run(host=host, port=final_port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    run_server()
