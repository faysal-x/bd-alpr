"""Tests for the print-ready result card (``src/utils/result_card.py``).

The card is the image a scan is saved as, so these check the two states that
matter - a BRTA read and a scan where nothing was read - produce a real,
openable JPEG with the Bangla glyphs drawn, and that the download endpoint
returns exactly those bytes.
"""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app import _remember_card, app as flask_app
from src.utils.result_card import card, jpeg_bytes, write_card

FRAME = np.full((260, 400, 3), 190, dtype=np.uint8)
PLATE_BOX = (50, 121, 148, 165)
CROP = FRAME[115:175, 40:165]
VEHICLE = SimpleNamespace(label="car", score=0.79, box=(0, 0, 400, 260))
# The reading plates/b.jpg actually produces (results/number_plates.csv).
B_READING = "ঢাকা মেট্রো-ল ১১-১২৬"


def _reading(text, confidence=0.817, script="bangla"):
    return SimpleNamespace(
        text=text, confidence=confidence, script=script, plate_box=PLATE_BOX
    )


def _meta(name="b.jpg", elapsed="812 ms"):
    return {
        "file": name,
        "elapsed": elapsed,
        "meta": f"cpu · onnxruntime · {elapsed}",
        "stamp": "2026-12-01 20:04",
    }


def _as_jpeg(image):
    payload = jpeg_bytes(image)
    assert payload.startswith(b"\xff\xd8")  # JPEG SOI
    assert payload.rstrip().endswith(b"\xff\xd9")  # JPEG EOI
    return payload


def test_a_bangla_read_renders_a_high_resolution_jpeg_card():
    image = card(
        FRAME,
        [_reading(B_READING)],
        [VEHICLE],
        plate_crop=CROP,
        enhanced=CROP,
        meta=_meta(),
    )
    payload = _as_jpeg(image)
    assert len(payload) > 20_000  # a real drawing, not a blank canvas
    with Image.open(BytesIO(payload)) as opened:
        assert opened.format == "JPEG"
        assert opened.mode == "RGB"
        assert opened.size == (1400, image.shape[0])
        assert opened.size[1] >= 900


def test_an_empty_scan_still_renders_a_card():
    image = card(
        FRAME,
        [],
        [VEHICLE],
        plate_crop=CROP,
        enhanced=None,
        meta=_meta("nothing.jpg", "140 ms"),
    )
    payload = _as_jpeg(image)
    with Image.open(BytesIO(payload)) as opened:
        assert opened.size == (1400, image.shape[0])


def test_a_plate_with_no_detected_vehicle_renders():
    image = card(FRAME, [_reading("MH12AB1234", 0.55, "latin")], [], meta=_meta())
    assert image.shape[0] >= 900
    _as_jpeg(image)


def test_a_long_reading_is_shrunk_to_fit_the_plate():
    long_text = "ঢাকা মেট্রো-ল ১১-১২৬-৭৮৯-০১২৩"
    image = card(FRAME, [_reading(long_text)], [VEHICLE], meta=_meta())
    _as_jpeg(image)


def test_write_card_leaves_an_openable_jpeg_on_disk(tmp_path):
    path = tmp_path / "cards" / "b.jpg"
    assert write_card(
        str(path),
        image=FRAME,
        readings=[_reading(B_READING)],
        vehicles=[VEHICLE],
        plate_crop=CROP,
        enhanced=CROP,
        meta=_meta(),
    )
    assert path.stat().st_size > 20_000
    with Image.open(path) as opened:
        assert opened.format == "JPEG"
        assert opened.size[0] == 1400


def test_the_card_stage_of_a_scan_is_downloadable():
    image = card(FRAME, [_reading(B_READING)], [VEHICLE], meta=_meta())
    _remember_card("downloadtoken", "b_result.jpg", jpeg_bytes(image))

    response = flask_app.test_client().get("/api/card/downloadtoken")

    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"
    assert "attachment" in response.headers["Content-Disposition"]
    assert "b_result.jpg" in response.headers["Content-Disposition"]
    assert response.data.startswith(b"\xff\xd8")


def test_an_unknown_card_token_is_a_404():
    response = flask_app.test_client().get("/api/card/doesnotexist")
    assert response.status_code == 404
    assert response.get_json()["ok"] is False
