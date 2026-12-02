"""Write a scan's result card, and optionally its stage images, to disk.

``save_result_card`` writes ``<stem>_result.jpg`` straight into the outputs
folder: one card per scan, no per-scan folder. ``save_reading_run`` keeps the
staged layout for callers that want the crops and the record - numbered stage
images (``01-frame.jpg`` ... ``04-ocr-input.png``), ``reading.json`` and
``reading.txt`` under ``<base>/<timestamp>-<file>/``.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Stages written in pipeline order: (file name, key in the record).
STAGE_FILES = (
    ("01-frame.jpg", "overlay"),
    ("02-plate-crop.png", "plate_crop"),
    ("03-whole-plate.png", "rectified"),
    ("04-ocr-input.png", "ocr_input"),
    ("result-card.jpg", "card"),
)


def _safe_stem(name: str) -> str:
    """A file name that is safe as a folder name, without its extension."""
    stem = Path(name or "plate").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    return stem[:48] or "plate"


def _write_image(folder: Path, name: str, image: Optional[np.ndarray]) -> bool:
    """Write one stage image; an absent or empty stage is simply skipped."""
    if image is None or getattr(image, "size", 0) == 0:
        return False
    try:
        return bool(cv2.imwrite(str(folder / name), image))
    except Exception as exc:  # noqa: BLE001 - one bad stage must not lose the rest
        logger.error("Could not write %s: %s", name, exc)
        return False


def _summary(record: Dict) -> str:
    """The record as a short, readable text file."""
    fields = record.get("fields") or {}

    def line(label: str, value) -> str:
        text = str(value) if value not in (None, "") else "-"
        return f"{label:<12} {text}"

    lines = [
        line("File", record.get("file", "")),
        line("Plate", record.get("plate", "")),
        line("Confidence", record.get("confidence", "")),
        line("Script", record.get("script", "")),
        line("Header", fields.get("header", "")),
        line("District", fields.get("district", "")),
        line("Series", fields.get("series", "")),
        line("Number", fields.get("number", "")),
    ]
    vehicle = record.get("vehicle") or {}
    if vehicle:
        lines.append(line("Vehicle", vehicle.get("label", "")))
    timings = record.get("timings") or {}
    if timings:
        lines.append(line("Analysis", f"{timings.get('analysis_ms', '')} ms"))
    stages = record.get("stages") or []
    if stages:
        lines.append("")
        lines.append("Stages")
        lines.extend(f"  {stage}" for stage in stages)
    return "\n".join(lines) + "\n"


def save_result_card(
    base_dir,
    source_name: str,
    card: Optional[np.ndarray],
    quality: int = 95,
) -> Optional[Path]:
    """Write one scan's result card straight into ``base_dir``.

    The web app keeps no per-scan folder: ``outputs/`` holds the cards and
    nothing else, one ``<stem>_result.jpg`` per scan. A second scan of the same
    file gets ``<stem>_result-2.jpg`` instead of overwriting the first.
    """
    if card is None or getattr(card, "size", 0) == 0:
        return None
    base = Path(base_dir)
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Could not create %s: %s", base, exc)
        return None

    stem = _safe_stem(source_name)
    path = base / f"{stem}_result.jpg"
    suffix = 1
    while path.exists():
        suffix += 1
        path = base / f"{stem}_result-{suffix}.jpg"
    try:
        ok = cv2.imwrite(
            str(path), card, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
    except Exception as exc:  # noqa: BLE001 - one bad write must not fail a scan
        logger.error("Could not write the result card: %s", exc)
        return None
    if not ok:
        return None
    logger.info("Result card saved: %s", os.path.relpath(path))
    return path


def save_reading_run(
    base_dir,
    source_name: str,
    *,
    overlay: Optional[np.ndarray] = None,
    plate_crop: Optional[np.ndarray] = None,
    rectified: Optional[np.ndarray] = None,
    ocr_input: Optional[np.ndarray] = None,
    card: Optional[np.ndarray] = None,
    record: Optional[Dict] = None,
) -> Optional[Path]:
    """Write one scan's stages and reading under ``base_dir``.

    Returns the folder it wrote, or None when nothing could be written. The
    folder name carries the time and the uploaded file's name, so scans of the
    same photo stay apart.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = _safe_stem(source_name)
    base = Path(base_dir)
    folder = base / f"{stamp}-{stem}"
    suffix = 1
    while folder.exists():
        suffix += 1
        folder = base / f"{stamp}-{stem}-{suffix}"

    try:
        folder.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        logger.error("Could not create %s: %s", folder, exc)
        return None

    images = {
        "overlay": overlay,
        "plate_crop": plate_crop,
        "rectified": rectified,
        "ocr_input": ocr_input,
        "card": card,
    }
    saved: Dict[str, str] = {}
    for name, key in STAGE_FILES:
        if _write_image(folder, name, images.get(key)):
            saved[key] = name

    # No record means the caller wants the images only: the web app keeps the
    # result card and nothing else, so there is no reading to write.
    if record is not None:
        payload = dict(record)
        payload["stages"] = list(saved.values())
        payload["saved_to"] = str(folder)
        try:
            with open(folder / "reading.json", "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            with open(folder / "reading.txt", "w", encoding="utf-8") as handle:
                handle.write(_summary(payload))
        except OSError as exc:
            logger.error("Could not write the reading in %s: %s", folder, exc)
    logger.info("Scan saved: %s", os.path.relpath(folder))
    return folder
