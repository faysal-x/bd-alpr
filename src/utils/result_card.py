"""Render one scan as a print-ready result card (JPEG).

The layout mirrors ``templates/index.html``: off-white canvas, white cards on
hairline rules, a riveted BRTA plate, the state pill, a confidence bar, the
field ledger and the three stage thumbnails.

Drawn with Pillow and the bundled faces in ``assets/fonts``, because OpenCV's
Hershey fonts cannot shape Bengali conjuncts or matras. No network access.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.debug_sheet import (
    AMBER,
    BG,
    GREEN,
    INK,
    PANEL,
    RULE,
    SOFT,
    _fit,
    _font,
    _label,
    _mixed_width,
    _to_bgr,
    _to_pil,
    draw_detections,
)
from src.utils.plate_fields import describe

logger = logging.getLogger(__name__)

# Palette copied from templates/index.html: the card and the page must not
# drift apart.
HAIR = (226, 231, 234)
PLATE = (252, 252, 251)
PLATE_EDGE = (183, 191, 196)
PLATE_INNER = (221, 226, 229)
RIVET = (179, 188, 193)
RIVET_INK = (150, 159, 164)
PLATE_HEADER_INK = (74, 86, 92)
EMPTY_INK = (194, 201, 205)
AMBER_BG = (253, 249, 243)
THUMB_BG = (244, 246, 247)

WIDTH = 1400
MARGIN = 36
GAP = 22
HEADER_H = 96
RIGHT_W = 546
ROW_H = 31
PLATE_ASPECT = 2.15
RADIUS = 8

# Bottom strip: the three stages a scan goes through, in pipeline order.
STAGE_TITLES = ("Frame with detections", "Plate crop", "OCR input")


def _panel(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    fill: Tuple[int, int, int] = PANEL,
    outline: Tuple[int, int, int] = RULE,
    width: int = 1,
    radius: int = RADIUS,
) -> None:
    """One white card on the canvas."""
    draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=width)


def _centered_x(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    fallback: Optional[ImageFont.FreeTypeFont],
    rect: Tuple[int, int, int, int],
) -> int:
    """Left x that centres text inside ``rect``."""
    width = _mixed_width(draw, text, font, fallback)
    return int(rect[0] + max(0, (rect[2] - rect[0] - width) / 2))


def _dashed_rect(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    colour: Tuple[int, int, int],
    width: int = 2,
    dash: int = 9,
    gap: int = 7,
) -> None:
    """A dashed rectangle, for the "nothing read" plate outline."""
    x1, y1, x2, y2 = rect
    for x in range(x1, x2, dash + gap):
        draw.line((x, y1, min(x + dash, x2), y1), fill=colour, width=width)
        draw.line((x, y2, min(x + dash, x2), y2), fill=colour, width=width)
    for y in range(y1, y2, dash + gap):
        draw.line((x1, y, x1, min(y + dash, y2)), fill=colour, width=width)
        draw.line((x2, y, x2, min(y + dash, y2)), fill=colour, width=width)


def _rivets(draw: ImageDraw.ImageDraw, rect: Tuple[int, int, int, int]) -> None:
    """The four corner rivets of a printed plate."""
    x1, y1, x2, y2 = rect
    for cx, cy in (
        (x1 + 16, y1 + 16),
        (x2 - 16, y1 + 16),
        (x1 + 16, y2 - 16),
        (x2 - 16, y2 - 16),
    ):
        draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=RIVET, outline=RIVET_INK)
        draw.ellipse((cx - 3, cy - 3, cx - 1, cy - 1), fill=HAIR)


def _fitting_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    sizes: Sequence[int],
    max_width: int,
    fallback: Optional[ImageFont.FreeTypeFont] = None,
) -> Tuple[ImageFont.FreeTypeFont, int]:
    """Largest Bengali bold face whose text still fits ``max_width``."""
    font = _font("bengali", sizes[-1], bold=True)
    for size in sizes:
        font = _font("bengali", size, bold=True)
        if _mixed_width(draw, text, font, fallback) <= max_width:
            return font, size
    return font, sizes[-1]


def _plate(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    header: str,
    number: str,
    state: str,
) -> None:
    """The BRTA plate: riveted card, hairline frame, header line, big serial.

    A read plate is drawn like the page's plate preview; an empty one is the
    dashed amber box the page shows when nothing was found, so the card never
    looks like it recognised something it did not.
    """
    x1, y1, x2, y2 = rect
    if state != "read":
        draw.rounded_rectangle(
            rect, radius=6, fill=AMBER_BG, outline=(217, 189, 149), width=2
        )
        _dashed_rect(draw, (x1 + 8, y1 + 8, x2 - 8, y2 - 8), (217, 189, 149), width=1)
        font = _font("ui", 19)
        text = "no registration number found"
        _label(
            draw,
            (
                int(x1 + (x2 - x1 - draw.textlength(text, font=font)) / 2),
                int(y1 + (y2 - y1) / 2 - 12),
            ),
            text,
            font,
            AMBER,
        )
        return

    draw.rounded_rectangle(rect, radius=6, fill=PLATE, outline=PLATE_EDGE, width=2)
    draw.rounded_rectangle(
        (x1 + 8, y1 + 8, x2 - 8, y2 - 8), radius=3, outline=PLATE_INNER, width=1
    )
    _rivets(draw, rect)

    inner = (x1 + 30, y1 + 24, x2 - 30, y2 - 24)
    if header:
        header_font = _font("bengali", 22)
        header_fallback = _font("ui", 20)
        _label(
            draw,
            (_centered_x(draw, header, header_font, header_fallback, inner), inner[1]),
            header,
            header_font,
            PLATE_HEADER_INK,
            fallback=header_fallback,
        )

    text = number or "—"
    fallback = _font("ui", 30)
    font, size = _fitting_font(
        draw, text, (62, 56, 50, 44, 38, 32, 27), inner[2] - inner[0], fallback
    )
    box = draw.textbbox((0, 0), text, font=font)
    top = inner[1] + 52
    height = box[3] - box[1]
    y = int(top + max(0, (inner[3] - top - height) / 2) - box[1])
    _label(
        draw,
        (_centered_x(draw, text, font, fallback, inner), y),
        text,
        font,
        INK,
        fallback=fallback,
    )


def _confidence(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    confidence: float,
    state: str,
) -> None:
    """The emerald (read) or amber (nothing read) confidence bar."""
    _panel(draw, rect)
    x1, y1, x2, _y2 = rect
    colour = GREEN if state == "read" else AMBER
    percent = int(round(max(0.0, min(1.0, confidence)) * 100))

    _label(draw, (x1 + 20, y1 + 15), "confidence", _font("mono", 12), SOFT)
    if state == "read":
        reading = f"{confidence:.2f} · {percent}%"
    else:
        reading = "—"
    font = _font("mono", 12)
    _label(
        draw,
        (x2 - 20 - int(draw.textlength(reading, font=font)), y1 + 15),
        reading,
        font,
        SOFT,
    )

    track = (x1 + 20, y1 + 44, x2 - 20, y1 + 52)
    draw.rounded_rectangle(track, radius=4, fill=HAIR)
    if percent > 0 and state == "read":
        fill_to = track[0] + max(4, int((track[2] - track[0]) * percent / 100))
        draw.rounded_rectangle(
            (track[0], track[1], fill_to, track[3]), radius=4, fill=colour
        )


def _ledger(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    rows: Sequence[Tuple[str, str, str]],
) -> None:
    """The field ledger: mono labels, Bengali values, English district name."""
    _panel(draw, rect)
    x1, y1, x2, _y2 = rect
    _label(draw, (x1 + 20, y1 + 14), "ledger", _font("mono", 12), SOFT)

    label_font = _font("mono", 12)
    value_font = _font("bengali", 16)
    value_fallback = _font("mono", 14)
    english_font = _font("mono", 12)

    y = y1 + 44
    for name, value, english in rows:
        draw.line((x1 + 20, y, x2 - 20, y), fill=HAIR, width=1)
        _label(draw, (x1 + 20, y + 8), name, label_font, SOFT)
        _label(
            draw,
            (x1 + 160, y + 6),
            value,
            value_font,
            INK,
            fallback=value_fallback,
        )
        if english:
            offset = _mixed_width(draw, value + "   ", value_font, value_fallback)
            _label(
                draw,
                (x1 + 160 + int(offset), y + 8),
                english,
                english_font,
                SOFT,
            )
        y += ROW_H


def _stage(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    rect: Tuple[int, int, int, int],
    title: str,
    note: str,
    image: Optional[np.ndarray],
) -> None:
    """One bottom-strip panel: title, thumbnail, dimension caption."""
    _panel(draw, rect)
    x1, y1, x2, y2 = rect
    _label(draw, (x1 + 16, y1 + 14), title, _font("ui", 13), SOFT)

    inner = (x1 + 16, y1 + 40, x2 - 16, y2 - 36)
    draw.rounded_rectangle(inner, radius=4, fill=THUMB_BG)
    if image is not None and getattr(image, "size", 0):
        fitted = _fit(_to_pil(image).convert("RGB"), inner[2] - inner[0], inner[3] - inner[1])
        canvas.paste(
            fitted,
            (
                inner[0] + (inner[2] - inner[0] - fitted.size[0]) // 2,
                inner[1] + (inner[3] - inner[1] - fitted.size[1]) // 2,
            ),
        )
    _label(draw, (x1 + 16, y2 - 28), note, _font("mono", 11), SOFT)


def _status_pill(
    draw: ImageDraw.ImageDraw,
    right: int,
    y: int,
    state: str,
) -> None:
    """The READ / NO PLATE READ pill, right-aligned in the header bar."""
    label = "READ" if state == "read" else "NO PLATE READ"
    font = _font("ui-bold", 12)
    text_w = int(draw.textlength(label, font=font))
    width = text_w + 40
    height = 26
    colour = GREEN if state == "read" else AMBER
    draw.rounded_rectangle(
        (right - width, y, right, y + height), radius=13, fill=colour
    )
    dot_x = right - width + 16
    draw.ellipse((dot_x - 3, y + 10, dot_x + 3, y + 16), fill=(255, 255, 255))
    _label(draw, (dot_x + 9, y + 5), label, font, (255, 255, 255))


def _dimensions(image: Optional[np.ndarray]) -> str:
    if image is None or not getattr(image, "size", 0):
        return "not found"
    return f"{image.shape[1]}×{image.shape[0]} px"


def _vehicle_label(vehicles) -> str:
    """The most prominent vehicle, as the page's ledger prints it."""
    if not vehicles:
        return "—"
    top = max(
        vehicles, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1])
    )
    return f"{top.label} {top.score:.2f}"


def card(
    image: np.ndarray,
    readings,
    vehicles=None,
    plate_crop: Optional[np.ndarray] = None,
    enhanced: Optional[np.ndarray] = None,
    meta: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """The result card for one scan, as a BGR array.

    ``readings`` are the pipeline's ``PlateReading`` objects (anything with
    ``text``, ``confidence`` and ``plate_box``); ``meta`` carries ``file``,
    ``meta`` (device · engine · elapsed), ``stamp`` and ``elapsed``. Empty
    ``readings`` renders the amber no-read card.
    """
    meta = dict(meta or {})
    best = max(readings, key=lambda reading: reading.confidence) if readings else None
    state = "read" if best is not None else "none"
    fields = describe(best.text if best is not None else "")
    elapsed = meta.get("elapsed") or "—"

    # The right column's height decides the body, so the photo gets the rest.
    plate_w = RIGHT_W - 40
    plate_h = round(plate_w / PLATE_ASPECT)
    plate_h = min(plate_h, 236)
    right_blocks = (
        ("plate", plate_h + 36),
        ("confidence", 80),
        ("ledger", 44 + ROW_H * 7 + 14),
    )
    body_h = sum(height for _, height in right_blocks) + GAP * (len(right_blocks) - 1)

    body_y = MARGIN + HEADER_H + GAP
    left_w = WIDTH - 2 * MARGIN - GAP - RIGHT_W
    right_x = MARGIN + left_w + GAP

    stage_gap = 16
    stage_w = (WIDTH - 2 * MARGIN - 2 * stage_gap) // 3
    stage_h = 286
    stage_y = body_y + body_h + GAP
    height = stage_y + stage_h + MARGIN

    canvas = Image.new("RGB", (WIDTH, height), BG)
    draw = ImageDraw.Draw(canvas)

    # ---- header bar ---------------------------------------------------
    _panel(draw, (MARGIN, MARGIN, WIDTH - MARGIN, MARGIN + HEADER_H))
    _label(
        draw,
        (MARGIN + 24, MARGIN + 18),
        "Bangla plate reader",
        _font("ui-bold", 25),
        INK,
    )
    file_line = meta.get("file", "")
    if image is not None and getattr(image, "size", 0):
        file_line = f"{file_line} · {image.shape[1]}×{image.shape[0]} px".strip(" ·")
    _label(draw, (MARGIN + 24, MARGIN + 58), file_line, _font("mono", 12), SOFT)

    right = WIDTH - MARGIN - 24
    _status_pill(draw, right, MARGIN + 20, state)
    stamp = meta.get("stamp") or datetime.now().strftime("%Y-%m-%d %H:%M")
    for i, line in enumerate((meta.get("meta", ""), stamp)):
        if not line:
            continue
        font = _font("mono", 12)
        _label(
            draw,
            (right - int(draw.textlength(line, font=font)), MARGIN + 54 + i * 18),
            line,
            font,
            SOFT,
        )

    # ---- left: the annotated photo ------------------------------------
    photo_rect = (MARGIN, body_y, MARGIN + left_w, body_y + body_h)
    _panel(draw, photo_rect)
    _label(
        draw,
        (MARGIN + 20, body_y + 16),
        "frame with detections",
        _font("mono", 12),
        SOFT,
    )
    overlay = draw_detections(image, readings or (), vehicles)
    photo_inner = (
        MARGIN + 16,
        body_y + 46,
        MARGIN + left_w - 16,
        body_y + body_h - 16,
    )
    fitted = _fit(
        _to_pil(overlay).convert("RGB"),
        photo_inner[2] - photo_inner[0],
        photo_inner[3] - photo_inner[1],
    )
    px = photo_inner[0] + (photo_inner[2] - photo_inner[0] - fitted.size[0]) // 2
    py = photo_inner[1] + (photo_inner[3] - photo_inner[1] - fitted.size[1]) // 2
    canvas.paste(fitted, (px, py))
    draw.rectangle(
        (px - 1, py - 1, px + fitted.size[0], py + fitted.size[1]),
        outline=RULE,
    )

    # ---- right column: plate, confidence, ledger -----------------------
    y = body_y
    _plate(
        draw,
        (right_x + 20, y + 18, right_x + RIGHT_W - 20, y + 18 + plate_h),
        fields.get("header") or "",
        fields.get("number") or "",
        state,
    )
    y += plate_h + 36 + GAP

    _confidence(draw, (right_x, y, right_x + RIGHT_W, y + 80), float(best.confidence) if best is not None else 0.0, state)
    y += 80 + GAP

    district = fields.get("district") or "—"
    rows = (
        ("district", district, fields.get("district_en") or ""),
        ("metro", fields.get("metro") or "—", ""),
        ("series", fields.get("series") or "—", ""),
        ("number", fields.get("number") or "—", ""),
        ("script", (getattr(best, "script", "") if best is not None else "") or "—", ""),
        ("vehicle", _vehicle_label(vehicles), ""),
        ("took", elapsed, ""),
    )
    _ledger(draw, (right_x, y, right_x + RIGHT_W, y + 44 + ROW_H * 7 + 14), rows)

    # ---- bottom strip: the three stages --------------------------------
    stages = (
        ("Frame with detections", _dimensions(image), overlay),
        ("Plate crop", _dimensions(plate_crop), plate_crop),
        (
            "OCR input",
            _dimensions(enhanced if enhanced is not None else plate_crop),
            enhanced if enhanced is not None else plate_crop,
        ),
    )
    for index, (title, note, stage_image) in enumerate(stages):
        x = MARGIN + index * (stage_w + stage_gap)
        _stage(
            canvas,
            draw,
            (x, stage_y, x + stage_w, stage_y + stage_h),
            title,
            note,
            stage_image,
        )

    return _to_bgr(canvas)


def jpeg_bytes(image: np.ndarray, quality: int = 95) -> bytes:
    """Encode a rendered card as JPEG bytes (empty bytes if encoding fails)."""
    ok, buffer = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    return buffer.tobytes() if ok else b""


def write_card(path: str, quality: int = 95, **kwargs) -> bool:
    """Render a card and write it as a JPEG; never raise for a report image."""
    try:
        payload = jpeg_bytes(card(**kwargs), quality=quality)
        if not payload:
            return False
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        Path(path).write_bytes(payload)
        return True
    except Exception as exc:  # noqa: BLE001 - a report image must not fail a run
        logger.error("Could not write the result card %s: %s", path, exc)
        return False
