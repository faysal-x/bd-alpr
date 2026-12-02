"""Render what the pipeline saw: detections, plate crop, OCR input, reading.

This is the picture ``main.py`` writes next to the CSV and the one the web page
builds its result view from, so both show the same four panels:

    1. the frame with vehicle and plate boxes
    2. the plate crop the reader worked on
    3. that crop after enhancement (what the OCR actually saw)
    4. the recognised text, its confidence and the parsed BRTA fields

Text is drawn with Pillow and a real Bengali font, because OpenCV's Hershey
fonts cannot shape Bengali conjuncts and matras.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.plate_fields import describe

BG = (233, 236, 238)
PANEL = (255, 255, 255)
RULE = (201, 208, 212)
INK = (20, 24, 26)
SOFT = (92, 102, 108)
GREEN = (14, 107, 74)
AMBER = (169, 106, 18)
BLUE = (40, 82, 120)

WIDTH = 1600
PAD = 32
GAP = 22
HEADER = 108

_FONT_CANDIDATES: Dict[str, Sequence[str]] = {
    "bengali": ("assets/fonts/bengali-sans.ttf",),
    "bengali-serif": ("assets/fonts/bengali-serif.ttf",),
    "ui": ("assets/fonts/latin-ui.otf", "assets/fonts/latin-ui.ttf"),
    "ui-bold": ("assets/fonts/latin-ui-bold.otf", "assets/fonts/latin-ui-bold.ttf"),
    "mono": ("assets/fonts/mono.ttf",),
}


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def _font(kind: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load a bundled font, falling back to Pillow's default if absent."""
    for candidate in _FONT_CANDIDATES.get(kind, ()):
        path = Path(candidate)
        if not path.is_absolute():
            path = _project_root() / path
        if path.is_file():
            font = ImageFont.truetype(str(path), size)
            if bold:
                try:
                    font.set_variation_by_name("Bold")
                except Exception:  # noqa: BLE001 - not a variable font
                    pass
            return font
    return ImageFont.load_default(size)


def _to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _fit(image: Image.Image, box_w: int, box_h: int) -> Image.Image:
    """Scale the image to fit the box, keeping its aspect ratio."""
    width, height = image.size
    if width <= 0 or height <= 0:
        return image
    scale = min(box_w / width, box_h / height)
    return image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.LANCZOS,
    )


_BENGALI_RANGE = (0x0980, 0x09FF)


def _is_bengali(char: str) -> bool:
    return _BENGALI_RANGE[0] <= ord(char) <= _BENGALI_RANGE[1]


def _runs(text: str):
    """Split text into (is_bengali, chunk) runs, one face per script.

    The bundled Bengali faces carry the Bengali block only, so the ASCII
    hyphen and Latin words inside a reading ("ঢাকা মেট্রো-গ", "829 ms") have
    to be drawn with the Latin face or they come out as empty boxes.
    """
    runs = []
    for char in text:
        flag = _is_bengali(char)
        if runs and runs[-1][0] == flag:
            runs[-1][1].append(char)
        else:
            runs.append((flag, [char]))
    return [(flag, "".join(chars)) for flag, chars in runs]


def _mixed_width(draw, text, font, fallback=None) -> float:
    """Pixel width of text drawn with a per-script fallback face."""
    if fallback is None:
        return draw.textlength(text, font=font)
    return sum(
        draw.textlength(chunk, font=font if flag else fallback)
        for flag, chunk in _runs(text)
    )


def _label(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    background: Optional[Tuple[int, int, int]] = None,
    fallback: Optional[ImageFont.FreeTypeFont] = None,
) -> None:
    """Draw text, optionally over a background, with a per-script fallback."""
    if not text:
        return
    x, y = xy
    if background is not None:
        cursor = x
        left = top = 10 ** 6
        right = bottom = -10 ** 6
        for flag, chunk in (_runs(text) if fallback is not None else [(True, text)]):
            face = font if fallback is None or flag else fallback
            box = draw.textbbox((cursor, y), chunk, font=face)
            left, top = min(left, box[0]), min(top, box[1])
            right, bottom = max(right, box[2]), max(bottom, box[3])
            cursor += draw.textlength(chunk, font=face)
        draw.rectangle(
            (left - 4, top - 2, right + 4, bottom + 2), fill=background
        )

    if fallback is None:
        draw.text((x, y), text, font=font, fill=fill)
        return
    cursor = x
    for flag, chunk in _runs(text):
        face = font if flag else fallback
        draw.text((cursor, y), chunk, font=face, fill=fill)
        cursor += draw.textlength(chunk, font=face)


def draw_detections(image: np.ndarray, readings, vehicles=None) -> np.ndarray:
    """Frame with the vehicle boxes and every recognised plate marked."""
    pil = _to_pil(image).convert("RGB")
    draw = ImageDraw.Draw(pil)
    height = pil.size[1]
    thick = max(2, round(min(pil.size) / 240))

    for vehicle in vehicles or ():
        box = _box(vehicle.box, pil.size)
        draw.rectangle(box, outline=BLUE, width=max(1, thick - 1))
        size = max(12, round(height / 46))
        _label(
            draw,
            (box[0] + 4, max(0, box[1] + 3)),
            f"{vehicle.label} {vehicle.score:.2f}",
            _font("ui", size),
            (255, 255, 255),
            BLUE,
        )

    size = max(13, round(height / 34))
    bengali = _font("bengali", size, bold=True)
    for reading in readings:
        box = _box(reading.plate_box, pil.size)
        draw.rectangle(box, outline=GREEN, width=thick)
        text = f"{reading.text} {reading.confidence:.2f}".strip()
        _label(
            draw,
            (box[0], max(0, box[1] - size - 8)),
            text,
            bengali,
            (255, 255, 255),
            GREEN,
            fallback=_font("ui", size),
        )
    return _to_bgr(pil)


def _box(box, size) -> Tuple[int, int, int, int]:
    """Clamp a box into the image so Pillow never draws outside the canvas."""
    width, height = size
    x1, y1, x2, y2 = (int(v) for v in box)
    return (
        max(0, min(x1, width - 1)),
        max(0, min(y1, height - 1)),
        max(0, min(x2, width - 1)),
        max(0, min(y2, height - 1)),
    )


def _panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    origin: Tuple[int, int],
    size: Tuple[int, int],
    title: str,
    image: Optional[np.ndarray] = None,
    empty_text: str = "nothing to show",
) -> None:
    """One white panel with a title and, when given, an image fitted inside."""
    x, y = origin
    width, height = size
    draw.rounded_rectangle(
        (x, y, x + width, y + height), radius=8, fill=PANEL, outline=RULE
    )
    _label(draw, (x + 24, y + 18), title, _font("ui", 19), SOFT)

    inner = (x + 24, y + 54, width - 48, height - 84)
    if inner[2] <= 0 or inner[3] <= 0:
        return
    if image is None or getattr(image, "size", 0) == 0:
        _label(
            draw,
            (x + 24, y + height // 2),
            empty_text,
            _font("ui", 17),
            SOFT,
        )
        return

    pil = _fit(_to_pil(image).convert("RGB"), inner[2], inner[3])
    canvas.paste(
        pil,
        (
            inner[0] + (inner[2] - pil.size[0]) // 2,
            inner[1] + (inner[3] - pil.size[1]) // 2,
        ),
    )


def _wrap(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    fallback: Optional[ImageFont.FreeTypeFont] = None,
) -> list:
    """Break a reading into lines that fit the width, on spaces."""
    lines, current = [], ""
    for word in (text or "").split():
        trial = f"{current} {word}".strip()
        if _mixed_width(draw, trial, font, fallback) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _reading_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    origin: Tuple[int, int],
    size: Tuple[int, int],
    readings,
    meta: Dict[str, str],
) -> None:
    """The right-hand panel: text, confidence bar and parsed fields."""
    x, y = origin
    width, height = size
    draw.rounded_rectangle(
        (x, y, x + width, y + height), radius=8, fill=PANEL, outline=RULE
    )
    _label(draw, (x + 24, y + 18), "Reading", _font("ui", 19), SOFT)

    best = max(readings, key=lambda r: r.confidence) if readings else None
    colour = GREEN if best is not None else AMBER
    chip_text = "read" if best is not None else "no plate"
    chip_font = _font("ui", 16)
    chip_w = int(draw.textlength(chip_text, font=chip_font)) + 24
    draw.rounded_rectangle(
        (x + 24, y + 56, x + 24 + chip_w, y + 86), radius=15, fill=colour
    )
    _label(
        draw,
        (x + 36, y + 62),
        chip_text,
        chip_font,
        (255, 255, 255),
    )

    text = best.text if best is not None else "no plate read"
    font = _font("bengali", 44, bold=True)
    latin = _font("ui", 38)
    text_y = y + 104
    for line in _wrap(draw, text, font, width - 48, latin)[:2]:
        _label(draw, (x + 24, text_y), line, font, INK, fallback=latin)
        text_y += 54

    confidence = best.confidence if best is not None else 0.0
    bar_y = text_y + 12
    bar_w = width - 48
    draw.rounded_rectangle(
        (x + 24, bar_y, x + 24 + bar_w, bar_y + 10), radius=5, fill=RULE
    )
    if confidence > 0:
        draw.rounded_rectangle(
            (x + 24, bar_y, x + 24 + int(bar_w * min(confidence, 1.0)), bar_y + 10),
            radius=5,
            fill=colour,
        )
    _label(
        draw,
        (x + 24, bar_y + 18),
        f"confidence {confidence:.2f}",
        _font("mono", 15),
        SOFT,
    )

    fields = describe(best.text if best is not None else "")
    rows = [
        ("district", fields["district"] or "—"),
        ("metro", fields["metro"] or "—"),
        ("series", fields["series"] or "—"),
        ("number", fields["number"] or "—"),
        ("script", (best.script if best is not None else "") or "—"),
        ("vehicle", meta.get("vehicle", "—")),
        ("took", meta.get("elapsed", "—")),
    ]
    label_font, value_font = _font("mono", 15), _font("mono", 16)
    row_y = bar_y + 52
    for name, value in rows:
        if row_y + 24 > y + height - 16:
            break
        draw.text((x + 24, row_y), name, font=label_font, fill=SOFT)
        _label(
            draw,
            (x + 156, row_y),
            str(value),
            _font("bengali", 16),
            INK,
            fallback=value_font,
        )
        row_y += 27


def sheet(
    image: np.ndarray,
    readings,
    vehicles=None,
    plate_crop: Optional[np.ndarray] = None,
    enhanced: Optional[np.ndarray] = None,
    meta: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """The four-panel debug view for one image, as a BGR array."""
    meta = dict(meta or {})
    cell_w = (WIDTH - 2 * PAD - GAP) // 2
    cell_h = int(cell_w * 0.60)

    canvas = Image.new(
        "RGB", (WIDTH, HEADER + cell_h * 2 + GAP + PAD // 2), BG
    )
    draw = ImageDraw.Draw(canvas)

    _label(
        draw,
        (PAD, 28),
        meta.get("title", "প্লেট পাঠক"),
        _font("bengali", 30, bold=True),
        INK,
        fallback=_font("ui-bold", 24),
    )
    _label(
        draw,
        (PAD, 68),
        meta.get("file", ""),
        _font("mono", 16),
        SOFT,
    )
    right = meta.get("meta", "")
    if right:
        offset = int(draw.textlength(right, font=_font("mono", 16)))
        _label(draw, (WIDTH - PAD - offset, 40), right, _font("mono", 16), SOFT)

    overlay = draw_detections(image, readings, vehicles)
    best = max(readings, key=lambda r: r.confidence) if readings else None
    crop_note = ""
    if plate_crop is not None and getattr(plate_crop, "size", 0):
        crop_note = f" · {plate_crop.shape[1]}×{plate_crop.shape[0]}"

    top = HEADER
    _panel(
        canvas,
        draw,
        (PAD, top),
        (cell_w, cell_h),
        "1 · Frame with detections",
        overlay,
    )
    _panel(
        canvas,
        draw,
        (PAD + cell_w + GAP, top),
        (cell_w, cell_h),
        f"2 · Plate crop{crop_note}",
        plate_crop,
        "no plate box found",
    )
    _panel(
        canvas,
        draw,
        (PAD, top + cell_h + GAP),
        (cell_w, cell_h),
        "3 · OCR input (enhanced crop)",
        enhanced if enhanced is not None else plate_crop,
        "no plate box found",
    )
    _reading_panel(
        canvas,
        draw,
        (PAD + cell_w + GAP, top + cell_h + GAP),
        (cell_w, cell_h),
        readings,
        {
            **meta,
            "vehicle": _vehicle_label(vehicles),
            "elapsed": meta.get("elapsed", "—"),
        },
    )
    if best is None:
        # Nothing was read: the plate crop panel says so, no need to shout.
        pass
    return _to_bgr(canvas)


def _vehicle_label(vehicles) -> str:
    if not vehicles:
        return "—"
    top = max(
        vehicles, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1])
    )
    return f"{top.label} {top.score:.2f}"


def write_sheet(path: str, **kwargs) -> bool:
    """Render the sheet and write it; never raise for a display-only image."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        return bool(cv2.imwrite(path, sheet(**kwargs)))
    except Exception:  # noqa: BLE001 - a debug image must not fail a run
        return False
