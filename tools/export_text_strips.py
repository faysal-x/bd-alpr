#!/usr/bin/env python3
"""Export real Bangla plate **text lines** from Datasets/ for CTC training.

LPDB-A ships plate crops annotated with one box per glyph, but the class ids
carry no text. ``data/raw_real/lpdb_a_class_map.json`` maps those ids to the
Bengali strings BRTA prints (digits, ``মেট্রো``, class letters, district
names), so a plate's transcription can be rebuilt exactly: group the glyph
boxes into printed lines, order them left to right, and join the tokens.

Hyphens are printed on the plate but were never annotated, so they are
inserted by the BRTA layout rule (district/class block, then a two-digit
series, then the four-digit number). What a strip's label contains is exactly
what the recognizer is asked to produce at inference time.

    python tools/export_text_strips.py --dry-run     # counts only
    python tools/export_text_strips.py               # write Datasets/text_rec
    python tools/export_text_strips.py --zip         # ... and text_rec.zip
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
BENGALI_DIGITS = "০১২৩৪৫৬৭৮৯"
DIGIT_IDS = {str(i) for i in range(10)}
METRO_ID, DISTRICT_MIN, DISTRICT_MAX = "10", 35, 99

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass
class Glyph:
    class_id: str
    token: str
    box: Box

    @property
    def centre_y(self) -> float:
        return (self.box[1] + self.box[3]) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# transcription
# --------------------------------------------------------------------------

def token_kind(token: str) -> str:
    """``digit`` (০-৯), ``letter`` (one code point) or ``word`` (district/metro)."""
    if token and all(char in BENGALI_DIGITS for char in token):
        return "digit"
    if len(token) == 1:
        return "letter"
    return "word"


def join_tokens(tokens: Sequence[str]) -> str:
    """Join one line's glyph tokens into BRTA spelling.

    * district -> class letter, and class letter -> digits: ``-``
      (``খুলনা মেট্রো-ল``, ``ল-১১-১৯৭৪``)
    * district -> district/metro: a space (``খুলনা মেট্রো``)
    * digits: concatenated, with ``-`` after the two-digit series
      (``১২-৩৫৪৬``)
    """
    out, digits, previous = "", 0, None
    for token in tokens:
        kind = token_kind(token)
        if previous is None:
            sep = ""
        elif kind == "digit" and previous in ("letter", "word"):
            sep = "-"
        elif kind == "letter" and previous == "word":
            sep = "-"
        elif kind == "word" and previous == "word":
            sep = " "
        elif kind == "digit" and previous == "digit":
            sep = "-" if digits == 2 else ""
        elif kind == "letter" and previous == "letter":
            sep = ""
        else:
            sep = " "
        out += sep + token
        digits = digits + 1 if kind == "digit" else 0
        previous = kind
    return out


def group_lines(glyphs: List[Glyph]) -> List[List[Glyph]]:
    """Cluster glyphs into printed lines by vertical overlap, top first.

    Centres alone split a tilted line: the tall boxes of a leaning plate drift
    further than half a glyph height. Two glyphs share a line when their
    vertical spans overlap, which survives that drift.
    """
    lines: List[List[Glyph]] = []
    for glyph in sorted(glyphs, key=lambda g: g.centre_y):
        for line in lines:
            top = max(min(g.box[1] for g in line), glyph.box[1])
            bottom = min(max(g.box[3] for g in line), glyph.box[3])
            if bottom <= top:
                continue
            overlap = (bottom - top) / min(
                min(g.box[3] - g.box[1] for g in line), glyph.height
            )
            if overlap >= 0.45:
                line.append(glyph)
                break
        else:
            lines.append([glyph])
    lines.sort(key=lambda line: min(g.box[1] for g in line))
    for line in lines:
        line.sort(key=lambda g: g.box[0])
    return lines


def read_glyphs(label_path: Path, width: int, height: int) -> Optional[List[Glyph]]:
    """Glyph boxes of one plate, or None when a class id has no transcription."""
    glyphs: List[Glyph] = []
    for row in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = row.split()
        if len(parts) < 5 or not parts[0].isdigit():
            continue  # header or junk line, not a glyph box
        try:
            cx, cy, w, h = (float(value) for value in parts[1:5])
        except ValueError:
            continue
        glyphs.append(
            Glyph(
                parts[0],
                "",  # filled in by the caller's class map
                (
                    (cx - w / 2) * width,
                    (cy - h / 2) * height,
                    (cx + w / 2) * width,
                    (cy + h / 2) * height,
                ),
            )
        )
    return glyphs or None


def plate_lines(
    glyphs: List[Glyph], class_map: Dict[str, str]
) -> Tuple[Optional[List[Tuple[str, List[Glyph]]]], str]:
    """Return ``[(text, glyphs), ...]`` for a plate, or ``(None, reason)``."""
    if any(glyph.class_id not in class_map for glyph in glyphs):
        return None, "unmapped_class"
    for glyph in glyphs:
        glyph.token = class_map[glyph.class_id]

    lines = group_lines(glyphs)
    if not 1 <= len(lines) <= 2:
        return None, "line_count"

    has_district = any(DISTRICT_MIN <= int(g.class_id) <= DISTRICT_MAX for g in glyphs)
    digits = sum(
        1 for line in lines for glyph in line if glyph.class_id in DIGIT_IDS
    )
    if not has_district:
        return None, "no_district"
    if not 4 <= digits <= 7:
        return None, "digit_count"

    # A leaning plate is annotated with boxes that cover both printed lines,
    # which merges them into one row and garbles the text. A district box twice
    # as tall as the digits is that pathology; such plates are far noisier than
    # they are useful, so reject them instead of training on them.
    digit_glyphs = [g for g in glyphs if g.class_id in DIGIT_IDS]
    digit_height = float(np.median([g.height for g in digit_glyphs]))
    if any(
        g.height > 1.8 * digit_height for g in glyphs if g.class_id not in DIGIT_IDS
    ):
        return None, "tilted"

    out: List[Tuple[str, List[Glyph]]] = []
    for line in lines:
        text = join_tokens([glyph.token for glyph in line])
        if text:
            out.append((text, line))
    if not out:
        return None, "empty"

    # Reading order must be BRTA order: the district/metro block, then the
    # class letter, then one unbroken run of digits that ends the plate. A
    # leaning plate whose word box overlaps the number row interleaves the two
    # and fails this, which is the cheapest way to catch it.
    order = [glyph for _, line in out for glyph in line]
    kinds = [token_kind(glyph.token) for glyph in order]
    digit_spots = [i for i, kind in enumerate(kinds) if kind == "digit"]
    if digit_spots[-1] != len(kinds) - 1:
        return None, "structure"
    if digit_spots != list(range(digit_spots[0], digit_spots[-1] + 1)):
        return None, "structure"
    if "word" not in kinds[: digit_spots[0]]:
        return None, "structure"
    return out, ""


def strip_of(image: np.ndarray, line: List[Glyph], pad: float) -> Optional[np.ndarray]:
    """Crop one printed line from the plate photo, with a small quiet margin."""
    img_h, img_w = image.shape[:2]
    x1 = min(g.box[0] for g in line)
    y1 = min(g.box[1] for g in line)
    x2 = max(g.box[2] for g in line)
    y2 = max(g.box[3] for g in line)
    pad_x, pad_y = (x2 - x1) * pad, (y2 - y1) * pad
    crop = image[
        max(0, int(round(y1 - pad_y))) : min(img_h, int(round(y2 + pad_y))),
        max(0, int(round(x1 - pad_x))) : min(img_w, int(round(x2 + pad_x))),
    ]
    if crop.size == 0 or crop.shape[1] < 16 or crop.shape[0] < 8:
        return None
    return crop


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--lpdb-dir",
        default="Datasets/Bangla LPDB - A/Bangla_License_Plate",
        help="LPDB-A plate crops with per-glyph YOLO txt",
    )
    parser.add_argument(
        "--class-map",
        default="data/raw_real/lpdb_a_class_map.json",
        help="class id -> Bengali token",
    )
    parser.add_argument("--out", default="Datasets/text_rec", help="output folder")
    parser.add_argument("--val-frac", type=float, default=0.12)
    parser.add_argument("--pad", type=float, default=0.06, help="margin around a strip")
    parser.add_argument(
        "--max-strip-height",
        type=int,
        default=128,
        help="downscale taller strips (training reads 32 px; this keeps the zip small)",
    )
    parser.add_argument("--dry-run", action="store_true", help="count only")
    parser.add_argument("--zip", action="store_true", help="also write <out>.zip")
    args = parser.parse_args(argv)

    root, out = Path(args.lpdb_dir), Path(args.out)
    if not root.is_dir():
        sys.exit(f"plate folder not found: {root}")
    class_map = json.loads(Path(args.class_map).read_text(encoding="utf-8"))

    images = sorted(
        p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        sys.exit(f"no images in {root}")

    rejected: Counter = Counter()
    dedupe: Dict[str, str] = {}
    records: List[Dict[str, str]] = []
    heights: List[int] = []
    tokens: Counter = Counter()
    lines_per_plate: Counter = Counter()
    used_plates = 0

    for image_path in images:
        label = image_path.with_suffix(".txt")
        if not label.is_file():
            rejected["no_label"] += 1
            continue
        digest = hashlib.md5(image_path.read_bytes()).hexdigest()
        if digest in dedupe:
            rejected["exact_duplicate"] += 1
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            rejected["unreadable"] += 1
            continue
        height, width = image.shape[:2]
        glyphs = read_glyphs(label, width, height)
        if not glyphs:
            rejected["no_glyphs"] += 1
            continue
        lines, reason = plate_lines(glyphs, class_map)
        if lines is None:
            rejected[reason] += 1
            continue

        strips = []
        for text, line in lines:
            strip = strip_of(image, line, args.pad)
            if strip is None:
                strips = []
                break
            if strip.shape[0] > args.max_strip_height:
                scale = args.max_strip_height / float(strip.shape[0])
                strip = cv2.resize(
                    strip,
                    (max(8, int(round(strip.shape[1] * scale))), args.max_strip_height),
                    interpolation=cv2.INTER_AREA,
                )
            strips.append((text, strip))
        if not strips:
            rejected["degenerate_strip"] += 1
            continue

        dedupe[digest] = image_path.name
        used_plates += 1
        lines_per_plate[len(strips)] += 1
        for index, (text, strip) in enumerate(strips):
            tokens.update(text.replace(" ", ""))
            heights.append(strip.shape[0])
            records.append(
                {
                    "plate": image_path.stem,
                    "line": str(index),
                    "text": text,
                    "strip": strip,
                }
            )

    # Split by plate, so both lines of a plate land on the same side.
    val_bucket = int(round(args.val_frac * 1000))
    charset = sorted({char for record in records for char in record["text"]})
    if " " not in charset:
        charset = sorted(charset + [" "])

    stats = {
        "lpdb_dir": str(root),
        "class_map": args.class_map,
        "out": str(out),
        "plates_seen": len(images),
        "plates_used": used_plates,
        "strips": len(records),
        "lines_per_plate": {str(k): v for k, v in sorted(lines_per_plate.items())},
        "rejected": dict(rejected),
        "val_frac": args.val_frac,
        "max_strip_height": args.max_strip_height,
        "charset_size": len(charset),
        "charset": "".join(charset),
        "strip_height_px": {
            "p50": int(np.median(heights)) if heights else None,
            "min": int(min(heights)) if heights else None,
            "max": int(max(heights)) if heights else None,
        },
        "rarest_chars": tokens.most_common()[-10:],
    }
    if args.dry_run:
        log(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []
    for index, record in enumerate(records):
        bucket = int(hashlib.md5(record["plate"].encode()).hexdigest()[:8], 16) % 1000
        split = "val" if bucket < val_bucket else "train"
        # JPEG at 95 with 4:4:4 chroma: ~4x smaller than PNG and visually
        # identical at the 32 px height the recognizer trains on.
        name = f"lpdb_{index:06d}_l{record['line']}.jpg"
        relative = Path("images") / split / name
        cv2.imwrite(
            str(out / relative),
            record["strip"],
            [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, 0x444],
        )
        rows.append(
            {
                "image_path": relative.as_posix(),
                "text": record["text"],
                "plate": record["plate"],
                "line": record["line"],
                "source": "lpdb_a",
                "split": split,
            }
        )

    with open(out / "labels.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["image_path", "text", "plate", "line", "source", "split"]
        )
        writer.writeheader()
        writer.writerows(rows)
    (out / "charset.txt").write_text("\n".join(charset) + "\n", encoding="utf-8")

    counts = Counter(row["split"] for row in rows)
    stats["images"] = dict(counts)
    stats["labels_csv"] = str(out / "labels.csv")
    (out / "export_report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(
        f"{used_plates} plates -> {len(rows)} strips "
        f"({counts.get('train', 0)} train / {counts.get('val', 0)} val), "
        f"{len(charset)} chars -> {out}"
    )
    log(f"rejected: {dict(rejected)}")

    if args.zip:
        archive = out.with_suffix(".zip")
        archive.unlink(missing_ok=True)
        shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        log(f"  {archive}  {archive.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
