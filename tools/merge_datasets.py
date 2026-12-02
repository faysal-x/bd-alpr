#!/usr/bin/env python3
"""Merge the labelled datasets under ``Datasets/`` into YOLO training sets.

Every source is read in its own annotation format and converted to YOLO txt:

``plate_det``  1 class ``license_plate``   -- plate boxes in scene/vehicle photos
``text_line``  1 class ``plate_text_line`` -- text lines derived from glyph and
                                            word boxes (localisation only; those
                                            releases carry no Bengali strings)

Images are de-duplicated (exact md5, then 256-bit dhash), re-encoded to JPEG
with a 1920 px long side, and split per source so every dataset appears in val.

    python tools/merge_datasets.py --zip      # write Datasets/merged + .zip
    python tools/merge_datasets.py --dry-run  # counts only, nothing written
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "validation", "test")

VAL_FRAC = 0.12   # share of every source moved to val
SEED = 1337
MAX_SIDE = 1920   # long side of the exported JPEG
JPEG_QUALITY = 92
DUP_DISTANCE = 6  # hamming bits on the 256-bit dhash; distinct photos sit >= 80

# Raw dataset folders.  When a photo appears in several sources the earliest
# entry wins, except that a record with more boxes always beats one with fewer.
SOURCES = {
    "ninja_loc": "bangladeshi-license-plate-recognition_-license-plate-localization-DatasetNinja",
    "lpdb_vehicle": "Bangla LPDB - A/Bangladeshi_Vehicle_Image_with_visible_license_plate",
    "lpdb_crops": "Bangla LPDB - A/Bangla_License_Plate",
    "ninja_char": "bangladeshi-license-plate-recognition_-character-recognition-DatasetNinja",
}

Box = Tuple[float, float, float, float]  # normalised cx, cy, w, h


@dataclass
class Sample:
    """One image with plate (or text-line) boxes in YOLO normalised form."""

    source: str
    path: Path
    boxes: List[Box]
    width: int = 0
    height: int = 0
    md5: str = ""
    dhash: bytes = b""

    @property
    def pixels(self) -> int:
        return self.width * self.height


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# annotation readers
# --------------------------------------------------------------------------


def clamp_box(cx: float, cy: float, w: float, h: float) -> Optional[Box]:
    """Clamp a normalised box to the image and reject degenerate ones."""
    x1, y1 = max(0.0, cx - w / 2.0), max(0.0, cy - h / 2.0)
    x2, y2 = min(1.0, cx + w / 2.0), min(1.0, cy + h / 2.0)
    w, h = x2 - x1, y2 - y1
    if w <= 0.002 or h <= 0.002:  # thinner than ~2 px on a 1000 px side
        return None
    if w * h < 4e-4:  # smaller than ~20 x 20 px
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, w, h)


def read_supervisely(path: Path, keep: Sequence[str] = ()) -> Tuple[List[Box], int, int]:
    """Read a DatasetNinja/Supervisely json; ``keep`` filters class titles."""
    if not path.is_file():
        return [], 0, 0
    data = json.loads(path.read_text(encoding="utf-8"))
    size = data.get("size") or {}
    width, height = int(size.get("width") or 0), int(size.get("height") or 0)
    if width <= 0 or height <= 0:
        return [], 0, 0

    boxes: List[Box] = []
    for obj in data.get("objects") or []:
        title = str(obj.get("classTitle", "")).lower()
        if keep and not any(k in title for k in keep):
            continue
        if obj.get("geometryType") != "rectangle":
            continue
        points = (obj.get("points") or {}).get("exterior") or []
        if len(points) < 2:
            continue
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        x1, x2 = max(0.0, min(xs)), min(float(width), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(height), max(ys))
        box = clamp_box(
            (x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
            (x2 - x1) / width, (y2 - y1) / height,
        )
        if box:
            boxes.append(box)
    return boxes, width, height


def read_yolo_rows(path: Path) -> List[Tuple[int, float, float, float, float]]:
    """`(class, cx, cy, w, h)` for every parseable row of a YOLO txt file."""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            rows.append((int(float(parts[0])), *(float(p) for p in parts[1:5])))
        except ValueError:
            continue
    return rows


def group_text_lines(boxes_px: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float, float]]:
    """Union glyph/word boxes that share a baseline into one line box."""
    lines: List[Dict] = []
    for x1, y1, x2, y2 in sorted(boxes_px, key=lambda b: (b[1] + b[3]) / 2.0):
        cy, bh = (y1 + y2) / 2.0, y2 - y1
        target = next(
            (ln for ln in lines if abs(cy - ln["cy"]) <= 0.5 * max(ln["h"], bh)), None
        )
        if target is None:
            lines.append({"boxes": [(x1, y1, x2, y2)], "cy": cy, "h": bh})
            continue
        target["boxes"].append((x1, y1, x2, y2))
        target["cy"] = sum((b[1] + b[3]) / 2.0 for b in target["boxes"]) / len(target["boxes"])
        target["h"] = sum(b[3] - b[1] for b in target["boxes"]) / len(target["boxes"])

    out = []
    for line in lines:
        xs1, ys1 = min(b[0] for b in line["boxes"]), min(b[1] for b in line["boxes"])
        xs2, ys2 = max(b[2] for b in line["boxes"]), max(b[3] for b in line["boxes"])
        if xs2 - xs1 >= 8 and ys2 - ys1 >= 6:
            out.append((xs1, ys1, xs2, ys2))
    return out


def lines_to_boxes(boxes_px, width: int, height: int) -> List[Box]:
    """Group pixel boxes into lines, then normalise and clamp them."""
    boxes = []
    for x1, y1, x2, y2 in group_text_lines(boxes_px):
        box = clamp_box(
            (x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
            (x2 - x1) / width, (y2 - y1) / height,
        )
        if box:
            boxes.append(box)
    return boxes


def image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def images_in(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def yolo_images(base: Path) -> List[Path]:
    """Every image in a YOLO tree, flat or ``images/`` + ``labels/``."""
    if not base.is_dir():
        return []
    return sorted(p for p in base.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def label_for(img: Path) -> Path:
    """``x.jpg`` -> ``x.txt`` beside it, or in the sibling ``labels/`` folder."""
    label = img.with_suffix(".txt")
    if label.exists() or "images" not in img.parts:
        return label
    parts = list(img.parts)
    parts[len(parts) - 1 - img.parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


# --------------------------------------------------------------------------
# collectors
# --------------------------------------------------------------------------


def collect_yolo_folder(base: Path, source: str) -> Tuple[List[Sample], Counter]:
    """Plate boxes from any YOLO folder (class 0 is the plate)."""
    samples: List[Sample] = []
    stats = Counter()
    for img in yolo_images(base):
        stats["images"] += 1
        label = label_for(img)
        if not label.exists():
            stats["no_label"] += 1
            continue
        boxes = [
            box
            for cid, cx, cy, w, h in read_yolo_rows(label)
            if cid == 0 and (box := clamp_box(cx, cy, w, h))
        ]
        if not boxes:
            stats["no_plate_box"] += 1
            continue
        width, height = image_size(img)
        samples.append(Sample(source, img, boxes, width, height))
        stats["used"] += 1
    return samples, stats


def collect_det(root: Path) -> Tuple[List[Sample], Dict[str, Dict]]:
    """Whole-photo plate boxes: DatasetNinja localisation + LPDB-A vehicles."""
    samples: List[Sample] = []
    report: Dict[str, Dict] = {}

    base = root / SOURCES["ninja_loc"]
    stats = Counter()
    for split in SPLITS:
        for img in images_in(base / split / "img"):
            stats["images"] += 1
            boxes, width, height = read_supervisely(
                base / split / "ann" / f"{img.name}.json", keep=("plate",)
            )
            if not boxes:
                stats["no_plate_box"] += 1
                continue
            samples.append(Sample("ninja_loc", img, boxes, width, height))
            stats["used"] += 1
    report["ninja_loc"] = dict(stats)

    got, stats = collect_yolo_folder(root / SOURCES["lpdb_vehicle"], "lpdb_vehicle")
    samples += got
    report["lpdb_vehicle"] = dict(stats)
    return samples, report


def collect_lines(root: Path) -> Tuple[List[Sample], Dict[str, Dict]]:
    """Text-line boxes from glyph (LPDB-A) and word (DatasetNinja) annotations."""
    samples: List[Sample] = []
    report: Dict[str, Dict] = {}
    lines_per_plate = Counter()

    def add(source: str, img: Path, boxes_px, width: int, height: int, stats: Counter) -> None:
        boxes = lines_to_boxes(boxes_px, width, height)
        if not boxes:
            stats["no_line"] += 1
            return
        lines_per_plate[len(boxes)] += 1
        samples.append(Sample(source, img, boxes, width, height))
        stats["used"] += 1

    # LPDB-A plate crops: one YOLO txt per image, every row is a glyph.
    stats = Counter()
    for img in images_in(root / SOURCES["lpdb_crops"]):
        stats["images"] += 1
        label = img.with_suffix(".txt")
        if not label.exists():
            stats["no_label"] += 1
            continue
        width, height = image_size(img)
        glyphs = [
            ((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height)
            for _, cx, cy, w, h in read_yolo_rows(label)
        ]
        add("lpdb_crops", img, glyphs, width, height, stats)
    report["lpdb_crops"] = dict(stats)

    # DatasetNinja character set: Supervisely json, every object is a word.
    base = root / SOURCES["ninja_char"]
    stats = Counter()
    for split in SPLITS:
        for img in images_in(base / split / "img"):
            stats["images"] += 1
            words, width, height = read_supervisely(base / split / "ann" / f"{img.name}.json")
            if not words:
                stats["no_word_box"] += 1
                continue
            # read_supervisely normalises; group in pixels to reuse one grouper.
            px = [
                ((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height)
                for cx, cy, w, h in words
            ]
            add("ninja_char", img, px, width, height, stats)
    report["ninja_char"] = dict(stats)
    report["lines_per_plate"] = {str(k): v for k, v in sorted(lines_per_plate.items())}
    return samples, report


# --------------------------------------------------------------------------
# de-duplication
# --------------------------------------------------------------------------


def image_fingerprint(path: Path) -> Tuple[str, bytes, int, int]:
    """md5 (exact duplicate), 256-bit dhash (near duplicate), width, height."""
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    with Image.open(path) as im:
        width, height = im.size
        small = ImageOps.exif_transpose(im).convert("L").resize((17, 16), Image.BILINEAR)
        arr = np.asarray(small, dtype=np.int16)
    return md5, np.packbits((arr[:, 1:] > arr[:, :-1]).flatten()).tobytes(), width, height


def fingerprint_all(samples: List[Sample]) -> None:
    """Fill md5/dhash/size on every sample, hashing each file once."""
    cache: Dict[Path, Tuple[str, bytes, int, int]] = {}
    for sample in samples:
        if sample.md5:
            continue
        if sample.path not in cache:
            cache[sample.path] = image_fingerprint(sample.path)
        sample.md5, sample.dhash, sample.width, sample.height = cache[sample.path]


def dedupe(samples: List[Sample]) -> Tuple[List[Sample], Dict[str, int]]:
    """Drop exact and near-duplicate images, keeping the better-labelled copy."""
    stats = Counter()
    unique: List[Sample] = []
    seen: Dict[str, int] = {}
    for sample in samples:
        if sample.md5 in seen:
            stats["exact_duplicate"] += 1
            continue
        seen[sample.md5] = len(unique)
        unique.append(sample)

    if not unique:
        return [], dict(stats)

    bits = np.stack(
        [np.unpackbits(np.frombuffer(s.dhash, dtype=np.uint8)) for s in unique]
    ).astype(np.uint8)
    aspects = np.array([s.width / max(s.height, 1) for s in unique], dtype=np.float64)
    dropped = np.zeros(len(unique), dtype=bool)

    block = 512
    for start in range(0, len(unique), block):
        stop = min(start + block, len(unique))
        dist = (bits[start:stop, None, :] != bits[None, start:stop, :]).sum(axis=2)
        same_frame = np.abs(aspects[start:stop] / aspects[start:stop, None] - 1.0) <= 0.02
        for i in range(stop - start):
            gi = start + i
            if dropped[gi]:
                continue
            for j in np.nonzero((dist[i] <= DUP_DISTANCE) & same_frame[i])[0]:
                gj = start + int(j)
                if gj <= gi or dropped[gj]:
                    continue
                # More boxes wins, then more pixels.
                if (len(unique[gi].boxes), unique[gi].pixels) >= (len(unique[gj].boxes), unique[gj].pixels):
                    dropped[gj] = True
                    stats[f"near_duplicate:{unique[gj].source}"] += 1
                else:
                    dropped[gi] = True
                    stats[f"near_duplicate:{unique[gi].source}"] += 1
                    break

    out = [s for s, d in zip(unique, dropped) if not d]
    stats["near_duplicates"] = int(dropped.sum())
    return out, dict(stats)


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


def export_one(job: Tuple[str, str]) -> int:
    """Re-encode one image as JPEG with a capped long side; return its size."""
    src, dst = job
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > MAX_SIDE:
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        im.save(dst, "JPEG", quality=JPEG_QUALITY, subsampling=1)
    return Path(dst).stat().st_size


def write_split(samples: List[Sample], out_dir: Path, class_name: str, workers: int) -> Dict:
    """Split per source, write images + labels + data.yaml; return stats."""
    rng = random.Random(SEED)
    by_source: Dict[str, List[Sample]] = {}
    for sample in samples:
        by_source.setdefault(sample.source, []).append(sample)

    splits: Dict[str, List[Sample]] = {"train": [], "val": []}
    for items in by_source.values():
        items = sorted(items, key=lambda s: s.path.name)
        rng.shuffle(items)
        n_val = 0 if len(items) < 6 else max(1, round(len(items) * VAL_FRAC))
        splits["val"].extend(items[:n_val])
        splits["train"].extend(items[n_val:])

    for split, items in splits.items():
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, str]] = []
    for split, items in splits.items():
        for index, sample in enumerate(items):
            name = f"{sample.source}_{index:06d}"
            jobs.append((str(sample.path), str(out_dir / "images" / split / f"{name}.jpg")))
            rows = "\n".join(
                f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in sample.boxes
            )
            (out_dir / "labels" / split / f"{name}.txt").write_text(rows + "\n", encoding="utf-8")

    total_bytes = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, size in enumerate(pool.map(export_one, jobs), 1):
            total_bytes += size
            if done % 500 == 0:
                log(f"    exported {done}/{len(jobs)} images")

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\n"
        f"nc: 1\nnames:\n  0: {class_name}\n",
        encoding="utf-8",
    )
    return {
        "class": class_name,
        "images": {split: len(items) for split, items in splits.items()},
        "boxes": int(sum(len(s.boxes) for s in samples)),
        "sources": {src: len(items) for src, items in by_source.items()},
        "bytes": total_bytes,
        "data_yaml": str(data_yaml),
    }


def box_statistics(samples: List[Sample]) -> Dict:
    if not samples:
        return {}
    areas = [b[2] * b[3] for s in samples for b in s.boxes]
    aspects = [b[2] / max(b[3], 1e-6) for s in samples for b in s.boxes]
    heights = [b[3] * s.height for s in samples for b in s.boxes if s.height]
    return {
        "images": len(samples),
        "boxes": sum(len(s.boxes) for s in samples),
        "boxes_per_image": round(float(np.mean([len(s.boxes) for s in samples])), 2),
        "box_area_frac_p50": round(float(np.median(areas)), 5),
        "aspect_p50": round(float(np.median(aspects)), 2),
        "box_height_px_p50": round(float(np.median(heights)), 1) if heights else None,
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def extract_archives(root: Path) -> List[Dict]:
    """Best-effort extraction of the .rar bundles; report what will not open."""
    if shutil.which("7z") is None:
        rars = sorted(root.rglob("*.rar"))
        return [{"archive": str(r), "status": "no_7z"}] if rars else []

    results: List[Dict] = []
    for rar in sorted(root.rglob("*.rar")):
        dest = root / ".cache" / "extracted" / rar.stem
        entry = {"archive": str(rar), "status": "unreadable"}
        probe = subprocess.run(["7z", "l", str(rar)], capture_output=True, text=True)
        if probe.returncode != 0:
            entry["detail"] = "7z cannot open it (truncated or damaged RAR5)"
            results.append(entry)
            continue
        subprocess.run(["7z", "x", "-y", f"-o{dest}", str(rar)], capture_output=True)
        entry["status"] = "extracted"
        entry["dest"] = str(dest)
        results.append(entry)
    return results


def merge_task(task: str, samples: List[Sample]) -> Tuple[List[Sample], Dict]:
    """Fingerprint and de-duplicate one task; return kept samples and stats."""
    log(f"Hashing {len(samples)} images for {task} ...")
    fingerprint_all(samples)
    unique, stats = dedupe(samples)
    log(f"  {task}: {len(unique)} unique ({stats})")
    return unique, {"dedupe": stats, "stats": box_statistics(unique)}


def render_report(report: Dict) -> str:
    lines = [
        "# Merged dataset report",
        "",
        f"Raw root: `{report['root']}`  ",
        f"Output: `{report['out']}`  ",
        f"Time: {report.get('elapsed_s')} s",
        "",
    ]
    for task, title in (
        ("plate_det", "Plate detection (`license_plate`)"),
        ("text_line", "Text lines (`plate_text_line`)"),
    ):
        block = report.get(task)
        if not block:
            continue
        stats = report["tasks"][task]["stats"]
        lines += [
            f"## {title}",
            "",
            f"- images: **{block['images']['train']}** train / **{block['images']['val']}** val",
            f"- boxes: {block['boxes']} ({stats.get('boxes_per_image')}/image)",
            f"- median box height: {stats.get('box_height_px_p50')} px, "
            f"median aspect: {stats.get('aspect_p50')}",
            f"- size on disk: {block['bytes'] / 1e6:.0f} MB",
            f"- `{block['data_yaml']}`",
            "",
            "| source | images |",
            "|---|---|",
        ]
        lines += [f"| {src} | {n} |" for src, n in sorted(block["sources"].items(), key=lambda kv: -kv[1])]
        lines.append("")

    lines += ["## Sources read", "", "| source | detail |", "|---|---|"]
    lines += [f"| {name} | `{json.dumps(stats)}` |" for name, stats in report["sources"].items()]
    lines.append("")
    if report.get("archives"):
        lines += ["## Archive bundles", "", "| archive | status |", "|---|---|"]
        lines += [f"| `{Path(e['archive']).name}` | {e['status']} |" for e in report["archives"]]
        lines.append("")
    lines += [
        "## Not usable as-is",
        "",
        "- `Bangla Licence plate detection and recognition dataset/Processed_data` — crops with no boxes or text.",
        "- `BD-ALPDR-main` — 725 bus/truck photos, no bounding boxes.",
        "- `*/data*.rar` — truncated RAR5 files; re-download to include them.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="Datasets", help="raw dataset folder")
    parser.add_argument("--out", default="Datasets/merged", help="output folder")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)))
    parser.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    parser.add_argument("--zip", action="store_true", help="also write <out>.zip")
    args = parser.parse_args(argv)

    root, out = Path(args.root), Path(args.out)
    if not root.is_dir():
        sys.exit(f"dataset root not found: {root}")

    started = time.time()
    log(f"Scanning {root} ...")
    det, det_sources = collect_det(root)
    line, line_sources = collect_lines(root)
    report: Dict = {
        "root": str(root),
        "out": str(out),
        "sources": {**det_sources, **line_sources},
        "archives": extract_archives(root),
    }
    for entry in report["archives"]:
        if entry["status"] != "extracted":
            continue
        source = f"rar_{Path(entry['archive']).stem}"
        got, stats = collect_yolo_folder(Path(entry["dest"]), source)
        det += got
        report["sources"][source] = dict(stats)
        log(f"  archive {Path(entry['archive']).name} -> {stats['used']} images")

    tasks: Dict[str, Dict] = {}
    det_samples, line_samples = [], []
    if det:
        det_samples, tasks["plate_det"] = merge_task("plate_det", det)
    if line:
        line_samples, tasks["text_line"] = merge_task("text_line", line)

    report["tasks"] = tasks
    report["elapsed_s"] = round(time.time() - started, 1)
    if args.dry_run:
        log(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return 0

    out.mkdir(parents=True, exist_ok=True)
    for task, samples, class_name in (
        ("plate_det", det_samples, "license_plate"),
        ("text_line", line_samples, "plate_text_line"),
    ):
        if not samples:
            continue
        log(f"Writing {task} ...")
        report[task] = write_split(samples, out / task, class_name, args.workers)

    report["elapsed_s"] = round(time.time() - started, 1)
    (out / "merge_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out / "merge_report.md").write_text(render_report(report), encoding="utf-8")
    log(f"Done in {report['elapsed_s']} s -> {out}")

    if args.zip:
        archive = out.with_suffix(".zip")
        archive.unlink(missing_ok=True)
        log(f"Zipping -> {archive} ...")
        shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        log(f"  {archive}  {archive.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
