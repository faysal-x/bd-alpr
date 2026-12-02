"""
Append stabilized OCR results to a CSV file with date and time.

Only readings that survived the temporal vote are written, and the same text is
not repeated every frame: a track is logged once when it is confirmed and again
only if its text changes (or after ``repeat_after_s`` seconds, which can be
disabled with 0).
"""
import csv
import logging
import os
import time
from datetime import datetime
from typing import Dict, Iterable, List, Tuple

logger = logging.getLogger(__name__)

FIELDNAMES = [
    "date",
    "time",
    "datetime",
    "source",
    "text",
    "confidence",
    "votes",
    "x1",
    "y1",
    "x2",
    "y2",
]

Row = Dict[str, object]

BATCH_FIELDNAMES = [
    "file",
    "date",
    "time",
    "datetime",
    "plate",
    "full_text",
    "top_text",
    "bottom_text",
    "has_top_line",
    "low_confidence_lines",
    "confidence",
    "script",
    "vehicle",
    "vehicle_confidence",
    "vehicles",
    "plate_x1",
    "plate_y1",
    "plate_x2",
    "plate_y2",
    "car_x1",
    "car_y1",
    "car_x2",
    "car_y2",
]


class CsvResultLogger:
    """Writes confirmed OCR readings to a CSV, one row per reading."""

    def __init__(
        self,
        csv_path: str = "results/ocr_results.csv",
        source: str = "",
        min_votes: int = 3,
        repeat_after_s: float = 30.0,
        min_chars: int = 1,
    ) -> None:
        self.csv_path = csv_path
        self.source = source
        self.min_votes = max(1, int(min_votes))
        self.repeat_after_s = float(repeat_after_s)
        self.min_chars = max(1, int(min_chars))

        # track_id -> (text, monotonic time of last write)
        self._last_logged: Dict[int, Tuple[str, float]] = {}
        self.rows_written = 0

        directory = os.path.dirname(csv_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._needs_header = not (
            os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0
        )
        if self._needs_header:
            self._write_header()

    def _write_header(self) -> None:
        """Create the file with a header so results have somewhere to land."""
        try:
            # utf-8-sig: the BOM makes Excel/LibreOffice detect UTF-8, so
            # Bangla plate text is not shown as mojibake.
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as fh:
                csv.DictWriter(fh, fieldnames=FIELDNAMES).writeheader()
            self._needs_header = False
        except OSError as exc:
            logger.error("Could not create %s: %s", self.csv_path, exc)

    def log(self, results: Iterable) -> int:
        """Write confirmed readings; return how many rows were appended."""
        now = datetime.now()
        rows: List[Row] = []

        for result in results:
            track_id = getattr(result, "track_id", None)
            text = (getattr(result, "text", "") or "").strip()
            votes = int(getattr(result, "votes", 0))
            if track_id is None or not text or votes < self.min_votes:
                continue
            if len(text) < self.min_chars:
                continue

            previous = self._last_logged.get(track_id)
            if previous is not None:
                same_text = previous[0] == text
                if same_text and self.repeat_after_s <= 0:
                    continue
                if same_text and (time.monotonic() - previous[1]) < self.repeat_after_s:
                    continue

            self._last_logged[track_id] = (text, time.monotonic())
            x1, y1, x2, y2 = getattr(result, "box", (0, 0, 0, 0))
            rows.append(
                {
                    "date": now.strftime("%Y-%m-%d"),
                    "time": now.strftime("%H:%M:%S"),
                    "datetime": now.isoformat(timespec="seconds"),
                    "source": self.source,
                    "text": text,
                    "confidence": round(float(getattr(result, "score", 0.0)), 3),
                    "votes": votes,
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                }
            )

        if not rows:
            return 0

        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
                if self._needs_header:
                    writer.writeheader()
                    self._needs_header = False
                writer.writerows(rows)
        except OSError as exc:
            logger.error("Could not write results to %s: %s", self.csv_path, exc)
            return 0

        self.rows_written += len(rows)
        logger.info(
            "Logged %d row(s) to %s: %s",
            len(rows),
            self.csv_path,
            ", ".join(str(row["text"]) for row in rows),
        )
        return len(rows)


class BatchCsvWriter:
    """One CSV row per image for folder batch runs."""

    def __init__(
        self, csv_path: str = "results/number_plates.csv", fresh: bool = True
    ) -> None:
        self.csv_path = csv_path
        self.rows_written = 0
        directory = os.path.dirname(csv_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._needs_header = not (
            os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0
        )
        # A folder batch run rewrites the CSV from scratch (it always processes
        # the whole folder). Single-image runs append instead.
        if fresh or self._needs_header:
            self._write_header()

    def _write_header(self) -> None:
        try:
            # utf-8-sig: the BOM makes Excel/LibreOffice detect UTF-8, so
            # Bangla plate text is not shown as mojibake.
            with open(self.csv_path, "w", newline="", encoding="utf-8-sig") as fh:
                csv.DictWriter(fh, fieldnames=BATCH_FIELDNAMES).writeheader()
            self._needs_header = False
        except OSError as exc:
            logger.error("Could not create %s: %s", self.csv_path, exc)

    def write(self, **values: object) -> None:
        """Append one row; date/time are stamped at write time."""
        now = datetime.now()
        row = {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "datetime": now.isoformat(timespec="seconds"),
        }
        for field in BATCH_FIELDNAMES:
            if field in row:
                continue
            value = values.get(field, "")
            if isinstance(value, float):
                value = round(value, 3)
            row[field] = value
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=BATCH_FIELDNAMES)
                if self._needs_header:
                    writer.writeheader()
                    self._needs_header = False
                writer.writerow(row)
        except OSError as exc:
            logger.error("Could not write %s: %s", self.csv_path, exc)
            return
        self.rows_written += 1
