"""
Bengali (Bangla) text recognition with Tesseract.

PaddleOCR 3.x ships no Bengali model, so Bangla plates are read with a
Tesseract 5 install unpacked locally into ``vendor/tess`` (no root needed):
the binary is invoked with its own LD_LIBRARY_PATH and TESSDATA_PREFIX, and
the language is ``ben+eng`` so a plate carrying both scripts is read in one
pass.

Two entry points:

* ``recognize`` - one already-located plate crop (page segmentation 7).
* ``lines``     - a whole vehicle/region, letting Tesseract segment it and
  returning every line with its box (page segmentation 6). This is what finds
  Bangla plates the PP-OCR detector cannot see.
"""
import logging
import os
import subprocess
from typing import List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BENGALI_START = 0x0980
BENGALI_END = 0x09FF

PAD = 14  # quiet border added around every crop


class TextLine(NamedTuple):
    text: str
    confidence: float
    box: Tuple[int, int, int, int]


def bengali_digits(text: str) -> int:
    """Count Bengali digits (০-৯) in a string."""
    return sum(1 for char in text or "" if "\u09e6" <= char <= "\u09ef")


def bengali_ratio(text: str) -> float:
    """Share of alphanumeric characters that are Bengali script."""
    alnum = [char for char in text or "" if char.isalnum()]
    if not alnum:
        return 0.0
    bengali = sum(
        1 for char in alnum if BENGALI_START <= ord(char) <= BENGALI_END
    )
    return bengali / len(alnum)


class BanglaRecognizer:
    def __init__(
        self,
        binary: str = "vendor/tess/usr/bin/tesseract",
        tessdata: str = "vendor/tess/usr/share/tesseract/tessdata",
        lib_dir: str = "vendor/tess/usr/lib64",
        lang: str = "ben+eng",
        psm: int = 7,
        upscale_height: int = 128,
        max_side: int = 1600,
        binarize: bool = True,
        min_confidence: float = 0.15,
    ) -> None:
        self.binary = binary
        self.tessdata = tessdata
        self.lang = lang
        self.psm = int(psm)
        self.upscale_height = int(upscale_height)
        self.max_side = int(max_side)
        self.binarize = bool(binarize)
        self.min_confidence = float(min_confidence)

        self._env = os.environ.copy()
        if lib_dir:
            existing = self._env.get("LD_LIBRARY_PATH", "")
            self._env["LD_LIBRARY_PATH"] = (
                f"{lib_dir}:{existing}" if existing else lib_dir
            )
        self._env["TESSDATA_PREFIX"] = tessdata

        self.available = os.path.isfile(binary) and os.path.isfile(
            os.path.join(tessdata, "ben.traineddata")
        )
        if not self.available:
            logger.warning(
                "Tesseract Bengali not available (binary=%s, tessdata=%s); "
                "Bangla plates will not be read.",
                binary,
                tessdata,
            )

    # ------------------------------------------------------------------
    # image preparation
    # ------------------------------------------------------------------
    def _prepare(self, crop: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        """Grayscale, upscale and binarize. Returns (image, scale factor)."""
        if crop is None or crop.size == 0:
            return None
        gray = (
            cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        )
        h, w = gray.shape[:2]
        if h < 6 or w < 6:
            return None

        # Tesseract lays out pages best with ~30-60 px tall lines: upscale
        # small crops, and cap huge photos - on a 24 MP frame its segmentation
        # collapses into nonsense lines hundreds of pixels wide.
        scale = 1.0
        if h < self.upscale_height:
            scale = self.upscale_height / h
        elif max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
        if scale != 1.0:
            gray = cv2.resize(
                gray,
                (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        if self.binarize:
            gray = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )[1]
        prepared = cv2.copyMakeBorder(
            gray, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255
        )
        return prepared, scale

    def _run(self, prepared: np.ndarray, psm: int) -> Optional[str]:
        ok, buffer = cv2.imencode(".png", prepared)
        if not ok:
            return None
        try:
            completed = subprocess.run(
                [
                    self.binary,
                    "stdin",
                    "stdout",
                    "-l",
                    self.lang,
                    "--psm",
                    str(psm),
                    "tsv",
                ],
                input=buffer.tobytes(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=self._env,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.error("Tesseract failed: %s", exc)
            return None
        return completed.stdout.decode("utf-8", "replace")

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def recognize(
        self, crop: np.ndarray, psm: Optional[int] = None
    ) -> Optional[Tuple[str, float]]:
        """Return (text, confidence) for a plate crop, or None."""
        if not self.available:
            return None
        prepared_pair = self._prepare(crop)
        if prepared_pair is None:
            return None
        prepared, _ = prepared_pair

        tsv = self._run(prepared, psm if psm is not None else self.psm)
        if not tsv:
            return None
        text, confidence = self._parse_words(tsv)
        if not text or confidence < self.min_confidence:
            return None
        return text, confidence

    def lines(self, crop: np.ndarray, psm: int = 6) -> List[TextLine]:
        """Every segmented text line in a region, with boxes in crop pixels."""
        if not self.available:
            return []
        prepared_pair = self._prepare(crop)
        if prepared_pair is None:
            return []
        prepared, scale = prepared_pair

        tsv = self._run(prepared, psm)
        if not tsv:
            return []
        return self._parse_lines(tsv, scale)

    # ------------------------------------------------------------------
    # TSV parsing
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_words(tsv: str) -> Tuple[str, float]:
        words: List[str] = []
        scores: List[float] = []
        for row in tsv.splitlines()[1:]:
            columns = row.split("\t")
            if len(columns) < 12:
                continue
            word = columns[11].strip()
            try:
                score = float(columns[10])
            except ValueError:
                continue
            if not word or score < 0:
                continue
            words.append(word)
            scores.append(score)
        if not words:
            return "", 0.0
        return " ".join(words), (sum(scores) / len(scores)) / 100.0

    @staticmethod
    def _parse_lines(tsv: str, scale: float) -> List[TextLine]:
        groups: dict = {}
        for row in tsv.splitlines()[1:]:
            columns = row.split("\t")
            if len(columns) < 12 or columns[0] != "5":  # level 5 = word
                continue
            word = columns[11].strip()
            try:
                score = float(columns[10])
                left, top, width, height = (
                    int(columns[6]),
                    int(columns[7]),
                    int(columns[8]),
                    int(columns[9]),
                )
            except ValueError:
                continue
            if not word or score < 0:
                continue

            key = (columns[1], columns[2], columns[3], columns[4])
            entry = groups.setdefault(
                key,
                {
                    "words": [],
                    "scores": [],
                    "box": [left, top, left + width, top + height],
                },
            )
            entry["words"].append(word)
            entry["scores"].append(score)
            box = entry["box"]
            box[0] = min(box[0], left)
            box[1] = min(box[1], top)
            box[2] = max(box[2], left + width)
            box[3] = max(box[3], top + height)

        lines: List[TextLine] = []
        for entry in groups.values():
            x1, y1, x2, y2 = entry["box"]
            # undo the quiet border, then the upscale
            box = (
                max(0, int((x1 - PAD) / scale)),
                max(0, int((y1 - PAD) / scale)),
                max(1, int((x2 - PAD) / scale)),
                max(1, int((y2 - PAD) / scale)),
            )
            text = " ".join(entry["words"])
            confidence = (sum(entry["scores"]) / len(entry["scores"])) / 100.0
            lines.append(TextLine(text, confidence, box))
        return lines
