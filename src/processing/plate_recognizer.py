"""
Read one Bangla plate text line with the trained CTC recognizer.

``models/plate_rec/plate_rec.onnx`` is exported by
``notebooks/train_bangla_plate_recognizer_colab.ipynb`` from the strips written
by ``tools/export_text_strips.py``. It reads a *single* printed line (the
``ঢাকা মেট্রো-হ`` block, or the ``১২-৩৪৫৬`` number), which is what
``PlateReader`` already isolates for BRTA two-line plates.

The model is a CRNN: a 1x32xW grayscale strip, five convolutions (width / 4),
a bidirectional LSTM and a CTC head. Decoding is greedy CTC (blank at index 0),
so no lexicon or language model is needed. When the file or its charset is
missing the reader keeps using Tesseract (``bangla_recognizer``), so the
recognizer is strictly optional.
"""
import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.processing.brta_postprocess import (
    Postprocessed,
    postprocess_number,
    postprocess_plate,
    postprocess_top_line,
)

logger = logging.getLogger(__name__)


class PlateRecognizerONNX:
    """Greedy-CTC reader for one plate text line."""

    def __init__(
        self,
        model_path: str = "models/plate_rec/plate_rec.onnx",
        charset_path: str = "models/plate_rec/charset.txt",
        input_height: int = 32,
        max_width: int = 320,
        min_confidence: float = 0.0,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.charset_path = Path(charset_path)
        self.input_height = int(input_height)
        self.max_width = int(max_width)
        self.min_confidence = float(min_confidence)
        self.session = None
        self.charset: List[str] = []
        self.available = False

        if not self.model_path.is_file():
            logger.info(
                "No plate recognizer at %s - reading Bangla with Tesseract",
                self.model_path,
            )
            return
        if not self.charset_path.is_file():
            logger.error(
                "Plate recognizer %s has no charset at %s",
                self.model_path,
                self.charset_path,
            )
            return
        try:
            import onnxruntime as ort

            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=list(providers or ["CPUExecutionProvider"]),
            )
            self.charset = ["<blank>"] + self.charset_path.read_text(
                encoding="utf-8"
            ).splitlines()
            self.input_name = self.session.get_inputs()[0].name
            self.available = True
            logger.info(
                "Plate recognizer loaded: %s (%d chars)",
                self.model_path,
                len(self.charset) - 1,
            )
        except Exception as exc:  # noqa: BLE001 - the reader falls back to Tesseract
            logger.error("Plate recognizer %s not usable: %s", self.model_path, exc)

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def recognize(self, crop: np.ndarray) -> Optional[Tuple[str, float]]:
        """Return ``(text, confidence)`` for one line crop, or None."""
        if not self.available or crop is None or crop.size == 0:
            return None
        tensor = self._prepare(crop)
        if tensor is None:
            return None
        try:
            output = self.session.run(None, {self.input_name: tensor})[0]
        except Exception as exc:  # noqa: BLE001
            logger.error("Plate recognizer inference failed: %s", exc)
            return None
        text, confidence = self._decode(output)
        if not text or confidence < self.min_confidence:
            return None
        return text, confidence

    def postprocess(self, text: str) -> Postprocessed:
        """Snap one decoded reading to BRTA syntax, keeping the raw text.

        The decoder has no notion of what a plate may print, so a header comes
        back with a swapped glyph or a lost hyphen. This is a plain,
        deterministic correction (no language model, no disk access) that also
        reports whether the result is a real BRTA header/number and what it
        changed, so a correction can be logged and audited. See
        ``brta_postprocess`` for the rules and their limits.
        """
        return postprocess_plate(text)

    def _prepare(self, crop: np.ndarray) -> Optional[np.ndarray]:
        """Grayscale, resize to the trained height, pad to width, normalise.

        Training batches padded every strip on the right to the batch's widest
        line, so the convolutions and the BiLSTM always saw a line starting at
        x=0 over a white field. Feeding a bare-width strip here instead makes
        the network see a different receptive field: measured on 300 held-out
        strips, CER was 22.5% unpadded against 14.9% padded to the trained
        width (the notebook's own validation number is 14.2%).
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        height, width = gray.shape[:2]
        if height < 4 or width < 4:
            return None
        scale = self.input_height / float(height)
        new_width = max(8, int(round(width * scale)))
        if new_width > self.max_width:
            new_width = self.max_width
        resized = cv2.resize(
            gray, (new_width, self.input_height), interpolation=cv2.INTER_CUBIC
        )
        if new_width < self.max_width:
            padded = np.full(
                (self.input_height, self.max_width), 255, dtype=np.uint8
            )
            padded[:, :new_width] = resized
            resized = padded
        normalised = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        return normalised[None, None, :, :]

    def log_probs(self, crop: np.ndarray) -> Optional[np.ndarray]:
        """Log-probabilities ``[T, C]`` of one line crop, or None.

        The greedy decode below is one consumer of these frames; the
        closed-vocabulary header decode (``brta_grammar.HeaderLexicon``) scores
        every legal spelling on the same frames, so both see one inference.
        """
        if not self.available or crop is None or crop.size == 0:
            return None
        tensor = self._prepare(crop)
        if tensor is None:
            return None
        try:
            output = self.session.run(None, {self.input_name: tensor})[0]
        except Exception as exc:  # noqa: BLE001
            logger.error("Plate recognizer inference failed: %s", exc)
            return None
        return self._to_log_probs(output)

    @staticmethod
    def _to_log_probs(output: np.ndarray) -> Optional[np.ndarray]:
        """``[T, C]`` log-softmax from a ``[1, T, C]`` or ``[T, 1, C]`` output."""
        scores = np.asarray(output, dtype=np.float32)
        if scores.ndim != 3:
            return None
        # The time axis is the one that is neither the batch (1) nor the class
        # axis; the class axis is always the last one.
        if scores.shape[0] == 1 and scores.shape[1] != 1:
            scores = scores[0]  # [T, C]
        elif scores.shape[1] == 1:
            scores = scores[:, 0]  # [T, C]
        else:
            return None
        scores = scores - scores.max(axis=1, keepdims=True)
        return scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))

    def _decode(self, output: np.ndarray) -> Tuple[str, float]:
        """Greedy CTC decode of ``[1, T, C]`` or ``[T, 1, C]`` log-probabilities."""
        log_probs = self._to_log_probs(output)
        if log_probs is None:
            return "", 0.0
        probs = np.exp(log_probs)
        best = probs.argmax(axis=1)

        chars: List[str] = []
        confidences: List[float] = []
        previous = -1
        for timestep, index in enumerate(best):
            index = int(index)
            if index != 0 and index != previous and index < len(self.charset):
                chars.append(self.charset[index])
                confidences.append(float(probs[timestep, index]))
            previous = index
        if not chars:
            return "", 0.0
        return "".join(chars), float(np.mean(confidences))
