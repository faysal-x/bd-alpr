"""
Character recognition using PaddleOCR's PP-OCR recognizer (Latin / digit).

For low-resolution crops several pre-processing variants are tried and the
highest-confidence reading wins (see ``recognize_best``). That is more robust
than always upscaling: neural super-resolution helps clean, tiny glyphs but
amplifies blocking artefacts on heavily compressed video.

Bangla is handled separately by ``bangla_recognizer.BanglaRecognizer``
(Tesseract ``ben+eng``), because PaddleOCR ships no Bengali model. The two are
combined in ``plate_reader.PlateReader``.
"""
import logging
from typing import Iterable, List, Optional, Tuple

import numpy as np

from src.processing.paddle_backend import RecBackend, TextResult

logger = logging.getLogger(__name__)


class TextRecognizer:
    def __init__(
        self,
        lang: str = "en",
        device: str = "cpu",
        confidence_threshold: float = 0.75,
        enable_mkldnn: bool = False,
        model_name: str = "PP-OCRv5_mobile_rec",
        engine: str = None,
        **kwargs,
    ) -> None:
        self.lang = lang
        self.confidence_threshold = float(confidence_threshold)
        self.backend = RecBackend(
            device=device,
            enable_mkldnn=enable_mkldnn,
            model_name=model_name,
            engine=engine,
        )

    def recognize(self, crop: np.ndarray) -> Optional[Tuple[str, float]]:
        """Return (text, confidence) or None if below threshold / failure."""
        return self.recognize_best([crop])

    def recognize_best(
        self, crops: Iterable[np.ndarray]
    ) -> Optional[Tuple[str, float]]:
        """Recognize pre-processed variants in one batch, keep the best read."""
        candidates: List[np.ndarray] = [
            c for c in crops if c is not None and getattr(c, "size", 0)
        ]
        if not candidates:
            return None

        results: List[TextResult] = self.backend.recognize_many(candidates)
        results = [r for r in results if r is not None]
        if not results:
            return None

        text, score = max(results, key=lambda item: item[1])
        if score < self.confidence_threshold or not text:
            return None
        return text, score
