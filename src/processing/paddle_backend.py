"""
Version-tolerant wrappers around PaddleOCR 3.x detector and recognizer.

PaddleOCR 3.2+ exposes standalone ``TextDetection`` / ``TextRecognition``
pipelines. Using them loads each model exactly once and lets us run
enhancement between detection and recognition.

Paddle 3.3 + oneDNN can raise
``ConvertPirAttribute2RuntimeAttribute not support ...`` on CPU, so
``enable_mkldnn`` is configurable and off by default.
"""
import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from paddleocr import TextDetection, TextRecognition
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "paddleocr >= 3.2 is required (TextDetection/TextRecognition API). "
        "Upgrade with: pip install -U 'paddleocr>=3.2'"
    ) from exc

TextResult = Optional[Tuple[str, float]]


def _as_dict(result) -> dict:
    """PaddleOCR result objects behave like dicts but are not always dicts."""
    if isinstance(result, dict):
        return result
    payload = getattr(result, "json", None)
    if isinstance(payload, dict):
        inner = payload.get("res")
        return inner if isinstance(inner, dict) else payload
    return {}


class DetBackend:
    """Text-line detection (DBNet / PP-OCR det)."""

    def __init__(
        self,
        device: str = "cpu",
        limit_side_len: int = 960,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.5,
        enable_mkldnn: bool = False,
        model_name: Optional[str] = None,
        engine: Optional[str] = None,
    ) -> None:
        kwargs = dict(
            device=device,
            limit_side_len=int(limit_side_len) if limit_side_len else None,
            box_thresh=float(box_thresh),
            unclip_ratio=float(unclip_ratio),
            enable_mkldnn=bool(enable_mkldnn),
        )
        if model_name:
            kwargs["model_name"] = model_name
        if engine:
            kwargs["engine"] = engine
        self._det = TextDetection(**kwargs)

    def detect_polys(self, image: np.ndarray) -> List[Tuple[np.ndarray, float]]:
        """Return [(polygon_Nx2, score), ...] for one BGR image."""
        pairs: List[Tuple[np.ndarray, float]] = []
        for result in self._det.predict(image) or []:
            data = _as_dict(result)
            polys = data.get("dt_polys")
            if polys is None:
                continue
            scores = data.get("dt_scores")
            if scores is None:
                scores = [1.0] * len(polys)
            for poly, score in zip(polys, scores):
                pairs.append(
                    (np.asarray(poly, dtype=np.float32).reshape(-1, 2), float(score))
                )
        return pairs


class RecBackend:
    """Text-line recognition (SVTR / PP-OCR rec)."""

    def __init__(
        self,
        device: str = "cpu",
        enable_mkldnn: bool = False,
        model_name: Optional[str] = None,
        engine: Optional[str] = None,
    ) -> None:
        kwargs = dict(device=device, enable_mkldnn=bool(enable_mkldnn))
        if model_name:
            kwargs["model_name"] = model_name
        if engine:
            kwargs["engine"] = engine
        self._rec = TextRecognition(**kwargs)

    def recognize_many(self, crops: Sequence[np.ndarray]) -> List[TextResult]:
        """Recognize several crops in one batched call."""
        crops = [c for c in crops if c is not None and getattr(c, "size", 0)]
        if not crops:
            return []

        try:
            results = self._rec.predict(list(crops))
        except Exception as exc:  # noqa: BLE001 - batch may be rejected
            logger.debug("Batched recognition failed (%s); retrying one by one.", exc)
            results = []
            for crop in crops:
                try:
                    results.extend(self._rec.predict(crop) or [])
                except Exception as inner:  # noqa: BLE001
                    logger.error("Recognition failed: %s", inner)
                    results.append(None)

        out: List[TextResult] = []
        for result in results:
            data = _as_dict(result)
            text, score = "", 0.0

            # --- modern 3.x format: rec_texts / rec_scores ---
            if "rec_texts" in data:
                texts = data.get("rec_texts") or []
                scores = data.get("rec_scores") or [0.0] * len(texts)
                for candidate, candidate_score in zip(texts, scores):
                    if float(candidate_score) > score:
                        text, score = str(candidate), float(candidate_score)

            # --- legacy / single-line format: rec_text / rec_score ---
            elif "rec_text" in data:
                text = str(data.get("rec_text") or "")
                score = float(data.get("rec_score") or 0.0)

            out.append((text, score) if text else None)
        return out
