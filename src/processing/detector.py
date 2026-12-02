"""
Fast text bounding-box detection using PaddleOCR's PP-OCR detector.

Two knobs matter for low-resolution input:

* ``limit_side_len`` -- the long side the frame is resized to before
  detection. Raise it to keep small glyphs from being blurred away in a
  high-resolution frame, at a roughly quadratic cost in detection time.
* ``upscale`` -- optional pre-upscale of the frame, e.g. 2.0 for 320x240
  input where the detector has almost no pixels to work with.
"""
import logging
from typing import List, Tuple

import cv2
import numpy as np

from src.processing.paddle_backend import DetBackend

logger = logging.getLogger(__name__)


class TextDetector:
    def __init__(
        self,
        lang: str = "en",                 # kept for config compatibility
        device: str = "cpu",
        det_score_thresh: float = 0.5,
        limit_side_len: int = 960,
        det_box_thresh: float = 0.5,
        unclip_ratio: float = 1.5,
        upscale: float = 1.0,
        enable_mkldnn: bool = False,
        model_name: str = "PP-OCRv5_mobile_det",
        engine: str = None,
    ) -> None:
        self.lang = lang
        self.det_score_thresh = det_score_thresh
        self.upscale = float(upscale)
        self.backend = DetBackend(
            device=device,
            limit_side_len=limit_side_len,
            box_thresh=det_box_thresh,
            unclip_ratio=unclip_ratio,
            enable_mkldnn=enable_mkldnn,
            model_name=model_name,
            engine=engine,
        )

    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Return a list of (x1, y1, x2, y2) text bounding boxes."""
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        work = image
        scale = 1.0
        if self.upscale > 1.0:
            work = cv2.resize(
                image,
                (int(round(w * self.upscale)), int(round(h * self.upscale))),
                interpolation=cv2.INTER_CUBIC,
            )
            scale = 1.0 / self.upscale

        try:
            polys = self.backend.detect_polys(work)
        except Exception as exc:  # noqa: BLE001 - keep the stream alive
            logger.error("Detection failed: %s", exc)
            return []

        boxes: List[Tuple[int, int, int, int]] = []
        for poly, score in polys:
            if score < self.det_score_thresh:
                continue
            poly = poly * scale
            x1 = int(np.min(poly[:, 0]))
            y1 = int(np.min(poly[:, 1]))
            x2 = int(np.max(poly[:, 0]))
            y2 = int(np.max(poly[:, 1]))
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(x1 + 1, min(x2, w))
            y2 = max(y1 + 1, min(y2, h))
            boxes.append((x1, y1, x2, y2))

        return boxes
