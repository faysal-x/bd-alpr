"""
Conditional super-resolution + CLAHE contrast enhancement.

If the crop height is < 24 px, FSRCNN 3× is used (fallback to bicubic
if the model file is missing). Otherwise, fast unsharp masking is applied.
"""
import logging
import os
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class Enhancer:
    def __init__(
        self,
        sr_model_path: str,
        sr_scale: int = 3,
        low_res_height_threshold: int = 24,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        unsharp_sigma: float = 1.0,
        unsharp_amount: float = 1.5,
    ) -> None:
        self.sr_model_path = sr_model_path
        self.sr_scale = sr_scale
        self.low_res_height_threshold = low_res_height_threshold
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.unsharp_sigma = unsharp_sigma
        self.unsharp_amount = unsharp_amount

        self.sr: cv2.dnn_superres.DnnSuperResImpl = None
        self._init_sr()

    def _init_sr(self) -> None:
        if not os.path.isfile(self.sr_model_path):
            logger.warning(
                "Super-resolution model not found at %s. "
                "Falling back to bicubic upscaling.",
                self.sr_model_path,
            )
            self.sr = None
            return
        try:
            self.sr = self._make_sr()
            self.sr.readModel(self.sr_model_path)
            self.sr.setModel("fsrcnn", self.sr_scale)
            logger.info("Loaded super-resolution model: %s", self.sr_model_path)
        except Exception as exc:
            logger.error("Failed to load super-resolution model: %s", exc)
            self.sr = None

    @staticmethod
    def _make_sr():
        """Build the super-res object across OpenCV 4.x and 5.x bindings."""
        module = cv2.dnn_superres
        factory = getattr(module, "DnnSuperResImpl_create", None)
        if factory is not None:
            return factory()
        impl = getattr(module, "DnnSuperResImpl", None)
        if impl is not None and hasattr(impl, "create"):
            return impl.create()
        raise AttributeError(
            "cv2.dnn_superres exposes no super-resolution factory; "
            "install opencv-contrib-python (not opencv-python-headless)"
        )

    def enhance(self, crop: np.ndarray) -> np.ndarray:
        """Apply conditional enhancement to a text crop."""
        if crop is None or crop.size == 0:
            return crop

        h, _ = crop.shape[:2]

        if h < self.low_res_height_threshold:
            return self._apply_clahe(self._upscale(crop))

        # Fast unsharp masking + CLAHE
        return self._apply_clahe(self._apply_unsharp(crop))

    def variants(self, crop: np.ndarray):
        """Return candidate pre-processings so recognition can pick the best.

        Low-resolution crops get both a super-resolved and a sharpened
        bicubic version: super-resolution wins on clean glyphs, bicubic wins
        when the source is blocky or heavily compressed.
        """
        if crop is None or crop.size == 0:
            return []

        h, w = crop.shape[:2]
        if h >= self.low_res_height_threshold:
            return [self._apply_clahe(self._apply_unsharp(crop))]

        candidates = [self._apply_clahe(self._upscale(crop))]

        bicubic = cv2.resize(
            crop,
            (w * self.sr_scale, h * self.sr_scale),
            interpolation=cv2.INTER_CUBIC,
        )
        sharpened = self._apply_clahe(self._apply_unsharp(bicubic))
        if sharpened.shape != candidates[0].shape or not np.array_equal(
            sharpened, candidates[0]
        ):
            candidates.append(sharpened)
        return candidates

    def _upscale(self, crop: np.ndarray) -> np.ndarray:
        """Neural super-resolution, falling back to bicubic."""
        h, w = crop.shape[:2]
        if self.sr is not None:
            try:
                return self.sr.upsample(crop)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Super-resolution failed: %s. Falling back to bicubic.", exc
                )
        return cv2.resize(
            crop,
            (w * self.sr_scale, h * self.sr_scale),
            interpolation=cv2.INTER_CUBIC,
        )

    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid_size,
        )
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = clahe.apply(l)
            lab = cv2.merge((l, a, b))
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return clahe.apply(image)

    def _apply_unsharp(self, image: np.ndarray) -> np.ndarray:
        gaussian = cv2.GaussianBlur(image, (0, 0), self.unsharp_sigma)
        return cv2.addWeighted(
            image,
            1 + self.unsharp_amount,
            gaussian,
            -self.unsharp_amount,
            0,
        )
