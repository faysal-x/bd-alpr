"""
Plate detection with the YOLO ONNX model trained on Bangla plates.

``models/plate_det/plate_det.onnx`` is produced by
``notebooks/train_bangla_plate_detector_colab.ipynb`` (one class
``license_plate``).  Inference mirrors :mod:`src.processing.car_detector`:
letterbox to a square, decode the YOLO grid, NMS, map back to the crop.

Two export shapes are understood:

* ``(1, 4 + nc, anchors)`` -- a normal export; rows are ``cx, cy, w, h`` then
  class scores, in letterboxed pixels.
* ``(1, N, 6)`` -- an export made with ``nms=True``; rows are
  ``x1, y1, x2, y2, score, class``.

Using onnxruntime keeps the stack identical to the vehicle detector: no
PyTorch or ultralytics install is needed at run time.
"""
import logging
from typing import List, NamedTuple, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from src.processing.car_detector import nms

logger = logging.getLogger(__name__)


class PlateBox(NamedTuple):
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in the input image
    score: float


class PlateDetectorONNX:
    """YOLO-family ONNX plate detector (single class)."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 768,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        logger.info(
            "Plate detector ready (%s, %d px, conf>=%.2f)",
            model_path,
            self.input_size,
            self.conf_threshold,
        )

    def _letterbox(self, image: np.ndarray):
        h, w = image.shape[:2]
        ratio = min(self.input_size / w, self.input_size / h)
        new_w, new_h = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, np.uint8)
        pad_x, pad_y = (self.input_size - new_w) // 2, (self.input_size - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), ratio, (pad_x, pad_y)

    def detect(self, image: np.ndarray) -> List[PlateBox]:
        """Plate boxes in the coordinate system of ``image``, best first."""
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        blob, ratio, (pad_x, pad_y) = self._letterbox(image)
        try:
            output = np.squeeze(self.session.run(None, {self.input_name: blob})[0], 0)
        except Exception as exc:  # noqa: BLE001 - keep the stream alive
            logger.error("Plate detection failed: %s", exc)
            return []

        boxes, scores = self._decode(output)
        if boxes is None:
            return []

        keep: List[PlateBox] = []
        for index in nms(boxes, scores, self.iou_threshold):
            x1 = (boxes[index, 0] - pad_x) / ratio
            y1 = (boxes[index, 1] - pad_y) / ratio
            x2 = (boxes[index, 2] - pad_x) / ratio
            y2 = (boxes[index, 3] - pad_y) / ratio
            x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 1, w))
            y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 1, h))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            keep.append(PlateBox((x1, y1, x2, y2), float(scores[index])))
        return keep

    def _decode(self, output: np.ndarray):
        """Split a raw YOLO output into (N, 4) xyxy boxes and (N,) scores."""
        if output.ndim != 2:
            logger.error("Unexpected plate model output shape %s", output.shape)
            return None, None

        # Exported with nms=True: N x 6 = x1, y1, x2, y2, score, class.
        if output.shape[1] == 6:
            return output[:, :4], output[:, 4]

        # Normal export: (4 + classes, anchors); some exports transpose it.
        if output.shape[0] == 4 + max(output.shape[1] - 4, 1) and output.shape[0] < output.shape[1]:
            pass
        if output.shape[0] < output.shape[1]:
            output = output.T
        if output.shape[1] < 5:
            logger.error("Unexpected plate model output shape %s", output.shape)
            return None, None

        scores = output[:, 4:].max(axis=1)
        mask = scores >= self.conf_threshold
        if not mask.any():
            return None, None

        rows = output[mask]
        cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        boxes = np.stack(
            [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1
        )
        return boxes, scores[mask]
