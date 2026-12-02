"""
Vehicle detection with a YOLO ONNX model.

Uses onnxruntime directly, so no PyTorch / ultralytics install is needed.
Input is letterboxed to a square, output is decoded to (x1, y1, x2, y2)
boxes in the original image with class labels.
"""
import logging
from typing import List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

# COCO class ids of road vehicles
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class Vehicle(NamedTuple):
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in the full image
    score: float
    label: str


def _iou_one(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    union = area + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        overlaps = _iou_one(boxes[current], boxes[remaining])
        order = remaining[overlaps < iou_threshold]
    return keep


class CarDetector:
    """YOLO-family ONNX vehicle detector."""

    def __init__(
        self,
        model_path: str = "models/car_det/yolo11n.onnx",
        input_size: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        classes: Optional[Sequence[int]] = None,
    ) -> None:
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.classes = set(classes) if classes else set(VEHICLE_CLASSES)
        logger.info(
            "Vehicle detector ready (%s), classes=%s",
            model_path,
            sorted(self.classes),
        )

    def _letterbox(self, image: np.ndarray):
        h, w = image.shape[:2]
        ratio = min(self.input_size / w, self.input_size / h)
        new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, np.uint8)
        pad_x = (self.input_size - new_w) // 2
        pad_y = (self.input_size - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), ratio, (pad_x, pad_y)

    def detect(self, image: np.ndarray) -> List[Vehicle]:
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        blob, ratio, (pad_x, pad_y) = self._letterbox(image)
        try:
            output = self.session.run(None, {self.input_name: blob})[0]
        except Exception as exc:  # noqa: BLE001
            logger.error("Vehicle detection failed: %s", exc)
            return []

        predictions = np.squeeze(output, 0)
        # Expected (4 + num_classes, anchors); some exports transpose it.
        if predictions.shape[0] != 84 and predictions.shape[1] == 84:
            predictions = predictions.T
        predictions = predictions.T  # (anchors, 4 + classes)

        class_scores = predictions[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(class_ids.shape[0]), class_ids]
        mask = (scores >= self.conf_threshold) & np.isin(
            class_ids, list(self.classes)
        )
        if not mask.any():
            return []
        predictions, class_ids, scores = predictions[mask], class_ids[mask], scores[mask]

        # cx, cy, w, h in letterboxed pixels -> original image coordinates
        cx, cy, bw, bh = (
            predictions[:, 0],
            predictions[:, 1],
            predictions[:, 2],
            predictions[:, 3],
        )
        boxes = np.stack(
            [
                (cx - bw / 2 - pad_x) / ratio,
                (cy - bh / 2 - pad_y) / ratio,
                (cx + bw / 2 - pad_x) / ratio,
                (cy + bh / 2 - pad_y) / ratio,
            ],
            axis=1,
        )
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)

        vehicles: List[Vehicle] = []
        for index in nms(boxes, scores, self.iou_threshold):
            x1, y1, x2, y2 = (int(v) for v in boxes[index])
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            vehicles.append(
                Vehicle(
                    (x1, y1, x2, y2),
                    float(scores[index]),
                    VEHICLE_CLASSES.get(int(class_ids[index]), "vehicle"),
                )
            )
        return vehicles
