"""
Bounding-box and stabilized-text overlay renderer.
"""
from typing import List, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


class Visualizer:
    def __init__(
        self,
        show_boxes: bool = True,
        show_text: bool = True,
        box_color: Tuple[int, int, int] = (0, 255, 0),
        text_color: Tuple[int, int, int] = (0, 255, 0),
        font_scale: float = 0.6,
        thickness: int = 2,
    ) -> None:
        self.show_boxes = show_boxes
        self.show_text = show_text
        self.box_color = box_color
        self.text_color = text_color
        self.font_scale = font_scale
        self.thickness = thickness

    def draw(
        self,
        image: np.ndarray,
        detections: List[Tuple[Box, str]],
    ) -> np.ndarray:
        vis = image.copy()
        for (x1, y1, x2, y2), text in detections:
            if self.show_boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), self.box_color, self.thickness)

            if self.show_text and text:
                (text_w, text_h), baseline = cv2.getTextSize(
                    text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    self.thickness,
                )
                cv2.rectangle(
                    vis,
                    (x1, y1 - text_h - baseline),
                    (x1 + text_w, y1),
                    self.box_color,
                    -1,
                )
                cv2.putText(
                    vis,
                    text,
                    (x1, y1 - baseline),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    self.text_color,
                    self.thickness,
                )
        return vis
