"""Small image helpers shared by the pipeline stages."""
from typing import Tuple

import numpy as np


def crop_with_padding(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    padding: float = 0.1,
) -> np.ndarray:
    """Crop the box, expanding it by ``padding`` of its size, clamped to the image."""
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = int(bw * padding), int(bh * padding)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    return image[y1:y2, x1:x2].copy()
