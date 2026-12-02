"""Crop one *whole* number plate, then rectify and enhance it for OCR.

Why this exists
---------------
Reading a plate from a text-line box loses half of it: PP-OCR returns the box
of a single printed row, so a two-line BRTA plate reaches the recognisers with
either the header (``ঢাকা মেট্রো-গ``) or the number missing. The missing line
then has to be hunted for in a strip above the box, and that hunt is fragile -
it depends on Tesseract segmenting small glyphs next to the plate frame.

This module cuts the plate out as one object instead:

1. the trained plate detector's box, widened by :func:`expand_box`, holds both
   printed lines;
2. the crop is rectified: a four-point perspective warp when the plate is a
   clear quadrilateral (:func:`plate_quad`), a small rotation otherwise
   (:func:`deskew_plate`);
3. the rectified plate is enhanced once - super-resolution when it is tiny,
   then CLAHE + unsharp - and upscaled to the height the models expect;
4. the printed rows are found from the ink projection (:func:`split_lines`)
   so each line is handed to the line recogniser on its own, instead of one
   box covering two rows.

Rectification and row finding follow the usual ALPR recipe: detect the plate's
four corners, map them onto a rectangle with ``cv2.getPerspectiveTransform`` +
``cv2.warpPerspective`` (INTER_CUBIC, BORDER_REPLICATE), and preserve the
crop's aspect ratio - squashing the plate to a fixed width is what makes
glyphs unrecognisable. The binary mask here is only used to find edges and
rows; the image handed to OCR keeps its grey levels.
"""
import logging
from typing import List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]
Band = Tuple[int, int]

# Margin around the detector box: plates are printed close to their border,
# and the detector box tends to sit a few pixels inside it.
PLATE_PAD_X = 0.04
PLATE_PAD_Y = 0.08

# Height the models are happiest with. The CTC line model resizes to 32 px on
# its own; Tesseract wants ~30-60 px tall lines, and 96 keeps a two-line plate
# readable after the row split without inventing detail.
TARGET_HEIGHT = 96

# A quadrilateral has to cover this share of the crop to be believed.
MIN_QUAD_AREA = 0.25
# Rotation below this is not worth resampling; above the maximum the "tilt" is
# a wrongly detected contour, not a tilted plate.
MIN_DESKEW_DEGREES = 1.0
MAX_DESKEW_DEGREES = 20.0
# A row of glyphs has to reach this share of the busiest row's ink.
MIN_ROW_FRACTION = 0.25
# Runs of ink separated by less than this share of the crop height are one
# band (a dot or a matra breaks the projection for a row or two).
MIN_ROW_GAP = 0.03
# Two printed rows can touch on a small plate: one band at least this tall is
# then split at its deepest valley if the valley is this much lighter than the
# rows on either side.
SPLIT_MIN_HEIGHT = 0.45
SPLIT_VALLEY_RATIO = 0.6


class PlateCrop(NamedTuple):
    """One whole-plate crop, ready for OCR.

    ``image`` is rectified, enhanced and upscaled; ``box`` is where it came
    from in the caller's coordinates; ``method`` says how it was rectified
    (``"quad"``, ``"deskew"`` or ``"none"``); ``bands`` are the printed rows,
    top first, as ``(y1, y2)`` slices of ``image``.
    """

    image: np.ndarray
    box: Box
    method: str
    bands: Tuple[Band, ...]


def expand_box(
    box: Box,
    shape: Tuple[int, ...],
    pad_x: float = PLATE_PAD_X,
    pad_y: float = PLATE_PAD_Y,
) -> Box:
    """Widen a plate box by a fraction of its size, clamped to the image.

    The detector hugs the printed area; the plate border - and with it the
    lower half of a header's matras - sits just outside that box.
    """
    x1, y1, x2, y2 = box
    height, width = shape[:2]
    pad_x_px = int(round((x2 - x1) * pad_x))
    pad_y_px = int(round((y2 - y1) * pad_y))
    return (
        max(0, x1 - pad_x_px),
        max(0, y1 - pad_y_px),
        min(width, x2 + pad_x_px),
        min(height, y2 + pad_y_px),
    )


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def _stroke_response(image: np.ndarray) -> np.ndarray:
    """Per-pixel dark-stroke response (black-hat), 0..255.

    Plate glyphs are dark strokes thinner than the black-hat kernel, whatever
    the plate's paint and lighting are. Thresholding the raw grey level
    instead marks a dark plate border, a shadow or JPEG texture as "ink", and
    on a small crop that merges both printed rows into one.
    """
    gray = _gray(image)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    if float(response.max()) < 8:  # light glyphs on a dark plate
        response = cv2.bitwise_not(gray)
    return response


def ink_mask(image: np.ndarray) -> np.ndarray:
    """Binary mask of the glyph pixels of a plate."""
    response = _stroke_response(image)
    _, binary = cv2.threshold(
        response, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def row_profile(image: np.ndarray) -> np.ndarray:
    """Ink weight of every row of a plate crop (the vertical projection)."""
    return _stroke_response(image).sum(axis=1).astype(np.float32)


def order_quad(points: np.ndarray) -> np.ndarray:
    """Order four points top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    total = points.sum(axis=1)
    difference = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[int(np.argmin(total))]       # top-left
    ordered[2] = points[int(np.argmax(total))]       # bottom-right
    ordered[1] = points[int(np.argmin(difference))]  # top-right
    ordered[3] = points[int(np.argmax(difference))]  # bottom-left
    return ordered


def plate_quad(image: np.ndarray) -> Optional[np.ndarray]:
    """Corners of the plate inside ``image``, or None when there is no quad.

    The plate border is the strongest four-sided contour in a crop that is
    mostly plate. A contour that is not four-sided still gives a usable quad
    through its minimum-area rectangle, as long as that rectangle covers
    enough of the crop - which is also what rejects a random scene crop.
    """
    if image is None or image.size == 0:
        return None
    gray = _gray(image)
    height, width = gray.shape[:2]
    if height < 12 or width < 12:
        return None

    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    area_total = float(height * width)
    best = None
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = float(cv2.contourArea(contour))
        if area < MIN_QUAD_AREA * area_total:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            candidate = order_quad(approx.reshape(4, 2))
        else:
            # No clean quad: the plate's minimum-area rectangle is enough for
            # a rotation, and warp_plate rejects an implausible aspect.
            candidate = order_quad(cv2.boxPoints(cv2.minAreaRect(contour)))
        if best is None or area > best[0]:
            best = (area, candidate)
    return best[1] if best is not None else None


def warp_plate(image: np.ndarray, quad: np.ndarray) -> Optional[np.ndarray]:
    """Rectify a four-corner plate into a rectangle, keeping its aspect.

    Sizes come from the quad itself, so the plate is never squashed to a
    guessed width: ``cv2.getPerspectiveTransform`` maps exactly the four
    corners onto the rectangle.
    """
    top_left, top_right, bottom_right, bottom_left = order_quad(quad)
    width = int(
        round(
            max(
                np.linalg.norm(top_right - top_left),
                np.linalg.norm(bottom_right - bottom_left),
            )
        )
    )
    height = int(
        round(
            max(
                np.linalg.norm(bottom_left - top_left),
                np.linalg.norm(bottom_right - top_right),
            )
        )
    )
    if width < 12 or height < 8:
        return None
    aspect = width / float(height)
    if not (1.2 <= aspect <= 9.0):
        return None

    source = np.array(
        [top_left, top_right, bottom_right, bottom_left], dtype=np.float32
    )
    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def deskew_plate(image: np.ndarray) -> Optional[np.ndarray]:
    """Rotate a slightly tilted plate so its printed rows are horizontal."""
    if image is None or image.size == 0:
        return None
    mask = ink_mask(image)
    rows, columns = np.nonzero(mask)
    if rows.size < 40:
        return None

    points = np.column_stack((columns, rows)).astype(np.float32)
    angle = float(cv2.minAreaRect(points)[-1])
    # minAreaRect reports a box angle in (-90, 0]; fold it into (-45, 45].
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0
    if not (MIN_DESKEW_DEGREES <= abs(angle) <= MAX_DESKEW_DEGREES):
        return None

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = int(round(height * sine + width * cosine))
    new_height = int(round(height * cosine + width * sine))
    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rectify_plate(image: np.ndarray) -> Tuple[np.ndarray, str]:
    """Straighten a plate crop; returns ``(image, method)``.

    A four-corner warp is preferred because it removes perspective as well as
    rotation; the rotation-only path stays as the fallback for a crop whose
    border is not a clean quadrilateral.
    """
    if image is None or image.size == 0:
        return image, "none"

    quad = plate_quad(image)
    if quad is not None:
        warped = warp_plate(image, quad)
        if warped is not None and warped.size:
            return warped, "quad"

    deskewed = deskew_plate(image)
    if deskewed is not None and deskewed.size:
        return deskewed, "deskew"
    return image, "none"


def enhance_plate(
    image: np.ndarray,
    enhancer=None,
    target_height: int = TARGET_HEIGHT,
) -> np.ndarray:
    """Enhance a rectified plate and bring it to ``target_height``.

    The enhancer (super-resolution for tiny crops, CLAHE + unsharp otherwise)
    runs first, on the whole plate, so both printed lines are conditioned by
    the same pass. The upscale keeps the aspect ratio: only the height is
    fixed, never the width.
    """
    if image is None or image.size == 0:
        return image
    if enhancer is not None:
        try:
            image = enhancer.enhance(image)
        except Exception as exc:  # noqa: BLE001 - the raw crop still works
            logger.error("Plate enhancement failed: %s", exc)

    height, width = image.shape[:2]
    if target_height > 0 and height != target_height:
        scale = target_height / float(height)
        image = cv2.resize(
            image,
            (max(8, int(round(width * scale))), int(target_height)),
            interpolation=cv2.INTER_CUBIC,
        )
    return image


def _runs(active: np.ndarray) -> List[Band]:
    """Contiguous runs of True as ``(start, stop)`` slices."""
    bands: List[Band] = []
    start = None
    for index, flag in enumerate(active):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            bands.append((int(start), int(index)))
            start = None
    if start is not None:
        bands.append((int(start), int(active.size)))
    return bands


def _split_touching_rows(
    band: Band, profile: np.ndarray, height: int
) -> List[Band]:
    """Split one tall band into two rows at its deepest valley.

    On a small plate the two printed rows touch, so the projection never falls
    to zero between them. The valley is still there: the gap between the
    header's baseline and the number's top is lighter than either row. A
    single printed row has no such valley, which is what keeps a Latin plate
    from being cut in half.
    """
    top, bottom = band
    span = bottom - top
    if span < max(16, int(round(SPLIT_MIN_HEIGHT * height))):
        return [band]

    inner = profile[top:bottom]
    quarter = span // 4
    if quarter < 2 or span - quarter <= quarter:
        return [band]
    search = inner[quarter : span - quarter]
    cut = int(np.argmin(search)) + quarter
    valley = float(inner[cut])
    left = float(inner[:cut].max()) if cut else valley
    right = float(inner[cut:].max())
    if min(left, right) <= 0 or valley > SPLIT_VALLEY_RATIO * min(left, right):
        return [band]
    if cut < 4 or span - cut < 4:
        return [band]
    return [(top, top + cut), (top + cut, bottom)]


def split_lines(image: np.ndarray) -> Tuple[Band, ...]:
    """Find the printed rows of a plate from its ink projection.

    A BRTA plate prints two rows and the OCR line models read one row each, so
    the crop is split at the light gap between them. Rows are the runs of ink
    in the vertical projection; a run has to carry a reasonable share of the
    busiest row (the plate border does not), and rows that touch are separated
    at their valley.
    """
    if image is None or image.size == 0:
        return ()
    height = image.shape[0]
    rows = row_profile(image)
    if rows.size == 0 or rows.max() <= 0:
        return ()

    # Smooth so a single light row inside a glyph does not cut a line.
    profile = np.convolve(rows, np.array([1.0, 2.0, 1.0]) / 4.0, mode="same")
    threshold = max(1.0, MIN_ROW_FRACTION * float(profile.max()))
    bands = _runs(profile >= threshold)
    if not bands:
        return ()

    # Merge runs split by a dot or a matra, not by a printed gap.
    gap_limit = max(1, int(round(MIN_ROW_GAP * height)))
    merged: List[Band] = [bands[0]]
    for top, bottom in bands[1:]:
        last_top, last_bottom = merged[-1]
        if top - last_bottom <= gap_limit:
            merged[-1] = (last_top, bottom)
        else:
            merged.append((top, bottom))

    if len(merged) == 1:
        merged = _split_touching_rows(merged[0], profile, height)

    # A plate has at most two printed rows: keep the two with the most ink so
    # the plate border or a bracket cannot take the header's place.
    if len(merged) > 2:
        merged = sorted(merged, key=lambda b: float(rows[b[0] : b[1]].sum()), reverse=True)[:2]
        merged.sort()
    return tuple(b for b in merged if b[1] - b[0] >= 4)


def whole_plate_crop(
    region: np.ndarray,
    box: Box,
    enhancer=None,
    pad_x: float = PLATE_PAD_X,
    pad_y: float = PLATE_PAD_Y,
    target_height: int = TARGET_HEIGHT,
) -> PlateCrop:
    """Crop one plate as a whole, rectify it and enhance it once.

    ``region``/``box`` are in the caller's coordinates; the returned ``box``
    is the padded plate box and every other field is in crop coordinates.
    """
    if region is None or region.size == 0:
        return PlateCrop(np.empty((0, 0, 3), np.uint8), box, "none", ())

    padded = expand_box(box, region.shape, pad_x=pad_x, pad_y=pad_y)
    x1, y1, x2, y2 = padded
    crop = region[y1:y2, x1:x2]
    if crop.size == 0:
        return PlateCrop(np.empty((0, 0, 3), np.uint8), padded, "none", ())

    rectified, method = rectify_plate(crop)
    enhanced = enhance_plate(rectified, enhancer, target_height=target_height)
    return PlateCrop(enhanced, padded, method, split_lines(enhanced))
