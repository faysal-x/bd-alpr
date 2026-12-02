"""
Locate a license plate inside a vehicle crop.

Two backends, in order:

1. ``models/plate_det/plate_det.onnx`` -- the YOLO plate detector trained on
   Bangla plates by ``notebooks/train_bangla_plate_detector_colab.ipynb``.
   It is used whenever the file exists, because it actually sees Bangla
   glyphs; PP-OCR's text detector does not.
2. PP-OCR text boxes -- the previous behaviour, kept as the fallback: a plate
   is a text line with plate-like geometry (wide, short, low on the vehicle).

Both return one :class:`PlateCandidate` in crop coordinates.

The trained detector boxes the whole plate, two printed lines included, while
PP-OCR boxes the single text line the recognisers were trained on. The whole
plate is tried first: a text-line box hides one half of a BRTA plate (the
header or the number), which is then hunted for above the box.
``PlateReader.read_whole`` crops, rectifies and enhances that whole box, so
both printed lines are read from one image. The text line stays as the second
candidate for photographs where the trained detector misses the plate and
PP-OCR still sees a row, and ``second_look_below`` keeps a weak whole-plate
reading from hiding an easy text-line one.
"""
import logging
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from src.processing.brta_postprocess import postprocess_top_line
from src.processing.detector import TextDetector
from src.processing.plate_detector import PlateDetectorONNX

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]

# A header only outranks the number when the reading behind it is this sure:
# a two-letter word pulled off a bad crop can still snap to a region name.
TRUSTED_HEADER_CONFIDENCE = 0.6


class PlateReading(NamedTuple):
    """One recognized plate in full-image coordinates.

    ``text`` is the full reading (``top bottom``); the line fields say which
    part of it was actually read, so a number-only plate stays visible as one.
    """

    text: str
    confidence: float
    plate_box: Box
    vehicle_box: Box
    vehicle: str
    vehicle_confidence: float
    script: str = ""
    top_text: str = ""
    bottom_text: str = ""
    low_confidence_lines: Tuple[str, ...] = ()

    @property
    def has_top_line(self) -> bool:
        return bool(self.top_text)

    @property
    def full_text(self) -> str:
        return self.text


class PlateCandidate(NamedTuple):
    box: Box
    score: float
    # True for the trained detector's whole-plate box, which covers both
    # printed lines; the reader rectifies and enhances that one before OCR.
    whole: bool = False


def _digit_count(text: str) -> int:
    """Bengali or ASCII digits in a reading."""
    return sum(
        1
        for char in text or ""
        if char.isdigit() or "\u09e6" <= char <= "\u09ef"
    )


def _reading_score(attempt, confidence: float, whole: bool = False):
    """Rank one attempt: a trusted header first, then the tighter framing.

    Raw confidence alone let a whole-plate reading win with a fragment of the
    number (``১১-১২৬`` of ``১১-১২৩৪``) or with Latin garbage that happened to
    carry more digits (``৭-৬৮৪৬৪৪`` for ``MH13BN8454``). A whole-plate read is
    therefore preferred only when it recovers a header the line read did not:
    every other case keeps the tighter text-line crop, which these line
    models read better. ``confidence`` stays the tie-break within a framing.
    """
    # Only a header that names a real BRTA plate, read with some confidence,
    # counts: a garbled word off a bad crop must not outrank a clean number
    # just by existing (h.jpg's "সি ৮ ৯৮" at 0.47 did exactly that).
    header = getattr(attempt, "top_text", "") or ""
    low = tuple(getattr(attempt, "low_confidence_lines", ()) or ())
    trusted_header = (
        bool(header)
        and "top" not in low
        and float(confidence) >= TRUSTED_HEADER_CONFIDENCE
        and bool(postprocess_top_line(header).is_valid_brta)
    )
    return (trusted_header, 0 if whole else 1, float(confidence))


def _close_boxes(a: Box, b: Box, iou_threshold: float = 0.9) -> bool:
    """Whether two boxes are the same rectangle (so one read is enough).

    Containment is deliberately not enough: a text line *inside* the detected
    plate box is a different, tighter framing and has to be kept as its own
    candidate.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    if inter_w <= 0 or inter_h <= 0:
        return False
    inter = inter_w * inter_h
    union = (
        (ax2 - ax1) * (ay2 - ay1)
        + (bx2 - bx1) * (by2 - by1)
        - inter
    )
    return union > 0 and inter / union >= iou_threshold


def find_plates(
    frame: np.ndarray,
    car_detector,
    plate_locator: "PlateLocator",
    read,
    max_cars: int = 5,
    read_region=None,
    read_whole=None,
    read_header=None,
):
    """
    Full chain for one image: vehicles -> plate box -> text.

    ``read`` is called as ``read(crop, box)`` and returns a reading with
    ``text``/``confidence`` (a plain tuple also works); ``read_whole`` is the
    same for a whole-plate box, and ``read_header(region, box)`` returns the
    header row of the plate in ``box`` alone - used to complete a reading
    whose crop stopped at the number row. Returns (readings, vehicles). If vehicles are found but no plate can
    be read inside them, the whole frame is searched once as a fallback, which
    covers plate close-ups and heavily cropped cars.
    """
    h, w = frame.shape[:2]
    vehicles = car_detector.detect(frame) if car_detector is not None else []

    whole_image = [((0, 0, w, h), "whole-image", 0.0)]
    if vehicles:
        regions = [(v.box, v.label, v.score) for v in vehicles[: max(1, max_cars)]]
        # Vehicles first, then one whole-frame pass in case the plates were
        # missed inside the crops (heavy crop, odd angle, plate close-up).
        passes = [regions, whole_image]
    else:
        # No vehicle found at all: the image is probably a plate close-up.
        passes = [whole_image]

    readings: List[PlateReading] = []
    for region_list in passes:
        for car_box, label, car_score in region_list:
            x1, y1, x2, y2 = car_box
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Text line first; the trained detector's plate box (and the
            # whole-region Tesseract read) only when that reading is weak.
            options: List[Optional[PlateCandidate]] = list(
                plate_locator.candidates(crop)
            )
            options.append(None)
            # The plate box covers both printed rows; the text line inside it
            # covers one. The header row is read from the wide box.
            whole_box = next(
                (
                    candidate.box
                    for candidate in options
                    if candidate is not None
                    and getattr(candidate, "whole", False)
                ),
                None,
            )
            result, plate_box, best = None, None, -1.0
            best_score = None
            used_whole = False
            for candidate in options:
                if candidate is None:
                    # The region-level Tesseract fallback is comparatively
                    # slow: only reach for it when no candidate read cleared
                    # second_look_below.
                    if (
                        result is not None
                        and best >= plate_locator.second_look_below
                    ):
                        break
                    # Bangla text is often invisible to the PP-OCR detector;
                    # let the region-level Tesseract fallback try the crop.
                    attempt = read_region(crop) if read_region is not None else None
                    attempt_box = None
                else:
                    # A whole-plate candidate goes through the crop/rectify/
                    # enhance path; when that path is switched off (or has
                    # nothing to say) the box is still read the plain way, so
                    # a plate only the wide box finds is not lost.
                    used_whole = False
                    if getattr(candidate, "whole", False) and read_whole:
                        attempt = read_whole(crop, candidate.box)
                        used_whole = attempt is not None
                    else:
                        attempt = None
                    if attempt is None:
                        attempt = read(crop, candidate.box)
                    attempt_box = candidate.box
                if attempt is None:
                    continue
                confidence = (
                    attempt.confidence
                    if hasattr(attempt, "confidence")
                    else attempt[1]
                )
                score = _reading_score(attempt, confidence, used_whole)
                if best_score is None or score > best_score:
                    result, plate_box, best = attempt, attempt_box, confidence
                    best_score = score
                # Both framings are always read: each wins on some
                # photographs, and a confident read off one says nothing about
                # the other (f.jpg read "মাগুরা-ল ১-৪" off the wide plate box
                # and "চট্টগ্রাম-গ ১১-০০৪২" off the text line).
            if result is None:
                continue

            if hasattr(result, "text"):
                text, confidence = result.text, result.confidence
                script = getattr(result, "script", "") or ""
            else:  # plain (text, confidence) tuple
                text, confidence = result[0], result[1]
                script = ""
            top_text = getattr(result, "top_text", "") or ""
            bottom_text = getattr(result, "bottom_text", "") or ""
            low_lines = tuple(
                getattr(result, "low_confidence_lines", ()) or ()
            )

            if plate_box is not None:
                px1, py1, px2, py2 = plate_box
                box = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)
            else:
                fb = getattr(result, "box", None) or (
                    0, 0, crop.shape[1], crop.shape[0]
                )
                box = (x1 + fb[0], y1 + fb[1], x1 + fb[2], y1 + fb[3])

            # A Bangla number row always has a header row printed above it,
            # and the box that read the number cleanly is usually the one that
            # cut the header off. Read that row from the plate box the locator
            # found (a whole-plate crop, rectified) and complete the reading,
            # so a plate is never reported as a number alone.
            if (
                read_header is not None
                and not top_text
                and script == "bangla"
                and _digit_count(text) >= 3
            ):
                if whole_box is not None:
                    hx1, hy1, hx2, hy2 = whole_box
                    header_box = (x1 + hx1, y1 + hy1, x1 + hx2, y1 + hy2)
                else:
                    header_box = box
                header = read_header(frame, header_box)
                header_text = getattr(header, "text", "") or ""
                if header_text and header_text not in text:
                    top_text = header_text
                    text = f"{header_text} {text}".strip()
                    low_lines = tuple(
                        line for line in low_lines if line != "top"
                    )

            readings.append(
                PlateReading(
                    text=text,
                    confidence=confidence,
                    plate_box=box,
                    vehicle_box=car_box,
                    vehicle=label,
                    vehicle_confidence=car_score,
                    script=script,
                    top_text=top_text,
                    bottom_text=bottom_text,
                    low_confidence_lines=low_lines,
                )
            )
        if readings:
            break

    # Keep one row per distinct plate text, best confidence wins.
    best: dict = {}
    for reading in readings:
        previous = best.get(reading.text)
        if previous is None or reading.confidence > previous.confidence:
            best[reading.text] = reading
    kept = list(best.values())
    # The number-only read of a plate whose header was just attached is the
    # same plate twice: the full reading ends in the same number.
    texts = [reading.text for reading in kept]
    return [
        reading
        for reading in kept
        if not any(
            other != reading.text
            and reading.text
            and other.endswith(reading.text)
            for other in texts
        )
    ], vehicles


class PlateLocator:
    def __init__(
        self,
        detector: TextDetector,
        upscale: float = 2.0,
        min_aspect: float = 1.8,
        max_aspect: float = 8.0,
        min_height: int = 8,
        min_width_ratio: float = 0.12,
        max_height_ratio: float = 0.45,
        width_weight: float = 0.55,
        aspect_weight: float = 0.35,
        position_weight: float = 0.1,
        model_path: Optional[str] = "models/plate_det/plate_det.onnx",
        model_input_size: int = 768,
        model_conf: float = 0.25,
        model_iou: float = 0.45,
        second_look_below: float = 0.6,
    ) -> None:
        self.detector = detector
        self.width_weight = float(width_weight)
        self.aspect_weight = float(aspect_weight)
        self.position_weight = float(position_weight)
        self.upscale = float(upscale)
        self.min_aspect = float(min_aspect)
        self.max_aspect = float(max_aspect)
        self.min_height = int(min_height)
        self.min_width_ratio = float(min_width_ratio)
        self.max_height_ratio = float(max_height_ratio)
        # A detector-box reading below this confidence is re-read on the
        # PP-OCR text line, which sometimes hugs the printed row more tightly.
        self.second_look_below = float(second_look_below)

        # Optional trained plate detector; PP-OCR text boxes are the fallback.
        self.plate_model: Optional[PlateDetectorONNX] = None
        if model_path:
            path = Path(model_path)
            if path.is_file():
                try:
                    self.plate_model = PlateDetectorONNX(
                        str(path),
                        input_size=model_input_size,
                        conf_threshold=model_conf,
                        iou_threshold=model_iou,
                    )
                except Exception as exc:  # noqa: BLE001 - fall back to text
                    logger.error("Plate model %s not usable: %s", path, exc)
            else:
                logger.info(
                    "No plate model at %s - locating plates with PP-OCR text boxes",
                    path,
                )

    def locate(self, vehicle_crop: np.ndarray) -> Optional[PlateCandidate]:
        """Return the most plate-like box inside a vehicle crop."""
        candidates = self.candidates(vehicle_crop)
        return candidates[0] if candidates else None

    def candidates(self, vehicle_crop: np.ndarray) -> List[PlateCandidate]:
        """Plate boxes to read, most promising first.

        The PP-OCR text line comes first because its box is the single printed
        row the recognisers were trained on; the trained detector's plate box
        follows, for the many photographs where no Bangla text line is found.
        Identical boxes are reported once.
        """
        if vehicle_crop is None or vehicle_crop.size == 0:
            return []
        found: List[PlateCandidate] = []
        if self.plate_model is not None:
            model_box = self._locate_with_model(vehicle_crop)
            if model_box is not None:
                # Whole plate first: it carries both printed lines, so the
                # header is never left outside the crop.
                found.append(model_box._replace(whole=True))
        text_box = self._locate_with_text(vehicle_crop)
        if text_box is not None and not any(
            _close_boxes(text_box.box, other.box) for other in found
        ):
            found.append(text_box)
        return found

    def _locate_with_model(self, crop: np.ndarray) -> Optional[PlateCandidate]:
        """
        Best model box.

        The trained detector already knows what a Bangla plate looks like --
        including the tall two-line plates (median aspect 1.5) that the
        text-box filter below rejects -- so only a sanity check is applied.
        """
        h, w = crop.shape[:2]
        boxes = self.plate_model.detect(crop)
        candidates = [
            PlateCandidate(plate.box, plate.score)
            for plate in boxes
            if (plate.box[2] - plate.box[0]) >= 12
            and (plate.box[3] - plate.box[1]) >= 8
            and 0.5 <= (plate.box[2] - plate.box[0]) / max(plate.box[3] - plate.box[1], 1) <= 12.0
            and (plate.box[2] - plate.box[0]) * (plate.box[3] - plate.box[1]) >= 4e-4 * w * h
        ]
        if not candidates:
            logger.debug("Plate model found nothing; falling back to text boxes")
            return None
        return max(candidates, key=lambda c: c.score)

    def _locate_with_text(self, vehicle_crop: np.ndarray) -> Optional[PlateCandidate]:
        """Previous behaviour: the most plate-shaped PP-OCR text line."""
        scale = 1.0
        work = vehicle_crop
        if self.upscale > 1.0:
            h, w = vehicle_crop.shape[:2]
            work = cv2.resize(
                vehicle_crop,
                (int(w * self.upscale), int(h * self.upscale)),
                interpolation=cv2.INTER_CUBIC,
            )
            scale = self.upscale

        work_h, work_w = work.shape[:2]
        candidates: List[PlateCandidate] = []

        for box in self.detector.detect(work):
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            if height < self.min_height:
                continue
            aspect = width / max(height, 1)
            if not (self.min_aspect <= aspect <= self.max_aspect):
                continue
            if width < self.min_width_ratio * work_w:
                continue
            if height > self.max_height_ratio * work_h:
                continue

            # Plates dominate the text inside a vehicle crop: they are about
            # 3.5:1 and much wider than any other line. Width therefore leads,
            # because a dealer watermark below the plate has a nearly identical
            # aspect ratio and would otherwise win on position alone.
            aspect_score = 1.0 - min(abs(aspect - 3.5) / 3.5, 1.0)
            width_score = width / work_w
            position_score = ((y1 + y2) / 2.0) / work_h
            score = (
                self.width_weight * width_score
                + self.aspect_weight * aspect_score
                + self.position_weight * position_score
            )

            candidates.append(
                PlateCandidate(
                    (
                        int(x1 / scale),
                        int(y1 / scale),
                        int(x2 / scale),
                        int(y2 / scale),
                    ),
                    score,
                )
            )

        if not candidates:
            return None
        return max(candidates, key=lambda c: c.score)
