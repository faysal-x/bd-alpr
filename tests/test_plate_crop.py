"""Tests for the whole-plate crop: rectification, enhancement, row split.

The crop has to carry *both* printed lines and hand each one to OCR on its
own, so these tests build synthetic two-line plates (solid glyph blocks, no
font needed), tilt them and put them through the real geometry code.
"""

import cv2
import numpy as np

from src.processing.plate_crop import (
    enhance_plate,
    expand_box,
    ink_mask,
    order_quad,
    rectify_plate,
    split_lines,
    whole_plate_crop,
)
from src.processing.plate_locator import PlateCandidate, find_plates
from src.processing.plate_reader import HeaderRead, PlateReader, PlateText


# ----------------------------------------------------------------------
# synthetic plates
# ----------------------------------------------------------------------
def glyph_row(canvas, top, left, count, size=14, gap=4):
    """Draw a row of solid glyph blocks; returns the row's right edge."""
    x = left
    for index in range(count):
        width = size if index % 3 else size // 2
        cv2.rectangle(canvas, (x, top), (x + width, top + size), (25, 25, 25), -1)
        x += width + gap
    return x


def two_line_plate(height=90, width=220):
    """A header row above a number row on a light plate."""
    canvas = np.full((height, width, 3), 235, dtype=np.uint8)
    glyph_row(canvas, 18, 24, 7)
    glyph_row(canvas, 56, 28, 8)
    return canvas


def ink_angle(image):
    """Tilt of the ink, in degrees (0 when the rows are horizontal)."""
    mask = ink_mask(image)
    rows, columns = np.nonzero(mask)
    points = np.column_stack((columns, rows)).astype(np.float32)
    angle = float(cv2.minAreaRect(points)[-1])
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0
    return angle


def ink_height(image):
    rows, _ = np.nonzero(ink_mask(image))
    return int(rows.max() - rows.min())


def rotate_in_canvas(image, degrees):
    """Rotate without clipping, so the ink keeps its shape."""
    height, width = image.shape[:2]
    pad_y, pad_x = int(height * 0.7), int(width * 0.2)
    canvas = np.full((height + 2 * pad_y, width + 2 * pad_x, 3), 235, np.uint8)
    canvas[pad_y : pad_y + height, pad_x : pad_x + width] = image
    whole_h, whole_w = canvas.shape[:2]
    matrix = cv2.getRotationMatrix2D(
        (whole_w / 2.0, whole_h / 2.0), degrees, 1.0
    )
    return cv2.warpAffine(
        canvas,
        matrix,
        (whole_w, whole_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def trapezoid_scene():
    """A two-line plate seen at an angle, on a grey background."""
    plate = two_line_plate(height=120, width=320)
    scene = np.full((300, 420, 3), 90, dtype=np.uint8)
    source = np.array(
        [[0, 0], [319, 0], [319, 119], [0, 119]], dtype=np.float32
    )
    destination = np.array(
        [[70, 90], [350, 68], [330, 235], [78, 228]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    warped = cv2.warpPerspective(
        plate,
        matrix,
        (scene.shape[1], scene.shape[0]),
        flags=cv2.INTER_CUBIC,
    )
    mask = cv2.warpPerspective(
        np.full(plate.shape[:2], 255, np.uint8),
        matrix,
        (scene.shape[1], scene.shape[0]),
        flags=cv2.INTER_NEAREST,
    )
    scene[mask > 0] = warped[mask > 0]
    return scene


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------
def test_expand_box_pads_and_stays_inside_the_image():
    # (x1, y1, x2, y2) on a 50 x 64 (h x w) image, near the top-left corner.
    box = expand_box((2, 1, 60, 40), (50, 64, 3), pad_x=0.1, pad_y=0.1)
    assert box == (0, 0, 64, 44)


def test_order_quad_returns_corners_in_reading_order():
    points = np.array([[10, 40], [2, 3], [60, 8], [58, 44]], np.float32)
    top_left, top_right, bottom_right, bottom_left = order_quad(points)
    assert tuple(top_left) == (2, 3)
    assert tuple(top_right) == (60, 8)
    assert tuple(bottom_right) == (58, 44)
    assert tuple(bottom_left) == (10, 40)


def test_a_tilted_plate_is_deskewed_until_its_rows_are_horizontal():
    tilted = rotate_in_canvas(two_line_plate(), 7.0)
    assert abs(ink_angle(tilted)) > 3.0

    rectified, method = rectify_plate(tilted)
    assert method in {"quad", "deskew"}
    assert abs(ink_angle(rectified)) < 1.5
    # Straightening a tilted plate shrinks the ink's bounding box: its rows
    # are horizontal again instead of running corner to corner.
    assert ink_height(rectified) < ink_height(tilted)


def test_a_trapezoid_plate_is_warped_to_a_rectangle_with_both_rows():
    scene = trapezoid_scene()
    crop = whole_plate_crop(scene, (55, 50, 365, 250), target_height=96)
    assert crop.method in {"quad", "deskew"}
    assert len(crop.bands) == 2
    assert crop.bands[0][0] < crop.bands[1][0]
    assert abs(ink_angle(crop.image)) < 3.0


def test_a_plain_region_has_no_quad_and_is_returned_unchanged():
    blank = np.full((80, 200, 3), 200, dtype=np.uint8)
    rectified, method = rectify_plate(blank)
    assert method == "none"
    assert rectified.shape == blank.shape


# ----------------------------------------------------------------------
# enhancement and row split
# ----------------------------------------------------------------------
def test_enhance_upscales_to_the_target_height_without_squashing():
    small = cv2.resize(two_line_plate(), (110, 45))
    enhanced = enhance_plate(small, enhancer=None, target_height=96)
    assert enhanced.shape[0] == 96
    before = small.shape[1] / float(small.shape[0])
    after = enhanced.shape[1] / float(enhanced.shape[0])
    assert abs(after - before) < 0.05


def test_split_lines_finds_both_rows_top_first():
    bands = split_lines(two_line_plate())
    assert len(bands) == 2
    assert bands[0][1] <= bands[1][0]


def test_split_lines_finds_one_row_on_a_single_line_plate():
    canvas = np.full((60, 220, 3), 235, dtype=np.uint8)
    glyph_row(canvas, 22, 20, 9)
    assert len(split_lines(canvas)) == 1


def test_whole_plate_crop_keeps_both_printed_lines():
    crop = whole_plate_crop(two_line_plate(), (8, 8, 212, 82))
    assert crop.image.shape[0] == 96
    assert len(crop.bands) == 2
    assert crop.box == (0, 2, 220, 88)  # padded to the plate, clamped


# ----------------------------------------------------------------------
# reading a whole plate
# ----------------------------------------------------------------------
class FakeEnhancer:
    def variants(self, crop):
        return [crop]

    def enhance(self, crop):
        return crop


class FakeLatin:
    def __init__(self, text="12-3576", confidence=0.99):
        self.reading = (text, confidence)

    def recognize_best(self, variants):
        return self.reading

    def recognize(self, image):
        return self.reading


class FakeRecModel:
    available = True

    def __init__(self, text="১২-৩৫৭৬", confidence=0.9):
        self.reading = (text, confidence)

    def recognize(self, crop):
        return self.reading

    def log_probs(self, crop):
        return None


class FakeBangla:
    available = False
    min_confidence = 0.0
    psm = 7

    def recognize(self, image, psm=None):
        return None


def make_reader(**kwargs):
    return PlateReader(
        enhancer=FakeEnhancer(),
        recognizer=FakeLatin(),
        bangla=FakeBangla(),
        try_variants=False,
        rec_model=FakeRecModel(),
        header_lexicon=False,
        **kwargs,
    )


def test_read_whole_assembles_the_header_and_the_number(monkeypatch):
    reader = make_reader()
    monkeypatch.setattr(
        reader,
        "_read_header",
        lambda strip: HeaderRead("ঢাকা মেট্রো-ঘ", 0.9, "ctc+lexicon"),
    )
    reading = reader.read_whole(two_line_plate(), (8, 8, 212, 82))
    assert reading is not None
    assert reading.text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert reading.top_text == "ঢাকা মেট্রো-ঘ"
    assert reading.bottom_text == "১২-৩৫৭৬"
    assert reading.has_top_line
    assert reading.low_confidence_lines == ()
    assert reading.script == "bangla"


def test_read_whole_flags_a_header_it_could_not_read(monkeypatch):
    reader = make_reader()
    monkeypatch.setattr(reader, "_read_header", lambda strip: None)
    reading = reader.read_whole(two_line_plate(), (8, 8, 212, 82))
    assert reading is not None
    assert reading.text == "১২-৩৫৭৬"
    assert reading.top_text == ""
    assert not reading.has_top_line
    assert reading.low_confidence_lines == ("top",)


def test_read_whole_returns_none_for_an_empty_region():
    reader = make_reader()
    assert reader.read_whole(np.zeros((0, 0, 3), np.uint8), (0, 0, 1, 1)) is None


def test_whole_crop_can_be_switched_off():
    reader = make_reader(whole_crop=False)
    assert reader.read_whole(two_line_plate(), (8, 8, 212, 82)) is None


# ----------------------------------------------------------------------
# the locator path
# ----------------------------------------------------------------------
class FakeCarDetector:
    def detect(self, frame):
        return []


class FakeLocator:
    second_look_below = 0.6

    def __init__(self, candidates):
        self._candidates = candidates

    def candidates(self, crop):
        return list(self._candidates)


def test_find_plates_prefers_a_trusted_header_over_a_fragment():
    # A whole-plate read with more digits but a flagged header loses to a
    # text-line read that kept a header the reader trusts (b.jpg's case).
    frame = np.full((120, 260, 3), 200, dtype=np.uint8)
    readings, _ = find_plates(
        frame,
        FakeCarDetector(),
        FakeLocator([
            PlateCandidate((5, 5, 210, 80), 0.9, whole=True),
            PlateCandidate((60, 40, 200, 70), 0.4),
        ]),
        read=lambda crop, box: PlateText(
            text="ঢাকা মেট্রো-ল ১১-১২৬",
            confidence=0.817,
            script="bangla",
            top_text="ঢাকা মেট্রো-ল",
            bottom_text="১১-১২৬",
        ),
        read_region=None,
        read_whole=lambda crop, box: PlateText(
            text="১১-১২৬৫",
            confidence=0.90,
            script="bangla",
            bottom_text="১১-১২৬৫",
            low_confidence_lines=("top",),
        ),
    )
    assert len(readings) == 1
    assert readings[0].text == "ঢাকা মেট্রো-ল ১১-১২৬"
    assert readings[0].top_text == "ঢাকা মেট্রো-ল"
    frame = np.full((120, 260, 3), 200, dtype=np.uint8)
    calls = {}

    def read(crop, box):
        calls["read"] = True
        return None

    def read_whole(crop, box):
        calls["whole"] = box
        return PlateText(
            text="ঢাকা মেট্রো-ঘ ১২-৩৫৭৬",
            confidence=0.9,
            script="bangla",
            top_text="ঢাকা মেট্রো-ঘ",
            bottom_text="১২-৩৫৭৬",
        )

    readings, _ = find_plates(
        frame,
        FakeCarDetector(),
        FakeLocator([PlateCandidate((5, 5, 210, 80), 0.9, whole=True)]),
        read=read,
        read_region=None,
        read_whole=read_whole,
    )
    assert len(readings) == 1
    assert readings[0].text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert calls.get("whole") == (5, 5, 210, 80)
    assert "read" not in calls


def test_find_plates_still_uses_the_line_reader_for_a_text_box():
    frame = np.full((120, 260, 3), 200, dtype=np.uint8)
    calls = {}

    def read(crop, box):
        calls["read"] = box
        return PlateText(text="MH13BN8454", confidence=0.95, script="latin")

    readings, _ = find_plates(
        frame,
        FakeCarDetector(),
        FakeLocator([PlateCandidate((5, 5, 210, 80), 0.9)]),
        read=read,
        read_region=None,
        read_whole=lambda crop, box: None,
    )
    assert len(readings) == 1
    assert readings[0].text == "MH13BN8454"
    assert calls["read"] == (5, 5, 210, 80)
