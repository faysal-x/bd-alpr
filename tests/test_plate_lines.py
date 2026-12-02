"""Tests for two-line plate assembly.

A reading must never lose its header silently: a whole-plate read is split into
its lines, a number-only read has the strip above it read, and a header that
cannot be read is flagged instead of being quietly omitted.
"""

import types

import numpy as np

import src.processing.plate_reader as plate_reader
from src.processing.plate_crop import PlateCrop
from src.processing.plate_locator import PlateCandidate, find_plates
from src.processing.plate_reader import HeaderRead, PlateReader, PlateText

CROP = np.full((90, 220, 3), 200, dtype=np.uint8)
BOX = (12, 20, 208, 60)


class FakeEnhancer:
    def variants(self, crop):
        return [crop]

    def enhance(self, crop):
        return crop


class FakeLatin:
    """Stands in for PP-OCR; only the returned reading matters here."""

    def __init__(self, text, confidence=0.9):
        self.reading = (text, confidence)

    def recognize_best(self, variants):
        return self.reading

    def recognize(self, image):
        return self.reading


class FakeRecModel:
    available = True

    def __init__(self, text, confidence=0.9):
        self.reading = (text, confidence)

    def recognize(self, crop):
        return self.reading


class FakeBangla:
    """Sparse segmentation of a plate window plus header-strip reads."""

    available = True
    min_confidence = 0.0

    def __init__(self, lines=(), header=None):
        self._lines = list(lines)
        self._header = header
        self.strips = []

    def lines(self, image, psm=7):
        return list(self._lines)

    def recognize(self, image, psm=None):
        if psm is None:  # the whole-crop read
            return None
        self.strips.append((image.shape[:2], psm))
        return self._header


def seg(text, box, confidence=0.9):
    """One segmented text line, in window coordinates."""
    return types.SimpleNamespace(text=text, box=box, confidence=confidence)


def make_reader(rec_model=None, bangla=None, latin=("DHAKA 1234", 0.99), **kwargs):
    return PlateReader(
        enhancer=FakeEnhancer(),
        recognizer=FakeLatin(*latin),
        bangla=bangla,
        try_variants=False,
        top_line=True,
        rec_model=rec_model,
        header_lexicon=False,
        **kwargs,
    )


# ----------------------------------------------------------------------
# one reading, two lines
# ----------------------------------------------------------------------
def test_a_whole_plate_read_keeps_both_lines():
    reader = make_reader(FakeRecModel("ঢাকা মেট্রো-ঘ ১২-৩৫৭৬", 0.92))
    reading = reader.read(CROP, BOX)
    assert reading is not None
    assert reading.text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert reading.full_text == reading.text
    assert reading.top_text == "ঢাকা মেট্রো-ঘ"
    assert reading.bottom_text == "১২-৩৫৭৬"
    assert reading.has_top_line
    assert reading.low_confidence_lines == ()


def test_the_lines_are_split_even_when_the_number_is_read_first():
    reader = make_reader(FakeRecModel("১২-৩৫৭৬ ঢাকা মেট্রো-ঘ", 0.9))
    reading = reader.read(CROP, BOX)
    assert reading.top_text == "ঢাকা মেট্রো-ঘ"
    assert reading.bottom_text == "১২-৩৫৭৬"
    assert reading.text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"


def test_a_fused_read_keeps_the_bengali_part_on_the_header_line():
    reader = make_reader(FakeRecModel("ঢাকা মেট্রো-ঘ১২-৩৫৭৬", 0.9))
    reading = reader.read(CROP, BOX)
    assert reading.top_text == "ঢাকা মেট্রো-ঘ"
    assert reading.bottom_text == "১২-৩৫৭৬"



# ----------------------------------------------------------------------
# the header row is read from the plate box, not the number box
# ----------------------------------------------------------------------
def test_a_number_only_reading_is_completed_from_the_header_row():
    frame = np.full((120, 200, 3), 180, dtype=np.uint8)
    number = PlateText(
        text="২০-৬৮৯৫",
        confidence=0.86,
        script="bangla",
        bottom_text="২০-৬৮৯৫",
    )
    asked = []

    def read_header(region, box):
        asked.append(box)
        return HeaderRead("ঢাকা মেট্রো-গ", 0.54, "tesseract-psm11")

    readings, _ = find_plates(
        frame,
        FakeCarDetector(),
        FakeLocator(),
        read=lambda crop, box: number,
        read_region=None,
        read_header=read_header,
    )
    assert asked == [(10, 10, 100, 40)]
    assert len(readings) == 1
    assert readings[0].text == "ঢাকা মেট্রো-গ ২০-৬৮৯৫"
    assert readings[0].top_text == "ঢাকা মেট্রো-গ"
    assert readings[0].bottom_text == "২০-৬৮৯৫"
    # The number is still the number the reader was sure about.
    assert readings[0].confidence == 0.86


def test_a_reading_that_already_has_its_header_is_not_read_again():
    frame = np.full((120, 200, 3), 180, dtype=np.uint8)
    full = PlateText(
        text="ঢাকা মেট্রো-গ ২০-৬৮৯৫",
        confidence=0.86,
        script="bangla",
        top_text="ঢাকা মেট্রো-গ",
        bottom_text="২০-৬৮৯৫",
    )
    asked = []
    readings, _ = find_plates(
        frame,
        FakeCarDetector(),
        FakeLocator(),
        read=lambda crop, box: full,
        read_region=None,
        read_header=lambda region, box: asked.append(box),
    )
    assert asked == []
    assert readings[0].text == "ঢাকা মেট্রো-গ ২০-৬৮৯৫"


def test_a_latin_plate_gets_no_bangla_header():
    frame = np.full((120, 200, 3), 180, dtype=np.uint8)
    latin = PlateText(text="MH13BN8454", confidence=0.99, script="latin")
    asked = []
    readings, _ = find_plates(
        frame,
        FakeCarDetector(),
        FakeLocator(),
        read=lambda crop, box: latin,
        read_region=None,
        read_header=lambda region, box: asked.append(box),
    )
    assert asked == []
    assert readings[0].text == "MH13BN8454"

def test_a_number_only_read_gets_its_header_from_the_strip_above(monkeypatch):
    reader = make_reader(
        FakeRecModel("১২-৩৫৭৬", 0.9), bangla=FakeBangla()
    )
    monkeypatch.setattr(
        reader,
        "top_line",
        lambda region, box: HeaderRead("ঢাকা মেট্রো-ঘ", 0.88, "ctc+lexicon"),
    )
    reading = reader.read(CROP, BOX)
    assert reading.text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert reading.top_text == "ঢাকা মেট্রো-ঘ"
    assert reading.bottom_text == "১২-৩৫৭৬"
    assert reading.has_top_line
    assert reading.low_confidence_lines == ()


# ----------------------------------------------------------------------
# an unreadable header is reported, never hidden
# ----------------------------------------------------------------------
def test_an_unreadable_header_is_flagged_not_dropped():
    reader = make_reader(FakeRecModel("১২-৩৫৭৬", 0.9), bangla=FakeBangla())
    reading = reader.read(CROP, BOX)
    assert reading is not None
    assert reading.text == "১২-৩৫৭৬"
    assert reading.top_text == ""
    assert not reading.has_top_line
    assert reading.low_confidence_lines == ("top",)


def test_a_configured_placeholder_marks_the_missing_header():
    reader = make_reader(
        FakeRecModel("১২-৩৫৭৬", 0.9),
        bangla=FakeBangla(),
        missing_top_line="—",
    )
    reading = reader.read(CROP, BOX)
    assert reading.text == "— ১২-৩৫৭৬"
    assert reading.top_text == ""
    assert not reading.has_top_line
    assert reading.low_confidence_lines == ("top",)


def test_a_low_confidence_header_is_kept_and_flagged(monkeypatch):
    reader = make_reader(FakeRecModel("১২-৩৫৭৬", 0.9), bangla=FakeBangla())
    monkeypatch.setattr(
        reader,
        "top_line",
        lambda region, box: HeaderRead("ঢাকা মেট্রো-ঘ", 0.41, "tesseract-psm7"),
    )
    reading = reader.read(CROP, BOX)
    assert reading.text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert reading.low_confidence_lines == ("top",)


# ----------------------------------------------------------------------
# the header strip: ordering, cropping and padding
# ----------------------------------------------------------------------
REGION = np.full((300, 420, 3), 210, dtype=np.uint8)
PLATE_BOX = (100, 200, 300, 240)  # the number line
NUMBER_LINE = seg("১২-৩৫৭৬", (30, 47, 210, 77))
HEADER_LINE = seg("ঢাকা মেট্রো-ঘ", (25, 17, 205, 42))


def test_the_header_is_the_line_above_the_number_not_the_first_segment():
    # Segmented bottom line first: an index-based split would take the number
    # line for the header.
    bangla = FakeBangla(
        [NUMBER_LINE, HEADER_LINE], header=("ঢাকা মেট্রো-ঘ", 0.9)
    )
    reader = make_reader(FakeRecModel("১২-৩৫৭৬", 0.9), bangla=bangla)
    header = reader.top_line(REGION, PLATE_BOX)
    assert header is not None
    assert header.text == "ঢাকা মেট্রো-ঘ"
    assert header.source == "tesseract-psm6"
    assert header.confidence == 0.9


def test_the_header_strip_is_padded_above_the_glyph_box():
    bangla = FakeBangla([HEADER_LINE, NUMBER_LINE], header=("ঢাকা মেট্রো-ঘ", 0.9))
    reader = make_reader(FakeRecModel("১২-৩৫৭৬", 0.9), bangla=bangla)
    assert reader.top_line(REGION, PLATE_BOX) is not None
    (height, width), _ = bangla.strips[0]
    glyph_height = HEADER_LINE.box[3] - HEADER_LINE.box[1]
    assert height > glyph_height  # matras are not clipped
    assert width == 192  # inside the plate, inset by 2% of its width


def test_the_header_is_looked_for_even_without_segmented_bangla_digits():
    # Tesseract read the number line as Latin, so no Bangla digit exists to
    # anchor on; the plate box still marks where the number line is.
    bangla = FakeBangla([HEADER_LINE], header=("ঢাকা মেট্রো-ঘ", 0.9))
    reader = make_reader(
        FakeRecModel("12-3576", 0.9),
        bangla=bangla,
        latin=("12-3576", 0.99),
    )
    reading = reader.read(REGION, PLATE_BOX)
    assert reading is not None
    assert reading.top_text == "ঢাকা মেট্রো-ঘ"
    assert reading.bottom_text == "12-3576"
    assert reading.text == "ঢাকা মেট্রো-ঘ 12-3576"


def test_a_single_line_plate_is_left_alone():
    reader = make_reader(FakeRecModel("MH13BN8454", 0.9), latin=("MH13BN8454", 0.95))
    reading = reader.read(CROP, BOX)
    assert reading.text == "MH13BN8454"
    assert reading.top_text == ""
    assert reading.bottom_text == "MH13BN8454"
    assert reading.low_confidence_lines == ()


# ----------------------------------------------------------------------
# the fields survive the detector path
# ----------------------------------------------------------------------
class FakeCarDetector:
    def detect(self, frame):
        return []


class FakeLocator:
    second_look_below = 0.6

    def candidates(self, crop):
        return [PlateCandidate((10, 10, 100, 40), 0.9)]


def test_find_plates_carries_the_line_fields_into_the_reading():
    frame = np.full((120, 200, 3), 180, dtype=np.uint8)
    reading = PlateText(
        text="ঢাকা মেট্রো-ঘ ১২-৩৫৭৬",
        confidence=0.9,
        script="bangla",
        top_text="ঢাকা মেট্রো-ঘ",
        bottom_text="১২-৩৫৭৬",
    )
    readings, _ = find_plates(
        frame,
        FakeCarDetector(),
        FakeLocator(),
        read=lambda crop, box: reading,
        read_region=None,
    )
    assert len(readings) == 1
    assert readings[0].text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert readings[0].full_text == readings[0].text
    assert readings[0].top_text == "ঢাকা মেট্রো-ঘ"
    assert readings[0].bottom_text == "১২-৩৫৭৬"
    assert readings[0].has_top_line
    assert readings[0].low_confidence_lines == ()

def test_a_merged_row_band_is_searched_for_the_header_window(monkeypatch):
    """A plate whose two rows merged in the ink profile still gets its header.

    On a small plate the gap between the rows is thinner than the merge limit,
    so the profile reports one band over both rows and the strip above the
    plate holds nothing readable. The header is then only readable from a
    window that starts inside the plate; before the window search this
    returned None.
    """
    image = np.zeros((96, 180, 3), dtype=np.uint8)
    for y in range(image.shape[0]):
        image[y, :, :] = y
    prepared = PlateCrop(image, (0, 0, 180, 96), "none", ((6, 80), (84, 95)))
    monkeypatch.setattr(
        plate_reader,
        "whole_plate_crop",
        lambda region, box, enhancer=None, target_height=0: prepared,
    )
    reader = make_reader(FakeRecModel("১২-৩৫৭৬", 0.9), bangla=FakeBangla())
    tops = []

    def fake_read_header(strip):
        top = int(strip[0, 0, 0])
        tops.append(top)
        if top == 11:  # the 12% window of a 96-px crop
            return HeaderRead("ঢাকা মেট্রো-গ", 0.9, "ctc+lexicon")
        return None

    monkeypatch.setattr(reader, "_read_header", fake_read_header)
    reading = reader.read_header_row(
        np.zeros((120, 220, 3), dtype=np.uint8), (0, 0, 180, 96)
    )
    assert reading is not None
    assert reading.text == "ঢাকা মেট্রো-গ"
    assert 11 in tops
