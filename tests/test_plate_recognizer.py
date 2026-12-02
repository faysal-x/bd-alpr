"""Tests for the trained Bangla plate-line recognizer and its reader wiring.

Two layers:

* unit  - decoding and preprocessing, on a recognizer with no ONNX session
* model - the real ``models/plate_rec/plate_rec.onnx`` on held-out strips, and
          how ``PlateReader`` chooses between it, Tesseract and PP-OCR

The model tests skip themselves when the artifact is missing, so the suite
still runs on a machine without the trained bundle.
"""

import csv
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.processing.plate_recognizer import PlateRecognizerONNX

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/plate_rec/plate_rec.onnx"
CHARSET = ROOT / "models/plate_rec/charset.txt"
STRIPS = ROOT / "Datasets/text_rec"
LABELS = STRIPS / "labels.csv"

needs_model = pytest.mark.skipif(
    not (MODEL.is_file() and CHARSET.is_file()),
    reason="trained plate recognizer not installed in models/plate_rec",
)
needs_strips = pytest.mark.skipif(
    not LABELS.is_file(), reason="Datasets/text_rec has not been exported"
)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def bare_recognizer(charset: str = "অআই") -> PlateRecognizerONNX:
    """A recognizer with a charset but no session, for unit tests."""
    recognizer = PlateRecognizerONNX(
        model_path=str(ROOT / "does/not/exist.onnx"),
        charset_path=str(ROOT / "does/not/exist.txt"),
    )
    recognizer.charset = ["<blank>"] + list(charset)
    return recognizer


def log_probs(indices, classes: int) -> np.ndarray:
    """``[1, T, C]`` log-probabilities that peak at ``indices`` per timestep."""
    probs = np.full((1, len(indices), classes), 0.01, dtype=np.float32)
    for timestep, index in enumerate(indices):
        probs[0, timestep, index] = 0.97
    return np.log(probs / probs.sum(axis=2, keepdims=True))


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


def held_out_rows(limit: int):
    with open(LABELS, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "val"]
    return rows[:limit]


@pytest.fixture(scope="session")
def recognizer() -> PlateRecognizerONNX:
    return PlateRecognizerONNX(
        model_path=str(MODEL), charset_path=str(CHARSET), min_confidence=0.0
    )


# ----------------------------------------------------------------------
# greedy CTC decoding
# ----------------------------------------------------------------------
def test_decode_collapses_blanks_and_repeated_frames():
    rec = bare_recognizer("অআই")
    # অ, অ (same frame repeated), blank, আ, blank -> "অআ"
    text, _ = rec._decode(log_probs([1, 1, 0, 2, 0], classes=4))
    assert text == "অআ"


def test_decode_keeps_a_repeated_character_split_by_a_blank():
    rec = bare_recognizer("অআই")
    text, _ = rec._decode(log_probs([1, 0, 1], classes=4))
    assert text == "অঅ"


def test_decode_accepts_time_first_layout():
    rec = bare_recognizer("অআই")
    scores = log_probs([1, 0, 2], classes=4)
    time_first = np.transpose(scores, (1, 0, 2))  # [T, 1, C]
    text, confidence = rec._decode(time_first)
    assert text == rec._decode(scores)[0] == "অআ"
    assert confidence == pytest.approx(rec._decode(scores)[1])


def test_decode_returns_empty_for_a_blank_sequence():
    rec = bare_recognizer("অআই")
    assert rec._decode(log_probs([0, 0, 0], classes=4)) == ("", 0.0)


def test_decode_rejects_wrong_rank():
    rec = bare_recognizer("অআই")
    assert rec._decode(np.zeros((5, 4), dtype=np.float32)) == ("", 0.0)


def test_decode_confidence_is_a_probability():
    rec = bare_recognizer("অআই")
    _, confidence = rec._decode(log_probs([1, 2], classes=4))
    assert 0.0 < confidence <= 1.0


def test_decode_ignores_index_past_the_charset():
    rec = bare_recognizer("অ")  # blank + one char = 2 classes
    text, _ = rec._decode(log_probs([1, 3, 1], classes=4))
    assert text == "অঅ"


# ----------------------------------------------------------------------
# preprocessing (must match the geometry the notebook trained with)
# ----------------------------------------------------------------------
def test_prepare_pads_a_short_line_with_white_to_the_trained_width():
    rec = bare_recognizer()
    rec.input_height, rec.max_width = 32, 64
    prepared = rec._prepare(np.zeros((32, 40), dtype=np.uint8))
    assert prepared.shape == (1, 1, 32, 64)
    assert prepared.dtype == np.float32
    # The glyph area is black (-1) and the padding is white (+1).
    assert np.allclose(prepared[0, 0, :, :40], -1.0)
    assert np.allclose(prepared[0, 0, :, 40:], 1.0)


def test_prepare_resizes_a_tall_line_to_the_input_height():
    rec = bare_recognizer()
    rec.input_height, rec.max_width = 32, 320
    prepared = rec._prepare(np.zeros((96, 48), dtype=np.uint8))
    assert prepared.shape == (1, 1, 32, 320)  # 48 / 3 = 16 px of glyphs, rest padded


def test_prepare_accepts_a_colour_crop():
    rec = bare_recognizer()
    rec.input_height, rec.max_width = 32, 64
    colour = np.full((40, 80, 3), 255, dtype=np.uint8)
    assert rec._prepare(colour).shape == (1, 1, 32, 64)


def test_prepare_caps_the_width():
    rec = bare_recognizer()
    rec.input_height, rec.max_width = 32, 64
    assert rec._prepare(np.zeros((20, 4000), dtype=np.uint8)).shape == (1, 1, 32, 64)


def test_prepare_rejects_a_degenerate_crop():
    rec = bare_recognizer()
    assert rec._prepare(np.zeros((2, 2), dtype=np.uint8)) is None


def test_prepare_normalises_into_minus_one_to_one():
    rec = bare_recognizer()
    rec.input_height, rec.max_width = 32, 64
    prepared = rec._prepare(np.full((32, 64), 128, dtype=np.uint8))
    assert prepared.min() >= -1.0 and prepared.max() <= 1.0


# ----------------------------------------------------------------------
# optional-artifact behaviour
# ----------------------------------------------------------------------
def test_missing_model_leaves_the_recognizer_unavailable():
    rec = PlateRecognizerONNX(
        model_path=str(ROOT / "nope.onnx"), charset_path=str(ROOT / "nope.txt")
    )
    assert not rec.available
    assert rec.recognize(np.zeros((32, 96, 3), dtype=np.uint8)) is None


def test_min_confidence_rejects_a_weak_reading(monkeypatch):
    rec = bare_recognizer()
    rec.available, rec.input_name, rec.min_confidence = True, "x", 0.6
    rec.session = types.SimpleNamespace(
        run=lambda *args, **kwargs: [np.zeros((1, 4, 4), dtype=np.float32)]
    )
    monkeypatch.setattr(rec, "_prepare", lambda crop: np.zeros((1, 1, 32, 64), np.float32))
    monkeypatch.setattr(rec, "_decode", lambda output: ("গ", 0.5))
    assert rec.recognize(np.zeros((32, 64, 3), dtype=np.uint8)) is None

    monkeypatch.setattr(rec, "_decode", lambda output: ("গ", 0.7))
    assert rec.recognize(np.zeros((32, 64, 3), dtype=np.uint8)) == ("গ", 0.7)


# ----------------------------------------------------------------------
# the real trained model
# ----------------------------------------------------------------------
@needs_model
def test_model_loads_with_the_trained_charset(recognizer):
    assert recognizer.available
    assert recognizer.charset[0] == "<blank>"
    assert len(recognizer.charset) == 64  # 63 symbols + blank


@needs_model
def test_model_feeds_the_session_the_trained_geometry(recognizer):
    prepared = recognizer._prepare(np.zeros((60, 200, 3), dtype=np.uint8))
    assert prepared.shape == (1, 1, 32, 320)


@needs_model
@needs_strips
def test_model_reads_held_out_strips_accurately(recognizer):
    """Guard rail on the installed artifact, not a training benchmark.

    Measured on the full 556-strip validation split: 14.3% CER, 59.9% exact.
    The limits leave room for CPU/ONNX numerical drift while still catching a
    broken export or a charset/model mismatch.
    """
    rows = held_out_rows(40)
    assert rows, "no validation strips to check"

    total_cer, exact = 0.0, 0
    for row in rows:
        image = cv2.imread(str(STRIPS / row["image_path"]))
        assert image is not None, row["image_path"]
        reading = recognizer.recognize(image)
        prediction = reading[0] if reading else ""
        total_cer += edit_distance(prediction, row["text"]) / max(1, len(row["text"]))
        exact += int(prediction == row["text"])

    cer = total_cer / len(rows)
    assert cer < 0.25, f"held-out CER {cer:.1%} - the installed model looks wrong"
    assert exact / len(rows) >= 0.35, f"only {exact}/{len(rows)} strips read exactly"


@needs_model
@needs_strips
def test_model_returns_bengali_text_for_a_number_line(recognizer):
    row = next(r for r in held_out_rows(60) if r["text"][0] in "০১২৩৪৫৬৭৮৯")
    image = cv2.imread(str(STRIPS / row["image_path"]))
    reading = recognizer.recognize(image)
    assert reading is not None
    text, confidence = reading
    assert any(char in "০১২৩৪৫৬৭৮৯" for char in text)
    assert 0.0 < confidence <= 1.0


# ----------------------------------------------------------------------
# PlateReader wiring
# ----------------------------------------------------------------------
class FakeEnhancer:
    def variants(self, crop):
        return [crop]

    def enhance(self, crop):
        return crop


class FakeLatin:
    """Stands in for PP-OCR; only the returned reading matters here."""

    def __init__(self, text: str, confidence: float):
        self.reading = (text, confidence)

    def recognize_best(self, variants):
        return self.reading

    def recognize(self, image):
        return self.reading


class FakeRecModel:
    available = True

    def __init__(self, text: str, confidence: float):
        self.reading = (text, confidence)
        self.calls = 0

    def recognize(self, crop):
        self.calls += 1
        return self.reading


class UnavailableRecModel:
    available = False

    def recognize(self, crop):  # pragma: no cover - must never be called
        raise AssertionError("unavailable recognizer must not be used")


@pytest.fixture
def crop_and_box():
    crop = np.full((90, 140, 3), 210, dtype=np.uint8)
    return crop, (12, 20, 128, 55)


def make_reader(rec_model, latin):
    from src.processing.plate_reader import PlateReader

    return PlateReader(
        enhancer=FakeEnhancer(),
        recognizer=FakeLatin(*latin),
        bangla=None,
        try_variants=False,
        top_line=False,
        rec_model=rec_model,
    )


def test_reader_prefers_the_bangla_model_reading(crop_and_box):
    reader = make_reader(FakeRecModel("ঢাকা মেট্রো-হ ১২-৩৪৫৬", 0.9), ("DHAKA METRO", 0.98))
    reading = reader.read(*crop_and_box)
    assert reading is not None
    assert reading.script == "bangla"
    assert "ঢাকা" in reading.text


def test_reader_discards_a_non_bengali_model_reading(crop_and_box):
    reader = make_reader(FakeRecModel("DHAKA 1234", 0.95), ("DHAKA 1234", 0.9))
    reading = reader.read(*crop_and_box)
    assert reading is not None
    assert reading.script == "latin"  # the Bangla model has no say on Latin plates


def test_reader_skips_an_unavailable_model(crop_and_box):
    reader = make_reader(UnavailableRecModel(), ("MH12AB1234", 0.88))
    reading = reader.read(*crop_and_box)
    assert reading is not None
    assert reading.text == "MH12AB1234"


def test_reader_skips_the_model_when_bangla_is_off(crop_and_box):
    model = FakeRecModel("ঢাকা মেট্রো-হ", 0.9)
    reader = make_reader(model, ("DHAKA", 0.9))
    reader.bangla_mode = "off"
    reading = reader.read(*crop_and_box)
    assert reading is not None and reading.script == "latin"
    assert model.calls == 0
