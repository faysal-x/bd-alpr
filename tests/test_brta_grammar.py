"""Tests for the closed-vocabulary header decode and the number-line shape.

The grammar is knowledge about plates, not about the model: these tests check
that the vocabulary covers what BRTA prints, that the CTC scorer prefers the
spelling the frames actually spell, and that the number formatter never invents
or deletes digits.
"""

from pathlib import Path

import numpy as np
import pytest

from src.processing.brta_grammar import (
    HeaderLexicon,
    canonical_number,
    compact,
    header_forms,
    with_number_form,
)
from src.utils.plate_fields import describe

ROOT = Path(__file__).resolve().parents[1]
CHARSET = ROOT / "models/plate_rec/charset.txt"


def frames(text: str, charset, peak: float = 0.97) -> np.ndarray:
    """``[T, C]`` log-probabilities spelling ``text`` one frame per glyph."""
    probs = np.full((len(text), len(charset)), 0.01, dtype=np.float32)
    for timestep, char in enumerate(text):
        probs[timestep, charset.index(char)] = peak
    return np.log(probs / probs.sum(axis=1, keepdims=True))


def charset_for(*forms: str):
    return ["<blank>"] + list(dict.fromkeys("".join(forms)))


# ----------------------------------------------------------------------
# vocabulary
# ----------------------------------------------------------------------
def test_vocabulary_holds_official_and_printed_district_spellings():
    forms = header_forms()
    assert "ঢাকা মেট্রো-এ" in forms
    assert "ঢাকা-এ" in forms
    assert "টাঙ্গাইল-হ" in forms
    # The short spellings BRTA prints, not just the official district names.
    assert "চট্ট মেট্রো-এ" in forms
    assert "রাজ মেট্রো-ল" in forms
    assert "চট্টগ্রাম মেট্রো-এ" in forms


def test_vocabulary_is_deduplicated_and_wide_enough_to_cover_brta():
    forms = header_forms()
    assert len(forms) == len(set(forms))
    assert len(forms) > 5000


def test_vocabulary_carries_every_series_letter_including_vowels():
    forms = header_forms()
    for letter in "অআইঈউঋএঐওকখগঘটঠহ":
        assert f"ঢাকা মেট্রো-{letter}" in forms


# ----------------------------------------------------------------------
# CTC scoring against the vocabulary
# ----------------------------------------------------------------------
def test_decode_returns_the_spelling_the_frames_spell():
    exact = "ঢাকা মেট্রো-এ"
    other = "ঢাকা মেট্রো-হ"
    charset = charset_for(exact, other)
    lexicon = HeaderLexicon(charset, forms=[exact, other])
    reading = lexicon.decode(frames(exact.replace(" ", ""), charset))
    assert reading is not None
    text, confidence = reading
    assert text == exact
    assert confidence > 0.9


def test_decode_prefers_the_other_form_when_the_series_letter_differs():
    first = "ঢাকা মেট্রো-এ"
    second = "ঢাকা মেট্রো-হ"
    charset = charset_for(first, second)
    lexicon = HeaderLexicon(charset, forms=[first, second])
    reading = lexicon.decode(frames("ঢাকামেট্রোহ", charset))
    assert reading[0] == second


def test_decode_confidence_drops_when_two_forms_fit_the_same_frames():
    first, second = "টাঙ্গাইল-হ", "টাঙ্গাইল-ল"
    charset = charset_for(first, second)
    lexicon = HeaderLexicon(charset, forms=[first, second])
    clean = lexicon.decode(frames("টাঙ্গাইলহ", charset))

    # The series-letter frame peaks at both classes equally: the frames no
    # longer choose between the two spellings, whatever each glyph costs.
    ambiguous = frames("টাঙ্গাইলহ", charset)
    last = ambiguous[-1]
    last[charset.index("হ")] = last[charset.index("ল")] = np.log(0.5)
    last[charset.index("<blank>")] = np.log(0.01)
    muddy = lexicon.decode(ambiguous)
    assert clean[1] > 0.9
    # Half the mass on each letter, so neither spelling may look settled.
    assert 0.4 < muddy[1] < 0.6


def test_decode_rejects_a_strip_no_header_explains():
    forms = ["টাঙ্গাইল-হ", "টাঙ্গাইল-ল", "সিলেট-ম"]
    charset = charset_for(*forms, "জলখাবার")
    lexicon = HeaderLexicon(charset, forms=forms, shortlist=2)
    assert lexicon.decode(frames("জলখাবার", charset)) is None


def test_decode_drops_forms_the_charset_cannot_print():
    charset = ["<blank>"] + list("ঢাকামেট্রো-এ")
    lexicon = HeaderLexicon(charset)
    assert len(lexicon) > 0
    assert all(set(compact(text)) <= set("ঢাকামেট্রো-এ") for text in lexicon.forms)


def test_decode_returns_none_without_a_usable_input():
    lexicon = HeaderLexicon(["<blank>", "ঢ", "ক"])
    assert lexicon.decode(None) is None
    assert lexicon.decode(np.zeros((3, 7), dtype=np.float32)) is None
    empty = HeaderLexicon(["<blank>"], forms=["ঢাকা"])
    assert empty.decode(np.zeros((3, 1), dtype=np.float32)) is None


@pytest.mark.skipif(not CHARSET.is_file(), reason="trained charset not installed")
def test_lexicon_builds_from_the_trained_charset():
    charset = ["<blank>"] + CHARSET.read_text(encoding="utf-8").splitlines()
    lexicon = HeaderLexicon(charset)
    # ``ঔ`` is missing from the trained charset, so those forms are unreachable.
    assert len(lexicon) > 1000
    assert not any("ঔ" in form for form in lexicon.forms)


# ----------------------------------------------------------------------
# number line shape
# ----------------------------------------------------------------------
def test_canonical_number_prints_six_digits_as_dd_dddd():
    assert canonical_number("১৪-৫১৭৪") == "১৪-৫১৭৪"
    assert canonical_number("১৪ ৫১৭৪") == "১৪-৫১৭৪"
    assert canonical_number("১৪৫১৭৪") == "১৪-৫১৭৪"


def test_canonical_number_leaves_other_readings_to_the_recogniser():
    assert canonical_number("হ-০১৮৯") is None  # four digits + a stray letter
    assert canonical_number("২৬-৮১") is None
    assert canonical_number("") is None


def test_with_number_form_rewrites_only_the_number_line():
    assert with_number_form("ঢাকা মেট্রো-এ ১৪ ৫১৭৪") == "ঢাকা মেট্রো-এ ১৪-৫১৭৪"
    assert with_number_form("ঢাকা মেট্রো-এ ১৪-৫১৭৪") == "ঢাকা মেট্রো-এ ১৪-৫১৭৪"
    # A short read is kept as read: no digits are dropped to make it fit.
    assert with_number_form("হ-০১৮৯") == "হ-০১৮৯"
    assert with_number_form("ঢাকা মেট্রো-এ") == "ঢাকা মেট্রো-এ"


# ----------------------------------------------------------------------
# the split used by the page and the debug sheet
# ----------------------------------------------------------------------
def test_describe_reads_the_series_from_a_vowel_plate():
    fields = describe("ঢাকা মেট্রো-এ ১৪ ৫১৭৪")
    assert fields["district"] == "ঢাকা"
    assert fields["metro"] == "মেট্রো"
    assert fields["series"] == "এ"
    assert fields["number"] == "১৪-৫১৭৪"


def test_describe_names_the_printed_short_district():
    fields = describe("চট্ট মেট্রো-এ ৩১-৯৯৫৮")
    assert fields["district"] == "চট্ট"
    assert fields["district_en"] == "Chattogram"
    assert fields["series"] == "এ"
