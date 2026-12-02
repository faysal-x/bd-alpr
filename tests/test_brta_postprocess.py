"""Tests for the deterministic BRTA post-processor.

The point of the module is that it corrects what a character model plausibly
mangles and refuses everything else, so every test here is either "this reading
means this plate" or "this reading means nothing and must stay raw".
"""
import time
from pathlib import Path

import pytest

from src.processing.brta_postprocess import (
    CLASS_LETTERS,
    METRO_REGIONS,
    edit_distance,
    postprocess_number,
    postprocess_plate,
    postprocess_top_line,
)

ROOT = Path(__file__).resolve().parents[1]
CHARSET = ROOT / "models/plate_rec/charset.txt"


# ----------------------------------------------------------------------
# vocabulary
# ----------------------------------------------------------------------
def test_class_letters_cover_every_letter_the_model_can_print():
    if not CHARSET.is_file():
        pytest.skip("trained charset not installed")
    charset = set(CHARSET.read_text(encoding="utf-8").splitlines())
    letters = {char for char in charset if char.isalpha() and ord(char) >= 0x0980}
    assert letters <= set(CLASS_LETTERS)


def test_requested_official_class_letters_are_all_supported():
    for letter in "অইউএকখগঘঙচছজঝটঠডঢতথদনপফবভমযরলশসহ":
        assert letter in CLASS_LETTERS


def test_requested_metro_regions_are_supported():
    for region in ("ঢাকা", "চট্টগ্রাম", "খুলনা", "রাজশাহী", "সিলেট", "বরিশাল", "রংপুর", "গাজীপুর"):
        assert region in METRO_REGIONS


# ----------------------------------------------------------------------
# clean readings
# ----------------------------------------------------------------------
def test_a_clean_header_passes_through_untouched():
    result = postprocess_top_line("ঢাকা মেট্রো-ঘ")
    assert result.is_valid_brta
    assert result.clean_text == "ঢাকা মেট্রো-ঘ"
    assert result.region == "ঢাকা" and result.metro and result.series == "ঘ"
    assert not result.corrected
    assert result.raw_text == "ঢাকা মেট্রো-ঘ"


def test_a_clean_non_metro_header_passes_through_untouched():
    result = postprocess_top_line("পাবনা-হ")
    assert result.is_valid_brta
    assert result.clean_text == "পাবনা-হ"
    assert result.region == "পাবনা" and not result.metro


# ----------------------------------------------------------------------
# typos a character model actually makes
# ----------------------------------------------------------------------
def test_dropped_glyph_in_the_district_and_the_metro_suffix():
    result = postprocess_top_line("ঢকা মেট্র-ঘ")
    assert result.is_valid_brta
    assert result.clean_text == "ঢাকা মেট্রো-ঘ"
    assert result.corrected


def test_dropped_cluster_and_a_space_instead_of_the_hyphen():
    result = postprocess_top_line("চটগ্রাম মেট্রো গ")
    assert result.is_valid_brta
    assert result.clean_text == "চট্টগ্রাম মেট্রো-গ"
    assert result.corrected


def test_missing_hyphen_is_restored():
    result = postprocess_top_line("খুলনা হ")
    assert result.is_valid_brta
    assert result.clean_text == "খুলনা-হ"


def test_doubled_hyphen_is_collapsed():
    result = postprocess_top_line("যশোর--গ")
    assert result.is_valid_brta
    assert result.clean_text == "যশোর-গ"


def test_hyphen_typed_as_an_en_dash_is_collapsed():
    result = postprocess_top_line("রাজশাহী মেট্রো–ল")
    assert result.is_valid_brta
    assert result.clean_text == "রাজশাহী মেট্রো-ল"


def test_a_noise_word_before_the_district_is_dropped():
    result = postprocess_top_line("আর খাগড়াছডি-ল")
    assert result.is_valid_brta
    assert result.clean_text == "খাগড়াছড়ি-ল"
    assert result.corrected


def test_a_stray_ascii_digit_is_noise_not_a_number_line():
    result = postprocess_top_line("7 আর ॥খাগড়াছডি-ল |")
    assert result.is_valid_brta
    assert result.clean_text == "খাগড়াছড়ি-ল"


def test_a_glued_metro_is_split_from_a_misread_district():
    result = postprocess_top_line("বুলনামেট্রো- হ")
    assert result.is_valid_brta
    assert result.clean_text == "খুলনা মেট্রো-হ"


def test_printed_short_district_is_kept_as_printed():
    result = postprocess_top_line("চট্ট মেট্রো-এ")
    assert result.is_valid_brta
    assert result.clean_text == "চট্ট মেট্রো-এ"
    assert result.region == "চট্ট"


def test_one_visual_confusion_in_the_class_letter_is_repaired():
    # য় is not a legal class letter; it is one glyph away from য.
    result = postprocess_top_line("সিলেট-য়")
    assert result.is_valid_brta
    assert result.clean_text == "সিলেট-য"
    assert result.corrected


def test_an_exact_class_letter_is_never_substituted():
    result = postprocess_top_line("ঢাকা-ড")
    assert result.is_valid_brta and result.series == "ড"


# ----------------------------------------------------------------------
# readings that must not be snapped
# ----------------------------------------------------------------------
def test_heavily_garbled_text_stays_raw_and_invalid():
    raw = "লমগঞ্জল"
    result = postprocess_top_line(raw)
    assert not result.is_valid_brta
    assert result.clean_text == raw
    assert not result.corrected


def test_a_number_line_is_not_mistaken_for_a_header():
    result = postprocess_top_line("১২-৩৫৭৬")
    assert not result.is_valid_brta


def test_metro_on_a_non_metro_region_is_refused():
    result = postprocess_top_line("পাবনা মেট্রো-হ")
    assert not result.is_valid_brta
    # Refused readings come back exactly as read, dashes included.
    assert result.clean_text == "পাবনা মেট্রো-হ"


def test_a_lone_letter_is_not_a_header():
    assert not postprocess_top_line("হ").is_valid_brta


def test_an_exact_district_wins_before_ambiguity_matters():
    result = postprocess_top_line("বগুড়া-হ")
    assert result.is_valid_brta and result.region == "বগুড়া"


def test_two_equally_close_districts_are_not_guessed(monkeypatch):
    import src.processing.brta_postprocess as postprocess

    # কখ and কক are both one edit from কগ: the module must refuse to pick.
    monkeypatch.setattr(postprocess, "_REGION_FORMS", {"কখ": "কখ", "কক": "কক"})
    monkeypatch.setattr(postprocess, "_REGION_KEYS", ("কখ", "কক"))
    assert not postprocess.postprocess_top_line("কগ-হ").is_valid_brta


# ----------------------------------------------------------------------
# bottom line
# ----------------------------------------------------------------------
def test_number_with_missing_hyphen_is_formatted():
    result = postprocess_number("১২৩৫৭৬")
    assert result.is_valid_brta and result.clean_text == "১২-৩৫৭৬"
    assert result.corrected


def test_number_with_doubled_hyphen_is_formatted():
    assert postprocess_number("১২--৩৫৭৬").clean_text == "১২-৩৫৭৬"


def test_number_with_extra_spaces_is_formatted():
    assert postprocess_number("১২ ৩৫৭৬").clean_text == "১২-৩৫৭৬"


def test_a_clean_number_is_unchanged():
    result = postprocess_number("১২-৩৫৭৬")
    assert result.clean_text == "১২-৩৫৭৬"
    assert not result.corrected


def test_a_five_digit_number_keeps_its_digits_and_is_not_valid():
    result = postprocess_number("১৪-০১০")
    assert result.clean_text == "১৪-০১০"
    assert not result.is_valid_brta


# ----------------------------------------------------------------------
# a whole reading
# ----------------------------------------------------------------------
def test_whole_plate_keeps_raw_text_and_reports_the_clean_one():
    raw = "ঢকা মেট্র-ঘ ১২৩৫৭৬"
    result = postprocess_plate(raw)
    assert result.raw_text == raw
    assert result.clean_text == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert result.is_valid_brta
    assert result.region == "ঢাকা" and result.series == "ঘ"
    assert result.number == "১২-৩৫৭৬"


def test_whole_plate_with_a_broken_header_is_not_valid():
    result = postprocess_plate("লমগঞ্জল ১২-৩৫৭৬")
    assert result.clean_text == "লমগঞ্জল ১২-৩৫৭৬"
    assert not result.is_valid_brta


# ----------------------------------------------------------------------
# cost and distance helper
# ----------------------------------------------------------------------
def test_banded_distance_agrees_with_a_plain_one():
    def plain(a, b):
        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            current = [i]
            for j, cb in enumerate(b, 1):
                current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
            previous = current
        return previous[-1]

    for a, b in (("ঢাকা", "ঢকা"), ("চট্টগ্রাম", "চটগ্রাম"), ("খুলনা", "খুলনা"), ("গাজীপুর", "গাযীপুর")):
        assert edit_distance(a, b, 2) == plain(a, b)


def test_postprocessing_stays_under_a_millisecond():
    samples = ["ঢাকা মেট্রো-ঘ ১২-৩৫৭৬", "ঢকা মেট্র-ঘ ১২৩৫৭৬", "লমগঞ্জল ১২-৩৫৭৬"]
    for sample in samples:
        postprocess_plate(sample)  # warm up
    started = time.perf_counter()
    runs = 2000
    for index in range(runs):
        postprocess_plate(samples[index % len(samples)])
    average_ms = (time.perf_counter() - started) * 1000.0 / runs
    assert average_ms < 1.0, f"{average_ms:.3f} ms per plate"
