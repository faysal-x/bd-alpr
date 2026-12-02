"""Tests for the experimental Bangla -> English plate translator.

The translator is deliberately outside the pipeline; these tests pin its
mapping rules so the experiment can be evaluated (and later integrated or
deleted) without touching production behaviour.
"""

from src.processing.brta_regions import REGIONS, SERIES_LETTERS
from src.processing.plate_en_translator import (
    CLASS_LETTER_EN,
    DISTRICT_EN,
    english_class_letter,
    english_district,
    to_ascii_digits,
    translate_plate,
)


# ----------------------------------------------------------------------
# full and partial plates
# ----------------------------------------------------------------------
def test_full_metro_plate_translates_both_lines():
    result = translate_plate("ঢাকা মেট্রো-ঘ ১২-৩৫৭৬")
    assert result.bangla_raw == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert result.bangla_clean == "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    assert result.english_text == "DHAKA METRO-GHA 12-3576"
    assert result.unmapped_tokens == ()


def test_district_plate_without_metro():
    result = translate_plate("চট্টগ্রাম-গ ১১-০০৪২")
    assert result.english_text == "CHATTOGRAM-GA 11-0042"


def test_number_only_plate_does_not_crash():
    result = translate_plate("১২-৩৫৭৬")
    assert result.english_text == "12-3576"
    assert result.unmapped_tokens == ()


def test_header_only_plate_does_not_crash():
    result = translate_plate("ঢাকা মেট্রো-ঘ")
    assert result.english_text == "DHAKA METRO-GHA"
    assert result.unmapped_tokens == ()


def test_number_first_reading_is_still_split():
    result = translate_plate("১২-৩৫৭৬ ঢাকা মেট্রো-ঘ")
    assert result.english_text == "DHAKA METRO-GHA 12-3576"


def test_fused_read_without_space_is_split_at_the_digits():
    result = translate_plate("ঢাকা মেট্রো-ঘ১২-৩৫৭৬")
    assert result.english_text == "DHAKA METRO-GHA 12-3576"


def test_short_printed_district_form_maps_to_its_district():
    result = translate_plate("চট্ট মেট্রো-এ ১৮-১১৪৫")
    assert result.english_text == "CHATTOGRAM METRO-E 18-1145"


# ----------------------------------------------------------------------
# mapping rules
# ----------------------------------------------------------------------
def test_all_bengali_digits_map_to_ascii():
    assert to_ascii_digits("০১২৩৪৫৬৭৮৯") == "0123456789"
    assert to_ascii_digits("১২-৩৫৭৬") == "12-3576"


def test_spaces_around_the_number_dash_are_trimmed_not_the_dash():
    result = translate_plate("খুলনা-ক ১২ - ৩৫৭৬")
    assert result.english_text == "KHULNA-KA 12-3576"


def test_every_brta_region_has_an_english_spelling():
    for region in REGIONS:
        assert english_district(region), region


def test_every_series_letter_has_an_english_name():
    for letter in SERIES_LETTERS:
        assert english_class_letter(letter), letter
    assert english_class_letter("ঘ") == "GHA"
    assert CLASS_LETTER_EN["ক"] == "KA"
    # Retroflex and dental series must not collide.
    assert CLASS_LETTER_EN["ট"] != CLASS_LETTER_EN["ত"]
    assert CLASS_LETTER_EN["ড"] != CLASS_LETTER_EN["দ"]


def test_romanisation_table_spellings_are_uppercase():
    assert all(value == value.upper() for value in DISTRICT_EN.values())
    assert all(value == value.upper() for value in CLASS_LETTER_EN.values())


# ----------------------------------------------------------------------
# unknown input stays visible, never guessed
# ----------------------------------------------------------------------
def test_unknown_district_is_kept_and_flagged():
    result = translate_plate("অজানা-ঘ ১২-৩৫৭৬")
    assert result.unmapped_tokens == ("অজানা",)
    assert "অজানা" in result.english_text
    assert "DHAKA" not in result.english_text
    assert result.english_text.endswith("12-3576")


def test_latin_plate_is_passed_through_unchanged():
    result = translate_plate("TN13U4800")
    assert result.english_text == "TN13U4800"
    assert result.unmapped_tokens == ()


def test_empty_and_whitespace_readings_return_empty_fields():
    for text in ("", "   ", None):
        result = translate_plate(text)
        assert result.english_text == ""
        assert result.unmapped_tokens == ()
