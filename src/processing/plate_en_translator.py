"""Translate a recognised Bangla BRTA plate into English.

This module is deliberately isolated: nothing in ``main.py``, ``pipeline.py`` or
``plate_reader.py`` imports it, it loads no model and touches no image. It is a
pure text mapping, so it can be tested on any string and removed (or kept on an
experimental branch) without changing production output.

Usage::

    from src.processing.plate_en_translator import translate_plate

    translate_plate("ঢাকা মেট্রো-ঘ ১২-৩৫৭৬").english_text
    # 'DHAKA METRO-GHA 12-3576'

Mapping rules
-------------
1. Bengali digits ``০``-``৯`` become ASCII ``0``-``9``; the dash between the
   two digit groups is kept (``১২-৩৫৭৬`` -> ``12-3576``). No digit group is
   invented, re-shaped or padded.
2. District / metropolitan spellings are romanised as the names Bangladeshis
   use in English, upper-cased, in ``DISTRICT_EN`` below. ``মেট্রো`` is always
   ``METRO``. The two short forms BRTA actually prints on plates are mapped to
   the district they stand for: ``চট্ট`` -> ``CHATTOGRAM``, ``রাজ`` -> ``RAJSHAHI``.
3. The class letter is romanised as the letter's *name* (``ঘ`` -> ``GHA``,
   ``ক`` -> ``KA``), not as a phonetic transliteration. Consonant letters keep
   the inherent ``A``; the retroflex series is doubled (``ট`` -> ``TTA``,
   ``ড`` -> ``DDA``) so it never collides with the dental series (``TA``/``DA``).
   The independent vowels BRTA also uses as series codes are in the same table.
4. A token this module cannot map is *kept visible* in ``english_text`` and
   listed in ``unmapped_tokens``; no district is ever guessed.
5. A reading with no Bengali characters at all (a Latin plate such as
   ``TN13U4800``) is passed through unchanged.
"""
import re
import unicodedata
from typing import Dict, NamedTuple, Optional, Tuple

from src.processing.brta_regions import REGIONS, SERIES_LETTERS

__all__ = [
    "EnglishPlate",
    "DISTRICT_EN",
    "CLASS_LETTER_EN",
    "METRO_EN",
    "to_ascii_digits",
    "english_district",
    "english_class_letter",
    "translate_plate",
]


def _nfc(text: str) -> str:
    """Comparable form: the nukta letters (ড়, য়) are composition exclusions."""
    return unicodedata.normalize("NFC", text or "")


# ----------------------------------------------------------------------
# Lookup tables - the one place the romanisation is decided
# ----------------------------------------------------------------------
# District / metropolitan area -> English spelling printed for it.
DISTRICT_EN: Dict[str, str] = {
    "ঢাকা": "DHAKA",
    "চট্টগ্রাম": "CHATTOGRAM",
    "খুলনা": "KHULNA",
    "রাজশাহী": "RAJSHAHI",
    "সিলেট": "SYLHET",
    "বরিশাল": "BARISHAL",
    "রংপুর": "RANGPUR",
    "ময়মনসিংহ": "MYMENSINGH",
    "কুমিল্লা": "CUMILLA",
    "নারায়ণগঞ্জ": "NARAYANGANJ",
    "গাজীপুর": "GAZIPUR",
    "টাঙ্গাইল": "TANGAIL",
    "কিশোরগঞ্জ": "KISHOREGANJ",
    "নরসিংদী": "NARSINGDI",
    "মানিকগঞ্জ": "MANIKGANJ",
    "মুন্সিগঞ্জ": "MUNSHIGANJ",
    "ফরিদপুর": "FARIDPUR",
    "গোপালগঞ্জ": "GOPALGANJ",
    "মাদারীপুর": "MADARIPUR",
    "শরীয়তপুর": "SHARIATPUR",
    "রাজবাড়ী": "RAJBARI",
    "পাবনা": "PABNA",
    "সিরাজগঞ্জ": "SIRAJGANJ",
    "বগুড়া": "BOGURA",
    "জয়পুরহাট": "JOYPURHAT",
    "নওগাঁ": "NAOGAON",
    "নাটোর": "NATORE",
    "চাঁপাইনবাবগঞ্জ": "CHAPAINAWABGANJ",
    "দিনাজপুর": "DINAJPUR",
    "ঠাকুরগাঁও": "THAKURGAON",
    "পঞ্চগড়": "PANCHAGARH",
    "নীলফামারী": "NILPHAMARI",
    "লালমনিরহাট": "LALMONIRHAT",
    "কুড়িগ্রাম": "KURIGRAM",
    "গাইবান্ধা": "GAIBANDHA",
    "যশোর": "JASHORE",
    "ঝিনাইদহ": "JHENAIDAH",
    "মাগুরা": "MAGURA",
    "নড়াইল": "NARAIL",
    "কুষ্টিয়া": "KUSHTIA",
    "চুয়াডাঙ্গা": "CHUADANGA",
    "মেহেরপুর": "MEHERPUR",
    "বাগেরহাট": "BAGERHAT",
    "সাতক্ষীরা": "SATKHIRA",
    "বরগুনা": "BARGUNA",
    "ঝালকাঠি": "JHALOKATI",
    "পিরোজপুর": "PIROJPUR",
    "ভোলা": "BHOLA",
    "পটুয়াখালী": "PATUAKHALI",
    "ফেনী": "FENI",
    "নোয়াখালী": "NOAKHALI",
    "লক্ষ্মীপুর": "LAKSHMIPUR",
    "চাঁদপুর": "CHANDPUR",
    "ব্রাহ্মণবাড়িয়া": "BRAHMANBARIA",
    "হবিগঞ্জ": "HABIGANJ",
    "মৌলভীবাজার": "MOULVIBAZAR",
    "সুনামগঞ্জ": "SUNAMGANJ",
    "কক্সবাজার": "COX'S BAZAR",
    "বান্দরবান": "BANDARBAN",
    "রাঙ্গামাটি": "RANGAMATI",
    "খাগড়াছড়ি": "KHAGRACHHARI",
    "জামালপুর": "JAMALPUR",
    "শেরপুর": "SHERPUR",
    "নেত্রকোণা": "NETROKONA",
}

# Short forms BRTA prints on some plates, mapped to the district they mean.
PRINT_ALIAS_EN: Dict[str, str] = {
    "চট্ট": "CHATTOGRAM",
    "রাজ": "RAJSHAHI",
}

# Vehicle-class / series letters -> letter name.
CLASS_LETTER_EN: Dict[str, str] = {
    # independent vowels (series codes used on real plates)
    "অ": "A",
    "আ": "AA",
    "ই": "I",
    "ঈ": "II",
    "উ": "U",
    "ঊ": "UU",
    "ঋ": "RI",
    "এ": "E",
    "ঐ": "OI",
    "ও": "O",
    "ঔ": "OU",
    # consonants
    "ক": "KA",
    "খ": "KHA",
    "গ": "GA",
    "ঘ": "GHA",
    "ঙ": "NGA",
    "চ": "CHA",
    "ছ": "CHHA",
    "জ": "JA",
    "ঝ": "JHA",
    "ঞ": "NYA",
    "ট": "TTA",
    "ঠ": "TTHA",
    "ড": "DDA",
    "ঢ": "DDHA",
    "ণ": "NNA",
    "ত": "TA",
    "থ": "THA",
    "দ": "DA",
    "ধ": "DHA",
    "ন": "NA",
    "প": "PA",
    "ফ": "PHA",
    "ব": "BA",
    "ভ": "BHA",
    "ম": "MA",
    "য": "YA",
    "র": "RA",
    "ল": "LA",
    "শ": "SHA",
    "ষ": "SSA",
    "স": "SA",
    "হ": "HA",
    # nukta forms a reader can emit
    "ড়": "RRA",
    "ঢ়": "DDHA",
    "য়": "YA",
    "ৎ": "TA",
}

METRO_EN = "METRO"
METRO_BN = "মেট্রো"

_DISTRICTS = {_nfc(key): value for key, value in DISTRICT_EN.items()}
_ALIASES = {_nfc(key): value for key, value in PRINT_ALIAS_EN.items()}
_LETTERS = {_nfc(key): value for key, value in CLASS_LETTER_EN.items()}
_METRO = _nfc(METRO_BN)

_DIGITS = {chr(0x09E6 + i): str(i) for i in range(10)}
_DASHES = "-\u2013\u2014\u2015\u2212\u2010\u2043_"
_DASH_TABLE = str.maketrans({char: "-" for char in _DASHES})

# A digit run plus the dash-separated groups that belong to it: "১২-৩৫৭৬".
_NUMBER_RE = re.compile(r"[০-৯0-9]+(?:\s*[-–—―−‐_]\s*[০-৯0-9]+)*")


class EnglishPlate(NamedTuple):
    """One plate text before and after translation.

    ``bangla_raw`` is exactly what the recogniser produced, ``bangla_clean``
    is the normalised form the translator actually consumed, ``english_text``
    is the mapped output (unknown tokens kept verbatim), and
    ``unmapped_tokens`` lists every token no lookup table covers, so a partial
    translation is never mistaken for a complete one.
    """

    bangla_raw: str
    bangla_clean: str
    english_text: str
    unmapped_tokens: Tuple[str, ...] = ()


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def to_ascii_digits(text: str) -> str:
    """Map Bengali digits to ASCII, leaving every other character alone."""
    return "".join(_DIGITS.get(char, char) for char in text or "")


def english_district(token: str) -> Optional[str]:
    """English spelling for a Bangla district token, or None if unknown."""
    key = _nfc((token or "").strip())
    return _DISTRICTS.get(key) or _ALIASES.get(key)


def english_class_letter(token: str) -> Optional[str]:
    """English letter name for a Bangla class letter, or None if unknown."""
    key = _nfc((token or "").strip())
    return _LETTERS.get(key)


def _normalize(text: str) -> str:
    """NFC, every dash as ``-``, single spaces, no surrounding whitespace."""
    text = unicodedata.normalize("NFC", text or "").translate(_DASH_TABLE)
    return " ".join(text.split())


def _has_bengali(text: str) -> bool:
    return any(0x0980 <= ord(char) <= 0x09FF for char in text)


def _split_number(text: str) -> Tuple[str, str]:
    """Return ``(header, number)`` from a whole-plate or partial reading.

    The number is the digit run at the end of the reading. If the reading has
    the number first (the CTC decoder sometimes emits it that way) the single
    digit run is still found; anything else stays with the header.
    """
    matches = list(_NUMBER_RE.finditer(text))
    if not matches:
        return text, ""
    chosen = matches[-1]
    for match in matches:
        if match.end() == len(text):
            chosen = match
            break
    header = (text[: chosen.start()] + " " + text[chosen.end() :]).strip()
    return " ".join(header.split()), chosen.group()


def _header_parts(header: str) -> list:
    """Header split on spaces and dashes, empty pieces dropped."""
    parts = []
    for token in header.split():
        for piece in token.split("-"):
            piece = piece.strip()
            if piece:
                parts.append(piece)
    return parts


def _translate_number(number: str) -> str:
    """Bengali digits to ASCII with the dash formatting kept, spaces removed."""
    digits = to_ascii_digits(number)
    return re.sub(r"\s*-\s*", "-", digits)


def _translate_header(header: str) -> Tuple[str, Tuple[str, ...]]:
    """Translate the header line, keeping unmapped tokens visible."""
    parts = _header_parts(header)
    if not parts:
        return "", ()

    district = None
    letter = None
    metro = False
    unknown = []
    sequence = []

    for part in parts:
        key = _nfc(part)
        mapped = english_district(part)
        if key == _METRO:
            metro = True
            sequence.append(METRO_EN)
        elif mapped is not None:
            district = mapped
            sequence.append(mapped)
        else:
            mapped_letter = english_class_letter(part)
            if mapped_letter is not None:
                letter = mapped_letter
                sequence.append(mapped_letter)
            else:
                unknown.append(part)
                sequence.append(part)

    if district is not None and letter is not None and not unknown:
        if metro:
            return f"{district} {METRO_EN}-{letter}", ()
        return f"{district}-{letter}", ()

    # Something did not map: keep the reading readable and honest instead of
    # reformatting it into a header this module would be inventing.
    return " ".join(sequence), tuple(unknown)


def translate_plate(text: str) -> EnglishPlate:
    """Translate one recognised plate reading, full or partial.

    Never raises on empty or malformed input: a blank reading returns blank
    fields, a number-only reading returns the number, a header-only reading
    returns the header, and a Latin reading is passed through unchanged.
    """
    raw = text or ""
    clean = _normalize(raw)
    if not clean or not _has_bengali(clean):
        # Latin plate (or nothing): nothing to transliterate, nothing lost.
        return EnglishPlate(raw, clean, clean, ())

    header, number = _split_number(clean)
    header_en, unmapped = _translate_header(header)
    number_en = _translate_number(number)
    english = " ".join(part for part in (header_en, number_en) if part)
    return EnglishPlate(raw, clean, english, unmapped)


# Make sure the tables stay in step with the BRTA vocabulary they mirror. A
# district or series letter the reader can produce but this module cannot map
# would quietly become an "unmapped" token on every plate from that district.
_MISSING_DISTRICTS = [
    name for name in REGIONS if english_district(name) is None
]
_MISSING_LETTERS = [
    letter for letter in SERIES_LETTERS if english_class_letter(letter) is None
]
if _MISSING_DISTRICTS or _MISSING_LETTERS:  # pragma: no cover - a table bug
    raise ImportError(
        "plate_en_translator is missing mappings for districts "
        f"{_MISSING_DISTRICTS} and letters {_MISSING_LETTERS}"
    )
