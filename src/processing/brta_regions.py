"""BRTA registration regions, used to tell a real plate header from noise.

Every Bangladeshi plate starts with the district or metropolitan area the
vehicle was registered in ("ঢাকা", "চট্টগ্রাম", "নরসিংদী"), followed by an
optional "মেট্রো" and the vehicle-class letter. Tesseract returns Bengali
letter soup for plate frames and car bodies, and a header-sized crop taken
from a photo is exactly where that happens; requiring a known region name in
the reading is what separates the two.
"""
import difflib
from typing import Iterable

BENGALI_START = 0x0980
BENGALI_END = 0x09FF

REGIONS = (
    "ঢাকা",
    "চট্টগ্রাম",
    "খুলনা",
    "রাজশাহী",
    "সিলেট",
    "বরিশাল",
    "রংপুর",
    "ময়মনসিংহ",
    "কুমিল্লা",
    "নারায়ণগঞ্জ",
    "গাজীপুর",
    "টাঙ্গাইল",
    "কিশোরগঞ্জ",
    "নরসিংদী",
    "মানিকগঞ্জ",
    "মুন্সিগঞ্জ",
    "ফরিদপুর",
    "গোপালগঞ্জ",
    "মাদারীপুর",
    "শরীয়তপুর",
    "রাজবাড়ী",
    "পাবনা",
    "সিরাজগঞ্জ",
    "বগুড়া",
    "জয়পুরহাট",
    "নওগাঁ",
    "নাটোর",
    "চাঁপাইনবাবগঞ্জ",
    "দিনাজপুর",
    "ঠাকুরগাঁও",
    "পঞ্চগড়",
    "নীলফামারী",
    "লালমনিরহাট",
    "কুড়িগ্রাম",
    "গাইবান্ধা",
    "যশোর",
    "ঝিনাইদহ",
    "মাগুরা",
    "নড়াইল",
    "কুষ্টিয়া",
    "চুয়াডাঙ্গা",
    "মেহেরপুর",
    "বাগেরহাট",
    "সাতক্ষীরা",
    "বরগুনা",
    "ঝালকাঠি",
    "পিরোজপুর",
    "ভোলা",
    "পটুয়াখালী",
    "ফেনী",
    "নোয়াখালী",
    "লক্ষ্মীপুর",
    "চাঁদপুর",
    "ব্রাহ্মণবাড়িয়া",
    "হবিগঞ্জ",
    "মৌলভীবাজার",
    "সুনামগঞ্জ",
    "কক্সবাজার",
    "বান্দরবান",
    "রাঙ্গামাটি",
    "খাগড়াছড়ি",
    "জামালপুর",
    "শেরপুর",
    "নেত্রকোণা",
)


def words(text: str) -> Iterable[str]:
    """Bengali words in a reading, punctuation and short fragments dropped."""
    for raw in (text or "").split():
        word = "".join(
            char
            for char in raw
            if BENGALI_START <= ord(char) <= BENGALI_END
        )
        if len(word) >= 3:
            yield word


def names_region(text: str, cutoff: float = 0.8) -> bool:
    """True when the reading names a BRTA region (near misses allowed).

    "ঢাকা মেট্রো-গ" and "চট্টগ্রাম-গ" match directly; a header whose city was
    partly misread still matches when at least four fifths of the characters
    agree, which tolerates one wrong glyph in a long place name.
    """
    for word in words(text):
        if difflib.get_close_matches(word, REGIONS, n=1, cutoff=cutoff):
            return True
    return False


# Series letters BRTA prints after the region ("ঢাকা মেট্রো-গ").
# Consonants only is not the print alphabet: plates in LPDB-A also carry
# independent vowels as the series code ("ঢাকা মেট্রো-এ", "মাদারীপুর-ঈ",
# "বরগুনা-ঋ"), which is 31% of its held-out header strips. Printing the
# series from a set that lacks them does not lose the letter loudly - the
# snap simply falls back to the bare region ("ঢাকা মেট্রো") and drops it.
SERIES_LETTERS = tuple(
    "অআইঈউঊঋএঐওঔ"
    "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ"
)


# Spellings BRTA prints that are not the district's official name. Plates in
# LPDB-A carry them ("চট্ট মেট্রো-এ" 18 times, "রাজ মেট্রো-ল" 13), and a
# vocabulary of official names alone cannot snap them. The mapping gives the
# official district each printed short form stands for.
PRINT_DISTRICT_ALIASES = {"চট্ট": "চট্টগ্রাম", "রাজ": "রাজশাহী"}
PRINT_DISTRICTS = tuple(PRINT_DISTRICT_ALIASES)


def _compact(text: str) -> str:
    """Header text reduced to its Bengali characters, spacing and noise gone."""
    return "".join(
        char for char in (text or "") if BENGALI_START <= ord(char) <= BENGALI_END
    )


def _build_forms() -> dict:
    """Every header spelling BRTA can print, keyed by its compact form."""
    forms = {}
    for region in REGIONS + PRINT_DISTRICTS:
        for letter in SERIES_LETTERS:
            for display in (f"{region} মেট্রো-{letter}", f"{region}-{letter}"):
                forms[_compact(display)] = display
        for display in (f"{region} মেট্রো", region):
            forms[_compact(display)] = display
    return forms


_FORMS = _build_forms()
_FORM_KEYS = tuple(_FORMS)


def canonical_header(text: str, cutoff: float = 0.86) -> str:
    """Spell a header the way BRTA prints it, or give up and return None.

    A header-sized crop off a photo routinely loses or swaps a Bangla glyph:
    "ঢোকা মেট্রো-গ" for ঢাকা, "চ্টগ্রামগ" for চট্টগ্রাম-গ, or a Latin digit the
    segmenter picked up from the frame. Snapping the reading to the nearest
    registered header spelling repairs those and, when nothing is close enough,
    drops the header rather than let a misread reach the output.
    """
    key = _compact(text)
    if len(key) < 3:
        return None
    match = difflib.get_close_matches(key, _FORM_KEYS, n=1, cutoff=cutoff)
    return _FORMS[match[0]] if match else None
