"""Split one plate reading into the fields BRTA prints on the plate.

A Bangla plate carries two printed lines: the registration header
("ঢাকা মেট্রো-গ") and the number ("৩১-৯৯৫৭"). The reader returns them as a
single string, so the split lives here instead of being repeated by the debug
sheet and the web app.
"""
import re
from typing import Dict

from src.processing.brta_grammar import canonical_number
from src.processing.brta_regions import SERIES_LETTERS, canonical_header

# Bengali region -> the name the BRTA plate stands for. Only used to show a
# Latin name next to the Bengali one; unknown regions simply stay empty.
REGION_NAMES_EN = {
    "ঢাকা": "Dhaka",
    "চট্টগ্রাম": "Chattogram",
    # BRTA prints the short district spelling on many plates.
    "চট্ট": "Chattogram",
    "রাজ": "Rajshahi",
    "খুলনা": "Khulna",
    "রাজশাহী": "Rajshahi",
    "সিলেট": "Sylhet",
    "বরিশাল": "Barishal",
    "রংপুর": "Rangpur",
    "ময়মনসিংহ": "Mymensingh",
    "কুমিল্লা": "Cumilla",
    "নারায়ণগঞ্জ": "Narayanganj",
    "গাজীপুর": "Gazipur",
    "টাঙ্গাইল": "Tangail",
    "কিশোরগঞ্জ": "Kishoreganj",
    "নরসিংদী": "Narsingdi",
    "মানিকগঞ্জ": "Manikganj",
    "মুন্সিগঞ্জ": "Munshiganj",
    "ফরিদপুর": "Faridpur",
    "গোপালগঞ্জ": "Gopalganj",
    "মাদারীপুর": "Madaripur",
    "শরীয়তপুর": "Shariatpur",
    "রাজবাড়ী": "Rajbari",
    "পাবনা": "Pabna",
    "সিরাজগঞ্জ": "Sirajganj",
    "বগুড়া": "Bogura",
    "জয়পুরহাট": "Joypurhat",
    "নওগাঁ": "Naogaon",
    "নাটোর": "Natore",
    "চাঁপাইনবাবগঞ্জ": "Chapainawabganj",
    "দিনাজপুর": "Dinajpur",
    "ঠাকুরগাঁও": "Thakurgaon",
    "পঞ্চগড়": "Panchagarh",
    "নীলফামারী": "Nilphamari",
    "লালমনিরহাট": "Lalmonirhat",
    "কুড়িগ্রাম": "Kurigram",
    "গাইবান্ধা": "Gaibandha",
    "যশোর": "Jashore",
    "ঝিনাইদহ": "Jhenaidah",
    "মাগুরা": "Magura",
    "নড়াইল": "Narail",
    "কুষ্টিয়া": "Kushtia",
    "চুয়াডাঙ্গা": "Chuadanga",
    "মেহেরপুর": "Meherpur",
    "বাগেরহাট": "Bagerhat",
    "সাতক্ষীরা": "Satkhira",
    "বরগুনা": "Barguna",
    "ঝালকাঠি": "Jhalokati",
    "পিরোজপুর": "Pirojpur",
    "ভোলা": "Bhola",
    "পটুয়াখালী": "Patuakhali",
    "ফেনী": "Feni",
    "নোয়াখালী": "Noakhali",
    "লক্ষ্মীপুর": "Lakshmipur",
    "চাঁদপুর": "Chandpur",
    "ব্রাহ্মণবাড়িয়া": "Brahmanbaria",
    "হবিগঞ্জ": "Habiganj",
    "মৌলভীবাজার": "Moulvibazar",
    "সুনামগঞ্জ": "Sunamganj",
    "কক্সবাজার": "Cox's Bazar",
    "বান্দরবান": "Bandarban",
    "রাঙ্গামাটি": "Rangamati",
    "খাগড়াছড়ি": "Khagrachhari",
    "জামালপুর": "Jamalpur",
    "শেরপুর": "Sherpur",
    "নেত্রকোণা": "Netrokona",
}

# The series code is one letter from the set BRTA prints, vowels included
# ("ঢাকা মেট্রো-এ"); a fixed [ক-হ] range misses every vowel, because the
# independent vowels sit below ক in the Bengali block.
_SERIES_CLASS = "".join(SERIES_LETTERS)
_HEADER_RE = re.compile(
    rf"^(?P<district>.+?)(?:\s+মেট্রো)?(?:-(?P<series>[{_SERIES_CLASS}]))?$"
)
_SERIES_RE = re.compile(rf"মেট্রো\s*-?\s*([{_SERIES_CLASS}])")


def _has_digit(token: str) -> bool:
    """True for a Bengali or Latin digit somewhere in the token."""
    return any(char.isdigit() or "\u09e6" <= char <= "\u09ef" for char in token)


def describe(text: str) -> Dict[str, str]:
    """Fields of one reading: district, metro, series, number and header.

    Nothing here can invent data: a value the recogniser did not read stays
    empty, so the page can print a dash instead of a guess.
    """
    tokens = (text or "").split()

    number_tokens = []
    while tokens and _has_digit(tokens[-1]):
        number_tokens.insert(0, tokens[-1])
        tokens.pop()
    number = " ".join(number_tokens)
    # Printed as DD-DDDD when the digits already say so; otherwise as read.
    number = canonical_number(number) or number
    header_raw = " ".join(tokens)

    header = canonical_header(header_raw) if header_raw else None

    district = metro = series = ""
    if header:
        match = _HEADER_RE.match(header)
        if match:
            district = (match.group("district") or "").strip()
            series = match.group("series") or ""
        if "মেট্রো" in header:
            metro = "মেট্রো"
        if not series:
            tail = _SERIES_RE.search(header)
            series = tail.group(1) if tail else ""
    elif header_raw:
        # No registered spelling: keep what was read, but do not pretend it is
        # a canonical header.
        district = header_raw.split()[0]
        tail = _SERIES_RE.search(header_raw)
        series = tail.group(1) if tail else ""
        if "মেট্রো" in header_raw:
            metro = "মেট্রো"

    return {
        "header": header or header_raw,
        "district": district,
        "district_en": REGION_NAMES_EN.get(district, ""),
        "metro": metro,
        "series": series,
        "number": number,
    }
