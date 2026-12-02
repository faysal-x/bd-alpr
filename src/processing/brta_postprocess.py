"""
Deterministic BRTA post-processing for one decoded plate line.

The CTC recogniser has no idea what a plate may say, so its top line comes back
with the kind of damage a character model makes: a swapped glyph (``ঢকা``), a
dropped cluster (``চটগ্রাম``), a lost hyphen (``ঢাকা মেট্রো ঘ``) or a doubled
one. The number line is far steadier, but its dash is a single thin glyph and
goes missing too.

Both lines have a fixed, small, known shape, so fixing them is a matching
problem, not a language-model problem: a district from the BRTA list, an
optional ``মেট্রো``, one class letter, and ``DD-DDDD``. This module measures
that distance with a banded Levenshtein search, refuses to snap when the answer
is not clear, and returns the raw text next to the snapped one so a correction
can always be audited.

Every function here is pure, allocates only small lists and runs in well under
a millisecond; nothing is loaded from disk.
"""
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.processing.brta_grammar import canonical_number
from src.processing.brta_regions import (
    PRINT_DISTRICTS,
    PRINT_DISTRICT_ALIASES,
    REGIONS,
    SERIES_LETTERS,
)

# The class letter BRTA prints after the region. This is every independent
# letter the recogniser's charset can emit, a superset of the official
# 32-letter class list: the extras are the vowel series codes real plates carry
# (ঢাকা মেট্রো-এ, ঢাকা মেট্রো-ঐ, মাদারীপুর-ঈ, বরগুনা-ঋ), which are 31% of the
# held-out header strips.
CLASS_LETTERS = SERIES_LETTERS

METRO_MARK = "মেট্রো"

# Regions whose plates may carry মেট্রো. A plate that prints it elsewhere is
# not a BRTA header this module will vouch for.
METRO_REGIONS = (
    "ঢাকা",
    "চট্টগ্রাম",
    "খুলনা",
    "রাজশাহী",
    "সিলেট",
    "বরিশাল",
    "রংপুর",
    "গাজীপুর",
)

# Single glyphs that are not class letters but are one visual step away from
# one: the nukta forms (য়, ড়, ঢ়) and khanda ta, which a reader can emit and
# the trained charset cannot (it has only য, ড, ঢ, ত). Every other Bengali
# letter is itself a legal class letter, so an exact read always wins and no
# aspirated/unaspirated substitution is ever applied to a valid letter.
CONFUSABLE_LETTERS = {
    unicodedata.normalize("NFD", read): printed
    for read, printed in (("য়", "য"), ("ড়", "ড"), ("ঢ়", "ঢ"), ("ৎ", "ত"))
}

_DASHES = "-–—―−‐_"
_NUMBER_DIGITS = "০১২৩৪৫৬৭৮৯"
_NUKTA = "\u09bc"


def _bengali(text: str) -> str:
    """Only the Bengali characters of a string."""
    return "".join(char for char in (text or "") if 0x0980 <= ord(char) <= 0x09FF)


def _match_bengali(text: str) -> str:
    """Bengali characters in NFD, the form every comparison uses.

    The nukta letters (য়, ড়, ঢ়) are composition exclusions: NFC leaves a
    reading decomposed even when the vocabulary spells them as one code point,
    so both sides are decomposed here instead of trusted to be comparable.
    """
    return unicodedata.normalize("NFD", _bengali(text))


# Compact region key -> spelling to print. Printed short forms (চট্ট, রাজ) are
# their own entries, exactly as BRTA spells them.
_REGION_FORMS: Dict[str, str] = {
    _match_bengali(name): name for name in REGIONS + PRINT_DISTRICTS
}
_REGION_KEYS: Tuple[str, ...] = tuple(_REGION_FORMS)


@dataclass(frozen=True)
class Postprocessed:
    """One plate line before and after BRTA syntax correction.

    ``raw_text`` is what the recogniser emitted, ``clean_text`` is what the
    caller should print; ``is_valid_brta`` says the clean text really is a BRTA
    header/number rather than the raw text with tidied spacing, and
    ``corrected`` says characters had to change to get there.
    """

    raw_text: str
    clean_text: str
    is_valid_brta: bool
    corrected: bool = False
    region: str = ""
    metro: bool = False
    series: str = ""
    number: str = ""


def _tidy(text: str) -> str:
    """The reading as it was, minus its surrounding and repeated whitespace."""
    kept = []
    for char in unicodedata.normalize("NFC", text or ""):
        if char in _DASHES:
            kept.append("-")
        elif char.isspace():
            kept.append(" ")
        elif 0x0980 <= ord(char) <= 0x09FF or char.isalnum():
            kept.append(char)
    return " ".join("".join(kept).split())


def edit_distance(first: str, second: str, limit: int = 2) -> int:
    """Banded Levenshtein distance, capped at ``limit + 1``.

    Only the diagonal band of width ``2 * limit + 1`` can hold a value under
    the limit, so anything wider is never computed: matching a reading against
    every district stays a few thousand integer operations.
    """
    first, second = first or "", second or ""
    if first == second:
        return 0
    if abs(len(first) - len(second)) > limit:
        return limit + 1
    too_far = limit + 1
    previous = list(range(len(second) + 1))
    for row in range(1, len(first) + 1):
        low = max(1, row - limit)
        high = min(len(second), row + limit)
        current = [too_far] * (len(second) + 1)
        current[0] = row
        for column in range(low, high + 1):
            current[column] = min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (first[row - 1] != second[column - 1]),
            )
        if min(current) > limit:
            return too_far
        previous = current
    return min(previous[-1], too_far)


def _region_limit(key: str) -> int:
    """How many edits a region may be off by.

    Two edits on a three-letter name is most of the word, so short names have
    to be read exactly or one glyph off; longer ones may lose or swap a couple
    of glyphs, which is what a cropped strip actually does.
    """
    return 2 if len(key) >= 4 else 1


def _match_region(compact: str, max_edits: Optional[int] = None) -> Optional[str]:
    """Lexicon spelling for a region reading, or None when it is not clear."""
    if not compact:
        return None
    scored: List[Tuple[int, str]] = []
    for key in _REGION_KEYS:
        limit = _region_limit(key)
        if max_edits is not None:
            limit = min(limit, max_edits)
        distance = edit_distance(compact, key, limit)
        if distance <= limit:
            scored.append((distance, _REGION_FORMS[key]))
    if not scored:
        return None
    scored.sort()
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        # Two districts equally close: do not choose one of them.
        return None
    return scored[0][1]


def _match_class_letter(letter: str) -> Optional[str]:
    """The class letter, allowing one unambiguous visual confusion."""
    if letter in CLASS_LETTERS:
        return letter
    normalized = unicodedata.normalize("NFD", letter)
    if normalized in CLASS_LETTERS:
        return normalized
    mapped = CONFUSABLE_LETTERS.get(normalized)
    if mapped is not None and mapped in CLASS_LETTERS:
        return mapped
    return None


def _strip_metro(token: str) -> Tuple[str, bool]:
    """Split a trailing fuzzy ``মেট্রো`` off one token.

    The cut has to happen on composed text: in NFD the ``ো`` of মেট্রো is two
    code points, and a cut counted in those lands inside the vowel sign and
    leaves a stray mark on the district.
    """
    token = unicodedata.normalize("NFC", token)
    if edit_distance(token, METRO_MARK, 2) <= 2:
        return "", True
    # Several cut points can be within two edits of মেট্রো (a shorter suffix
    # matches by pretending glyphs were inserted), so take the cut that reads
    # best rather than the first that fits: closest distance, then closest to
    # the real length, then the longest.
    best = None
    for size in range(4, min(8, len(token)) + 1):
        suffix = token[-size:]
        distance = edit_distance(suffix, METRO_MARK, 2)
        if distance > 2:
            continue
        key = (distance, abs(size - len(METRO_MARK)), -size)
        if best is None or key < best[0]:
            best = (key, token[:-size])
    if best is None:
        return token, False
    return best[1], True


def _tail_letter(token: str) -> str:
    """The last written glyph, with a nukta kept on its base letter."""
    if len(token) >= 2 and token[-1] == _NUKTA:
        return token[-2:]
    return token[-1:]


def _split_letter(tokens: List[str]) -> Optional[Tuple[List[str], str]]:
    """Split the trailing class letter off the tokens, glued or separated."""
    if not tokens:
        return None
    last = tokens[-1]
    tail = _tail_letter(last)
    if _match_class_letter(tail) is None:
        return None
    if tail == last:
        return tokens[:-1], tail
    return tokens[:-1] + [last[: -len(tail)]], tail


def postprocess_top_line(text: str) -> Postprocessed:
    """Snap a decoded top line to ``<District> [মেট্রো]-<ClassLetter>``.

    A reading is only rewritten when the district is within the edit budget
    *and* is the single closest lexicon entry, and the class letter is either a
    legal letter or one unambiguous visual confusion of one. Otherwise the raw
    text comes back unchanged with ``is_valid_brta`` false: a plate with no
    header, or a header the model mangled beyond repair, must not turn into an
    invented district.
    """
    raw = text or ""
    tidy = _tidy(raw)
    compact = _match_bengali(tidy)
    unchanged = Postprocessed(raw_text=raw, clean_text=tidy, is_valid_brta=False)
    if not compact:
        return unchanged
    if any(char in _NUMBER_DIGITS for char in tidy):
        # A Bangla number line, or a whole plate read: not this line's business.
        # A stray ASCII digit in the noise is not: it is dropped with the rest
        # of the noise when the district behind it is matched.
        return unchanged

    split = _split_letter(tidy.split())
    if split is None:
        return unchanged
    tokens, read_letter = split

    metro = False
    region_tokens: List[str] = []
    for token in tokens:
        compact_token = _bengali(token)
        if not metro:
            prefix, matched = _strip_metro(compact_token)
            if matched:
                metro = True
                if prefix:
                    region_tokens.append(prefix)
                continue
        region_tokens.append(compact_token)

    # The district is printed immediately before মেট্রো / the class letter, so
    # try the longest run ending there and shorten it until it matches: a
    # leading noise word ("আর খাগড়াছডি-ল") must not hide an otherwise clean
    # district. Dropping tokens costs the benefit of the doubt, so a shortened
    # run may only be one glyph off.
    region = None
    for start in range(len(region_tokens)):
        candidate = _match_region(
            _match_bengali("".join(region_tokens[start:])),
            max_edits=None if start == 0 else 1,
        )
        if candidate is not None:
            region = candidate
            break
    if region is None:
        return unchanged
    if metro and PRINT_DISTRICT_ALIASES.get(region, region) not in METRO_REGIONS:
        return unchanged
    series = _match_class_letter(read_letter)
    if series is None:
        return unchanged

    clean = f"{region} {METRO_MARK}-{series}" if metro else f"{region}-{series}"
    return Postprocessed(
        raw_text=raw,
        clean_text=clean,
        is_valid_brta=True,
        corrected=compact != _match_bengali(clean),
        region=region,
        metro=metro,
        series=series,
    )


def postprocess_number(text: str) -> Postprocessed:
    """Print a decoded number line as ``DD-DDDD`` when it holds six digits.

    Missing, doubled or spaced hyphens all disappear into the digits and the
    dash is re-printed from them; a reading that does not have six Bengali
    digits keeps its own text and is not called valid.
    """
    raw = text or ""
    canonical = canonical_number(raw)
    if canonical is None:
        return Postprocessed(raw_text=raw, clean_text=_tidy(raw), is_valid_brta=False)
    return Postprocessed(
        raw_text=raw,
        clean_text=canonical,
        is_valid_brta=True,
        corrected=canonical != _tidy(raw),
        number=canonical,
    )


def postprocess_plate(text: str) -> Postprocessed:
    """Post-process a whole reading: top line plus number line."""
    raw = text or ""
    tokens = _tidy(raw).split()
    number_tokens: List[str] = []
    while tokens and any(char in _NUMBER_DIGITS for char in tokens[-1]):
        number_tokens.insert(0, tokens.pop())
    header_text = " ".join(tokens)
    number_text = " ".join(number_tokens)

    header = postprocess_top_line(header_text) if header_text else None
    number = postprocess_number(number_text) if number_text else None
    if header is None and number is None:
        return Postprocessed(raw_text=raw, clean_text=_tidy(raw), is_valid_brta=False)

    pieces = [
        part.clean_text
        for part in (header, number)
        if part is not None and part.clean_text
    ]
    clean = " ".join(pieces)
    header_ok = header is None or header.is_valid_brta
    number_ok = number is None or number.is_valid_brta
    return Postprocessed(
        raw_text=raw,
        clean_text=clean,
        is_valid_brta=bool(header_ok and number_ok and (header or number)),
        corrected=clean != _tidy(raw),
        region=header.region if header else "",
        metro=header.metro if header else False,
        series=header.series if header else "",
        number=number.clean_text if number else "",
    )
