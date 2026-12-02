"""
Read a plate crop with both engines and pick the right answer.

* Latin / mixed plates -> PaddleOCR PP-OCR (English) on enhanced variants.
* Bangla plates        -> Tesseract ``ben+eng``.

Tesseract runs only when the English read is missing or weak (``mode: auto``),
or always with ``mode: always``. A mostly-Bengali reading wins over the Latin
one unless the Latin read is clearly more confident; the English model emits
Latin garbage for Bengali glyphs, but a single stray Bengali glyph is noise.
"""
import logging
from typing import NamedTuple, Optional, Tuple

import numpy as np

from src.processing.bangla_recognizer import (
    BENGALI_END,
    BENGALI_START,
    BanglaRecognizer,
    bengali_digits,
    bengali_ratio,
)
from src.processing.brta_grammar import HeaderLexicon, with_number_form
from src.processing.brta_postprocess import postprocess_top_line
from src.processing.enhancer import Enhancer
from src.processing.plate_crop import whole_plate_crop
from src.processing.recognizer import TextRecognizer
from src.utils.image_ops import crop_with_padding

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]


# Windows (top, span) as fractions of a whole-plate crop's height, tried
# when the ink profile merges both printed rows: a BRTA header sits in the
# upper part of the plate, below the top frame.
HEADER_WINDOWS = (
    (0.12, 0.40),
    (0.14, 0.35),
    (0.08, 0.40),
    (0.16, 0.35),
    (0.10, 0.40),
)


_EDGE_JUNK = " \t|-–—.,;:!?'\"()[]{}/\\*•·_~`^#@&+=<>»«“”‘’।॥"


def _clean(text: str) -> str:
    """Collapse whitespace and trim junk punctuation from the plate ends.

    Only ASCII edge junk is removed: Bengali combining marks (matras) are not
    alphanumeric and must never be trimmed.
    """
    text = " ".join((text or "").split())
    return text.strip(_EDGE_JUNK)


def _drop_latin_noise(text: str) -> str:
    """Remove Latin-only words from a Bangla reading.

    Tesseract running ``ben+eng`` emits Latin letter soup for Bengali glyphs it
    cannot read ("labs" for "ঢাকা"), and the English model often shreds the
    same word more cleanly than it shreds the rest of the plate. Such a word
    carries no information, so it is dropped when it has no digits at all;
    Bengali words, Latin words containing digits (``MH12``) and every digit
    string are kept.
    """
    kept = []
    for word in (text or "").split():
        has_alpha = any(c.isalpha() for c in word)
        ascii_latin_only = has_alpha and all(ord(c) < 128 for c in word if c.isalpha())
        has_digits = any(c.isdigit() for c in word)
        if ascii_latin_only and not has_digits:
            continue
        kept.append(word)
    return " ".join(kept)


def _vertical_overlap(a: Box, b: Box) -> float:
    """How much of the shorter box's height the two boxes share."""
    top, bottom = max(a[1], b[1]), min(a[3], b[3])
    if bottom <= top:
        return 0.0
    return (bottom - top) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _horizontal_gap(a: Box, b: Box) -> int:
    """Horizontal distance between two boxes (0 when they touch/overlap)."""
    if a[2] < b[0]:
        return b[0] - a[2]
    if b[2] < a[0]:
        return a[0] - b[2]
    return 0


def _bengali_letters(text: str) -> int:
    """Count Bengali script letters (the Bangla alphabet, not digits)."""
    return sum(
        1
        for char in text or ""
        if char.isalpha() and BENGALI_START <= ord(char) <= BENGALI_END
    )


def _has_digit(token: str) -> bool:
    """True when a token carries a Bengali or ASCII digit."""
    return any(
        char.isdigit() or "\u09e6" <= char <= "\u09ef" for char in token
    )


def _digit_count(text: str) -> int:
    """Bengali or ASCII digits in a reading (a number row's information)."""
    return sum(
        1
        for char in text or ""
        if char.isdigit() or "\u09e6" <= char <= "\u09ef"
    )


def _split_lines(text: str) -> Tuple[str, str]:
    """Split one reading into its header and its number, whatever the order.

    A whole-plate read usually comes back as ``header number``, but the CTC
    decoder sometimes emits the number first. The number is the run of tokens
    carrying digits; everything else is the header. Two runs of digits (a
    header with a stray digit) keep the trailing run as the number.
    """
    tokens = (text or "").split()
    number: list = []
    while tokens and _has_digit(tokens[-1]):
        number.insert(0, tokens.pop())
    if number and _bengali_letters(number[0]) > 0:
        # A fused read ("ঢাকা মেট্রো-ঘ১২-৩৫৭৬" with the space lost): keep the
        # Bengali part on the header side so the number stays a number.
        first = number[0]
        cut = next(
            i
            for i, char in enumerate(first)
            if char.isdigit() or "\u09e6" <= char <= "\u09ef"
        )
        if cut > 0:
            tokens.append(first[:cut])
            number[0] = first[cut:]
    if not number:
        digits = [i for i, token in enumerate(tokens) if _has_digit(token)]
        if digits:
            start, end = digits[0], digits[-1] + 1
            header = tokens[:start] + tokens[end:]
            return " ".join(header), " ".join(tokens[start:end])
    return " ".join(tokens), " ".join(number)


def _group_by_baseline(lines):
    """Group text lines that share a baseline (words of the same printed line)."""
    groups: list = []
    for line in sorted(lines, key=lambda l: (l.box[1] + l.box[3]) / 2.0):
        for group in groups:
            gy1 = min(item.box[1] for item in group)
            gy2 = max(item.box[3] for item in group)
            top, bottom = max(gy1, line.box[1]), min(gy2, line.box[3])
            if bottom <= top:
                continue
            shortest = min(line.box[3] - line.box[1], gy2 - gy1)
            if (bottom - top) / max(1, shortest) >= 0.5:
                group.append(line)
                break
        else:
            groups.append([line])
    return groups


class HeaderRead(NamedTuple):
    """One reading of the header strip, with the confidence that produced it."""

    text: str
    confidence: float
    source: str = ""


class PlateLines(NamedTuple):
    """The two printed lines of one plate, kept apart.

    A reading's text is built from these, and the flags travel with it, so a
    number-only read cannot pass for a complete plate: ``has_top_line`` says
    whether a header was actually read, and ``low_confidence_lines`` names the
    lines that were not (``"top"`` when the header strip was unreadable).
    """

    top_text: str = ""
    bottom_text: str = ""
    low_confidence_lines: Tuple[str, ...] = ()

    @property
    def has_top_line(self) -> bool:
        return bool(self.top_text)

    def full_text(self, placeholder: str = "") -> str:
        """``<top> <bottom>`` - the project's plate format.

        ``placeholder`` is printed in place of a header that was not read, and
        only when the caller configured one.
        """
        header = self.top_text or placeholder
        if header and self.bottom_text:
            return f"{header} {self.bottom_text}"
        return header or self.bottom_text


class PlateText(NamedTuple):
    text: str
    confidence: float
    script: str
    box: Optional[Box] = None
    top_text: str = ""
    bottom_text: str = ""
    low_confidence_lines: Tuple[str, ...] = ()

    @property
    def has_top_line(self) -> bool:
        return bool(self.top_text)

    @property
    def full_text(self) -> str:
        return self.text


class PlateReader:
    def __init__(
        self,
        enhancer: Enhancer,
        recognizer: TextRecognizer,
        bangla: Optional[BanglaRecognizer] = None,
        try_variants: bool = True,
        padding: float = 0.03,
        bangla_mode: str = "always",
        auto_below: float = 0.85,
        top_line: bool = True,
        rec_model=None,
        header_lexicon: bool = True,
        header_min_confidence: float = 0.85,
        top_min_confidence: float = 0.45,
        missing_top_line: str = "",
        debug_lines: bool = False,
        whole_crop: bool = True,
        whole_crop_height: int = 96,
    ) -> None:
        self.enhancer = enhancer
        self.recognizer = recognizer
        self.bangla = bangla
        # Optional trained Bangla line recognizer (models/plate_rec/*.onnx).
        self.rec_model = rec_model
        # Decode the header against the spellings BRTA prints instead of
        # letting the character model free-run; see brta_grammar.
        self.header_lexicon = bool(header_lexicon)
        self.header_min_confidence = float(header_min_confidence)
        # A header read below this is still reported, but flagged.
        self.top_min_confidence = float(top_min_confidence)
        # Only a configured placeholder is ever printed for a lost header.
        self.missing_top_line = str(missing_top_line or "")
        # Log every decoded line (text, confidence, crop size, ordering).
        self.debug_lines = bool(debug_lines)
        self._lexicon = None
        self._lexicon_ready = False
        self.try_variants = try_variants
        self.padding = float(padding)
        # Read the plate detector's whole-plate box as one object: rectify it,
        # enhance it once, then split its printed rows. See plate_crop.
        self.whole_crop = bool(whole_crop)
        self.whole_crop_height = int(whole_crop_height)
        self.bangla_mode = bangla_mode
        self.auto_below = float(auto_below)
        self.read_top_line = bool(top_line)

    def read(self, crop: np.ndarray, box: Box) -> Optional[PlateText]:
        plate_crop = crop_with_padding(crop, box, padding=self.padding)
        if plate_crop.size == 0:
            return None

        if self.try_variants:
            latin = self.recognizer.recognize_best(
                self.enhancer.variants(plate_crop)
            )
        else:
            latin = self.recognizer.recognize(self.enhancer.enhance(plate_crop))

        bangla = self._read_with_model(plate_crop)
        run_bangla = (
            bangla is None
            and self.bangla is not None
            and self.bangla.available
            and self.bangla_mode != "off"
            and (
                self.bangla_mode == "always"
                or latin is None
                or latin[1] < self.auto_below
            )
        )
        if run_bangla:
            bangla = self.bangla.recognize(plate_crop)

        bangla_text, bangla_conf = (bangla or ("", 0.0))
        latin_text, latin_conf = (latin or ("", 0.0))

        # Bengali is preferred when the reading is mostly Bengali script and
        # is not clearly weaker than the Latin read. A stray Bengali glyph in
        # an otherwise Latin reading (common on noisy plates) does not win.
        prefer_bangla = bool(bangla_text) and bengali_ratio(bangla_text) >= 0.5
        if prefer_bangla and latin_text and latin_conf > bangla_conf * 1.15:
            prefer_bangla = False

        if prefer_bangla:
            text, confidence, script = (
                _clean(_drop_latin_noise(bangla_text)),
                bangla_conf,
                "bangla",
            )
        elif latin_text:
            text, confidence, script = _clean(latin_text), latin_conf, "latin"
        elif bangla_text:
            text, confidence, script = (
                _clean(_drop_latin_noise(bangla_text)),
                bangla_conf,
                "bangla",
            )
        else:
            return None
        if self.debug_lines:
            logger.info(
                "plate lines | bangla=%r (%.3f) latin=%r (%.3f) chosen=%s",
                bangla_text,
                bangla_conf,
                latin_text,
                latin_conf,
                script,
            )

        if not text:
            return None
        # The number line has a fixed shape (DD-DDDD); the lines are split
        # first, so re-spelling the number only ever touches the number.
        lines = self._plate_lines(crop, box, text, confidence, script)
        return PlateText(
            text=lines.full_text(self.missing_top_line),
            confidence=confidence,
            script=script,
            top_text=lines.top_text,
            bottom_text=lines.bottom_text,
            low_confidence_lines=lines.low_confidence_lines,
        )

    # ------------------------------------------------------------------
    # Whole-plate path
    # ------------------------------------------------------------------
    def read_whole(self, region: np.ndarray, box: Box) -> Optional[PlateText]:
        """Read one whole plate: crop, rectify, enhance, then both rows.

        ``box`` is the plate detector's box, which covers both printed rows.
        The crop is rectified and enhanced once (:mod:`plate_crop`), then the
        rows found in it are read on their own - the header against the BRTA
        lexicon, the number against the line recogniser - so neither line is
        lost to a box that only covered the other one.
        """
        if not self.whole_crop or region is None or region.size == 0:
            return None
        prepared = whole_plate_crop(
            region,
            box,
            enhancer=self.enhancer,
            target_height=self.whole_crop_height,
        )
        if prepared.image.size == 0:
            return None
        if self.debug_lines:
            logger.info(
                "plate crop | rectified=%s crop=%dx%d bands=%s",
                prepared.method,
                prepared.image.shape[1],
                prepared.image.shape[0],
                prepared.bands,
            )

        image, bands = prepared.image, prepared.bands
        if len(bands) >= 2:
            # The line models read one printed row, so each row of this one
            # rectified crop is read on its own: the header against the BRTA
            # lexicon, the number against the line recogniser.
            header = self._read_header(self._row(image, bands[-2]))
            number = self._read_number_line(self._row(image, bands[-1]))
            if number is not None:
                bottom_text, confidence, script = number
                if header is not None and header.text:
                    low = (
                        ()
                        if header.confidence >= self.top_min_confidence
                        else ("top",)
                    )
                    return PlateText(
                        text=f"{header.text} {bottom_text}",
                        confidence=confidence,
                        script=script,
                        box=prepared.box,
                        top_text=header.text,
                        bottom_text=bottom_text,
                        low_confidence_lines=low,
                    )
                # The number row was read but the header row was not: report
                # it exactly as the line path does, flagged instead of hidden.
                return PlateText(
                    text=bottom_text,
                    confidence=confidence,
                    script=script,
                    box=prepared.box,
                    bottom_text=bottom_text,
                    low_confidence_lines=("top",),
                )

        # One row: a single-line (Latin) plate, or a crop whose rows did not
        # separate. Read it whole, exactly as the line path would.
        return self._read_single_line(image, prepared.box)

    def read_header_row(
        self, region: np.ndarray, box: Box
    ) -> Optional[HeaderRead]:
        """The header row of the plate inside ``box``, on its own.

        The number row and the header row sit at different heights, so the
        tight text box that reads the number best usually stops below the
        header and the header is never seen. ``box`` is the plate box the
        locator found (it covers both rows); the crop is rectified and
        enhanced once, then the strip holding the header is read alone.

        The band the row profile finds is tried first; the top edge is then
        trimmed a little and the strip re-read, because the printed frame and
        the red plate text above the header are ink the header lexicon cannot
        ignore (on a two-row plate the untrimmed band read nothing at all,
        while the same band 3% shorter read the header correctly).
        """
        if region is None or region.size == 0:
            return None
        prepared = whole_plate_crop(
            region,
            box,
            enhancer=self.enhancer,
            target_height=self.whole_crop_height,
        )
        image, bands = prepared.image, prepared.bands
        if image.size == 0:
            return None
        height = image.shape[0]
        strips = []
        if len(bands) >= 2:
            strips.append(self._row(image, bands[-2]))
        for top, bottom in ((0.03, 0.45), (0.05, 0.45)):
            y1, y2 = int(top * height), int(bottom * height)
            if y2 - y1 >= 6:
                strips.append(image[y1:y2])
        # On a small, soft plate the gap between the two printed rows is
        # thinner than MIN_ROW_GAP, so the row profile reports one band over
        # both rows and every strip above starts at the crop's top edge and
        # swallows the number row. The header then has to be found by where
        # BRTA prints it: a window starting inside the plate, a little below
        # the top frame. Measured on a plate whose rows merged (rows 6-80 of
        # a 96-px crop): the top-edge strips read nothing, rows 11-49 read
        # "ঢাকা মেট্রো-ল" at 0.975.
        for top, span in HEADER_WINDOWS:
            y1, y2 = int(top * height), int((top + span) * height)
            if y2 - y1 >= 6:
                strips.append(image[y1:y2])

        # The strips overlap the same header at different offsets, and a
        # strip half a row off can decode a confident but wrong region name.
        # Keep the surest reading instead of the first one that says
        # something, and stop as soon as one is sure enough to trust.
        best = None
        for strip in strips:
            if strip is None or strip.size == 0:
                continue
            reading = self._read_header(strip)
            if reading is None or not reading.text:
                continue
            if best is None or reading.confidence > best.confidence:
                best = reading
            if best.confidence >= self.header_min_confidence:
                break
        return best

    @staticmethod
    def _row(image: np.ndarray, band: Tuple[int, int]) -> np.ndarray:
        """Slice one printed row out of a whole-plate crop."""
        top, bottom = band
        return image[max(0, top) : min(image.shape[0], bottom)]

    def _read_number_line(
        self, strip: np.ndarray
    ) -> Optional[Tuple[str, float, str]]:
        """Best reading of one number row, with the engine that produced it.

        The trained line recogniser is the strongest reader of a tight Bangla
        row, Tesseract is the fallback, and PP-OCR stays for Latin plates
        whose rows the split also isolates. The longest run of digits wins, so
        a confident but truncated read cannot beat a complete one.
        """
        if strip is None or strip.size == 0:
            return None

        candidates: list = []
        reading = self._read_with_model(strip)
        if reading is not None:
            candidates.append((reading[0], reading[1], "bangla"))
        if (
            self.bangla is not None
            and self.bangla.available
            and self.bangla_mode != "off"
        ):
            try:
                reading = self.bangla.recognize(
                    strip, psm=getattr(self.bangla, "psm", 7)
                )
            except Exception as exc:  # noqa: BLE001 - other engines remain
                logger.error("Tesseract number read failed: %s", exc)
                reading = None
            if reading is not None:
                text = _clean(_drop_latin_noise(reading[0]))
                if bengali_ratio(text) >= 0.5:
                    candidates.append((text, reading[1], "bangla"))
        try:
            if self.try_variants:
                latin = self.recognizer.recognize_best(
                    self.enhancer.variants(strip)
                )
            else:
                latin = self.recognizer.recognize(self.enhancer.enhance(strip))
        except Exception as exc:  # noqa: BLE001 - other engines remain
            logger.error("Latin number read failed: %s", exc)
            latin = None
        if latin is not None:
            candidates.append((_clean(latin[0]), latin[1], "latin"))

        best = None
        for text, confidence, script in candidates:
            digits = _digit_count(text)
            if digits < 2:
                continue
            # A Bengali read wins a tie: ASCII digits for Bengali ones are a
            # lossy read of the same row, not a different plate.
            score = (digits, 1 if script == "bangla" else 0, confidence)
            if best is None or score > best[0]:
                best = (score, text, float(confidence), script)
        if best is None:
            return None
        _, text, confidence, script = best
        text = with_number_form(text)
        if not text:
            return None
        return text, confidence, script

    def _read_single_line(
        self, strip: np.ndarray, box: Box
    ) -> Optional[PlateText]:
        """Read a one-line plate, or a whole plate whose rows merged."""
        if strip is None or strip.size == 0:
            return None
        try:
            if self.try_variants:
                latin = self.recognizer.recognize_best(self.enhancer.variants(strip))
            else:
                latin = self.recognizer.recognize(self.enhancer.enhance(strip))
        except Exception as exc:  # noqa: BLE001 - Bangla may still read it
            logger.error("Latin read failed: %s", exc)
            latin = None
        bangla = self._read_with_model(strip)
        run_bangla = (
            bangla is None
            and self.bangla is not None
            and self.bangla.available
            and self.bangla_mode != "off"
            and (
                self.bangla_mode == "always"
                or latin is None
                or latin[1] < self.auto_below
            )
        )
        if run_bangla:
            bangla = self.bangla.recognize(strip)

        bangla_text, bangla_conf = (bangla or ("", 0.0))
        latin_text, latin_conf = (latin or ("", 0.0))
        prefer_bangla = bool(bangla_text) and bengali_ratio(bangla_text) >= 0.5
        if prefer_bangla and latin_text and latin_conf > bangla_conf * 1.15:
            prefer_bangla = False

        if prefer_bangla:
            text, confidence, script = (
                _clean(_drop_latin_noise(bangla_text)),
                bangla_conf,
                "bangla",
            )
        elif latin_text:
            text, confidence, script = _clean(latin_text), latin_conf, "latin"
        elif bangla_text:
            text, confidence, script = (
                _clean(_drop_latin_noise(bangla_text)),
                bangla_conf,
                "bangla",
            )
        else:
            return None
        if not text:
            return None

        header, number = _split_lines(text)
        number = with_number_form(number)
        if header and number:
            return PlateText(
                text=f"{header} {number}",
                confidence=confidence,
                script=script,
                box=box,
                top_text=header,
                bottom_text=number,
            )
        return PlateText(
            text=text,
            confidence=confidence,
            script=script,
            box=box,
            bottom_text=number or text,
        )

    def _read_with_model(
        self, plate_crop: np.ndarray
    ) -> Optional[Tuple[str, float]]:
        """Bangla reading from the trained recognizer, when it has one.

        The model reads one printed line and knows nothing about Latin, so a
        reading that is not mostly Bengali is discarded and Tesseract runs
        exactly as before.
        """
        if self.rec_model is None or self.bangla_mode == "off":
            return None
        if not getattr(self.rec_model, "available", False):
            return None
        reading = self.rec_model.recognize(plate_crop)
        if self.debug_lines:
            text, confidence = reading or ("", 0.0)
            logger.info(
                "plate lines | ctc raw=%r conf=%.3f crop=%dx%d",
                text,
                confidence,
                plate_crop.shape[1],
                plate_crop.shape[0],
            )
        if reading is None or bengali_ratio(reading[0]) < 0.5:
            return None
        return reading

    # ------------------------------------------------------------------
    # BRTA two-line plates
    # ------------------------------------------------------------------
    def top_line(
        self, region: np.ndarray, plate_box: Box
    ) -> Optional[HeaderRead]:
        """Read the line printed above a plate's number line, or None.

        A BRTA plate stacks two lines: the Bangla city / vehicle-class line on
        top ("ঢাকা মেট্রো-গ") and the registration number below. The number
        line is what the recognisers read, so the plate box never covers the
        whole plate; here the region above it is searched with Tesseract's
        sparse layout mode, and the line found there is re-read on its own
        strip (single-line segmentation) so the small glyphs are decoded.

        When the header is too small for sparse segmentation to see it, the
        band directly above the number line is scanned instead, at heights
        derived from the number line itself, and only a reading that names a
        real BRTA region is accepted - letter soup from the plate frame or the
        car body never becomes a prefix.

        Only Bengali text is accepted, so a plate with a Latin top line (or a
        single-line plate) simply gets no prefix.
        """
        if (
            not self.read_top_line
            or self.bangla is None
            or not self.bangla.available
            or self.bangla_mode == "off"
            or region is None
            or region.size == 0
        ):
            return None

        img_h, img_w = region.shape[:2]
        x1, y1, x2, y2 = plate_box
        width, height = x2 - x1, y2 - y1
        if width < 20 or height < 8:
            return None

        # Window holding the whole two-line plate, not just the number line.
        wx1 = max(0, int(x1 - 0.10 * width))
        wx2 = min(img_w, int(x2 + 0.10 * width))
        wy1 = max(0, int(y1 - 1.05 * height))
        wy2 = min(img_h, int(y2 + 0.05 * height))
        window = region[wy1:wy2, wx1:wx2]
        if window.size == 0:
            return None

        groups = _group_by_baseline(self.bangla.lines(window, psm=11))
        # Lines are ordered by vertical position, never by the order the
        # segmenter happened to return them in.
        groups.sort(key=lambda g: min(item.box[1] for item in g))
        if self.debug_lines:
            logger.info(
                "plate lines | strip region %dx%d, %d group(s) top-to-bottom: %s",
                window.shape[1],
                window.shape[0],
                len(groups),
                " | ".join(
                    f"y{min(i.box[1] for i in g)}-{max(i.box[3] for i in g)} "
                    f"{' '.join(i.text for i in g)!r}"
                    for g in groups
                ),
            )

        # Anchor on the digit glyphs rather than on the segmented group. When
        # the plate box clips a plate, sparse segmentation merges both printed
        # lines into one tall group; the group's top then sits at the header,
        # and the band above it is empty, which is how a two-line plate ended
        # up with only its number read.
        number = self._number_line(groups)
        if number is None:
            # No Bangla digit was segmented at all (Tesseract read the number
            # as Latin, or saw nothing at this scale). The number line was
            # still read, so anchor just below the top of the plate box and
            # look for the header anyway - abandoning it here was the silent
            # top-line drop.
            number_top = max(
                0, min(window.shape[0] - 1, y1 - wy1 + int(0.25 * height))
            )
            number_bottom = max(
                number_top + 1, min(window.shape[0], y2 - wy1)
            )
            if self.debug_lines:
                logger.info(
                    "plate lines | no segmented digit; anchoring number line "
                    "at y%d-%d of the plate box",
                    number_top,
                    number_bottom,
                )
            number = (number_top, number_bottom)
        number_top, number_bottom = number
        number_height = max(1, number_bottom - number_top)

        def group_box(group) -> Box:
            return (
                min(item.box[0] for item in group),
                min(item.box[1] for item in group),
                max(item.box[2] for item in group),
                max(item.box[3] for item in group),
            )

        def group_text(group) -> str:
            return " ".join(item.text for item in group)

        # The header is the nearest Bengali group above the number line, one
        # line pitch away.
        candidate = None
        for group in groups:
            gx1, gy1, gx2, gy2 = group_box(group)
            if gy2 >= number_top:
                continue
            text = group_text(group)
            if _bengali_letters(text) < 2 or bengali_digits(text) > 1:
                continue
            if number_top - gy2 > 0.8 * number_height:
                continue
            if candidate is None or gy2 > candidate[3]:
                candidate = (gx1, gy1, gx2, gy2)

        sx1 = max(0, int(x1 - wx1 + 0.02 * width))
        sx2 = min(window.shape[1], int(x2 - wx1 - 0.02 * width))
        if sx2 - sx1 < 20:
            return None

        if candidate is not None:
            line_top, line_bottom = candidate[1], candidate[3]
            line_height = max(1, line_bottom - line_top)
            # Tesseract's box hugs the glyphs; the strip needs room for the
            # Bangla matras above and the baseline below, but must stop above
            # the number line - digits inside the strip wreck the read. The
            # 18% headroom above is deliberate: on plates/ a 28% headroom (or
            # a taller search window) pulled in enough surrounding ink to
            # change the header the lexicon picked (চট্টগ্রাম-গ -> মাগুরা-ল,
            # and ঢাকা মেট্রো-এ -> nothing), so the padding is measured, not
            # guessed.
            sy1 = max(0, int(line_top - 0.18 * line_height))
            sy2 = int(line_bottom + 0.15 * line_height)
            if number_top > line_top:
                sy2 = min(sy2, number_top + int(0.10 * line_height))
            sy2 = min(window.shape[0], max(sy2, line_bottom))
            if sy2 - sy1 >= 6:
                reading = self._read_header(window[sy1:sy2, sx1:sx2])
                if reading:
                    return reading

        # Sparse segmentation saw no header: scan the bands directly above the
        # number line. Their heights are multiples of the number line's own
        # height, so the scan follows the plate's scale instead of a constant
        # fitted to one photograph, and only a reading that snaps to a real
        # BRTA header is accepted - letter soup from the plate frame or the car
        # body never becomes a prefix.
        if number_height < 16:
            # Below ~16 px the header glyphs are a few pixels tall; no
            # segmentation mode can decode them, so skip the scan.
            return None
        gap = max(2, int(round(0.05 * number_height)))
        band_y2 = number_top - gap
        for fraction in (1.25, 1.0, 1.6, 0.75):
            band_y1 = max(0, band_y2 - int(round(fraction * number_height)))
            if band_y2 - band_y1 < 6:
                continue
            # No separate region gate here: canonical_header() already has
            # to snap the reading to a registered BRTA header, which is a
            # stricter test than a fuzzy region match.
            reading = self._read_header(
                window[band_y1:band_y2, sx1:sx2], psms=(11,)
            )
            if reading:
                return reading
        # Ungated readings are rarer than layout quirks: one block-mode retry
        # on the mid band, which still has to name a BRTA region to survive.
        band_y1 = max(0, band_y2 - int(round(1.25 * number_height)))
        if band_y2 - band_y1 >= 6:
            return self._read_header(
                window[band_y1:band_y2, sx1:sx2], psms=(6, 13)
            )
        return None

    @staticmethod
    def _number_line(groups) -> Optional[Tuple[int, int]]:
        """Top and bottom of the lowest segmented line carrying Bangla digits."""
        items = [
            item
            for group in groups
            for item in group
            if bengali_digits(item.text) >= 1
        ]
        if not items:
            return None
        clusters = _group_by_baseline(items)
        clusters.sort(key=lambda c: min(item.box[1] for item in c))
        line = clusters[-1]
        return (
            min(item.box[1] for item in line),
            max(item.box[3] for item in line),
        )

    def _read_header(
        self,
        strip: np.ndarray,
        psms: Tuple[int, ...] = (6, 11, 13),
    ) -> Optional[HeaderRead]:
        """Best Bengali reading of one header strip across layout modes.

        The trained recogniser reads the strip first, with its decode limited
        to the header spellings BRTA prints (district, ``মেট্রো``, series
        letter). That is measured to be much better than a free CTC decode of
        the same strip, but only while the model is sure: on a strip that is
        really the plate frame or the car body its posterior collapses, and
        Tesseract gets the strip instead, exactly as before.
        """
        if strip is None or strip.size == 0:
            return None
        lexicon = self._header_lexicon()
        if lexicon is not None:
            reading = lexicon.decode(self.rec_model.log_probs(strip))
            if reading is not None and reading[1] >= self.header_min_confidence:
                return HeaderRead(reading[0], float(reading[1]), "ctc+lexicon")
        best = None
        for psm in psms:
            reading = self.bangla.recognize(strip, psm=psm)
            if reading is None:
                continue
            text = _clean(_drop_latin_noise(reading[0]))
            if bengali_ratio(text) < 0.5 or _bengali_letters(text) < 2:
                continue
            if bengali_digits(text) > 1:
                continue
            # Snap the reading to what BRTA prints: this repairs a misread
            # city (ঢোকা -> ঢাকা, চ্টগ্রামগ -> চট্টগ্রাম-গ), restores the lost
            # hyphen, and refuses a header that is too far off or too
            # ambiguous to be a real one.
            snapped = postprocess_top_line(text)
            if not snapped.is_valid_brta:
                continue
            text = snapped.clean_text
            score = (_bengali_letters(text), reading[1])
            if best is None or score > best[0]:
                best = (score, text, float(reading[1]), f"tesseract-psm{psm}")
        if best is None:
            return None
        return HeaderRead(best[1], best[2], best[3])

    def _header_lexicon(self) -> Optional[HeaderLexicon]:
        """Header vocabulary for the loaded recogniser, built once."""
        if self._lexicon_ready:
            return self._lexicon
        self._lexicon_ready = True
        if not self.header_lexicon or self.rec_model is None:
            return None
        if not getattr(self.rec_model, "available", False):
            return None
        charset = getattr(self.rec_model, "charset", None)
        if not charset:
            return None
        self._lexicon = HeaderLexicon(charset)
        logger.info("Header lexicon: %d plate spellings", len(self._lexicon))
        return self._lexicon

    def _plate_lines(
        self,
        region: np.ndarray,
        box: Box,
        text: str,
        confidence: float,
        script: str,
    ) -> PlateLines:
        """Split a reading into header and number, reading a lost header.

        The recogniser reads whatever the detected box covers: a whole-plate
        box already yields both lines in one string, while a text-line box
        yields only the number - and that is when the header strip above it is
        read separately. A header that cannot be read is reported in
        ``low_confidence_lines`` and never invented; only a configured
        ``missing_top_line`` placeholder is printed in its place.
        """
        header, number = _split_lines(text)
        # Re-print the dash from the digits when they agree with DD-DDDD, and
        # leave anything else exactly as read.
        number = with_number_form(number)
        if self.debug_lines:
            logger.info(
                "plate lines | script=%s conf=%.3f | bottom=%r | top=%r",
                script,
                confidence,
                number or text,
                header,
            )
        if header and number:
            return PlateLines(top_text=header, bottom_text=number)
        if header or not number:
            # A single unnamed line: keep it whole instead of duplicating it.
            return PlateLines(bottom_text=text)
        latin_letters = any(
            char.isalpha() and ord(char) < 128 for char in text
        )
        if latin_letters and _bengali_letters(text) == 0:
            # A Latin plate has no Bangla header line above it, so nothing is
            # missing and nothing is flagged.
            return PlateLines(bottom_text=number)
        if not self.read_top_line:
            return PlateLines(bottom_text=number)

        reading = self.top_line(region, box)
        if reading is None or not reading.text:
            if self.debug_lines:
                logger.info("plate lines | top line not read - flagged")
            return PlateLines(
                bottom_text=number, low_confidence_lines=("top",)
            )
        low = () if reading.confidence >= self.top_min_confidence else ("top",)
        if self.debug_lines:
            logger.info(
                "plate lines | top=%r (%s %.3f)%s",
                reading.text,
                reading.source,
                reading.confidence,
                " - flagged" if low else "",
            )
        return PlateLines(
            top_text=reading.text,
            bottom_text=number,
            low_confidence_lines=low,
        )

    def read_region(self, crop: np.ndarray) -> Optional[PlateText]:
        """Fallback when no plate box was found inside a region.

        The PP-OCR detector is trained mostly on Latin/CJK text and often
        misses Bangla script entirely, so the whole region is handed to
        Tesseract with block segmentation (psm 6). Only a reading that really
        contains Bengali characters is accepted; anything else is discarded so
        English-only images keep reporting "no plate" instead of garbage.
        """
        if self.bangla is None or not self.bangla.available:
            return None
        if self.bangla_mode == "off" or crop is None or crop.size == 0:
            return None

        lines = self.bangla.lines(crop, psm=6)
        bengali_lines = [l for l in lines if bengali_ratio(l.text) >= 0.35]
        if not bengali_lines:
            return None

        # Tesseract often splits one plate into a word group plus a digit
        # group ("ঢাকা মেট্রো" + "০১৮৯"). Join same-baseline neighbours so the
        # whole plate is reported as one reading.
        # The plate's digit line is the informative one: a stylized top line
        # ("ঢাকা মেট্রো-গ") or image border noise can outscore it on raw
        # confidence while carrying no digits at all.
        anchor = max(
            bengali_lines,
            key=lambda l: (bengali_digits(l.text), l.confidence),
        )
        group = [anchor]
        for line in bengali_lines:
            if line is anchor:
                continue
            if _vertical_overlap(line.box, anchor.box) < 0.5:
                continue
            height = max(1, anchor.box[3] - anchor.box[1])
            if _horizontal_gap(line.box, anchor.box) <= 1.6 * height:
                group.append(line)
        group.sort(key=lambda l: l.box[0])

        text = _clean(_drop_latin_noise(" ".join(l.text for l in group)))
        weights = [max(1, len(l.text)) for l in group]
        confidence = sum(
            l.confidence * wt for l, wt in zip(group, weights)
        ) / sum(weights)
        box = (
            min(l.box[0] for l in group),
            min(l.box[1] for l in group),
            max(l.box[2] for l in group),
            max(l.box[3] for l in group),
        )
        if not text:
            return None
        # The digit / alnum / shape gates below reject hallucinations; the
        # confidence floor only has to keep obvious noise out, and Tesseract
        # scores genuine small plates around 0.45-0.55.
        if confidence < max(self.bangla.min_confidence, 0.45):
            return None
        if bengali_ratio(text) < 0.5:
            return None
        # A registration plate always carries digits; Tesseract hallucinations
        # on ordinary scenes are short letter soup with none.
        if bengali_digits(text) < 2 or len(
            [c for c in text if c.isalnum()]
        ) < 4:
            return None

        # The same plate-shape rules as the detector path: a real plate is a
        # wide, short line. Scattered Tesseract hallucinations on ordinary
        # scenes do not form one.
        h, w = crop.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bh < 6 or bw < 20:
            return None
        aspect = bw / max(bh, 1)
        if not (1.4 <= aspect <= 12.0):
            return None
        if bw < 0.12 * w:
            return None
        lines = self._plate_lines(crop, box, text, confidence, "bangla")
        return PlateText(
            text=lines.full_text(self.missing_top_line),
            confidence=confidence,
            script="bangla",
            box=box,
            top_text=lines.top_text,
            bottom_text=lines.bottom_text,
            low_confidence_lines=lines.low_confidence_lines,
        )
