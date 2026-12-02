"""
Closed-vocabulary reading of the two lines a BRTA plate prints.

The recogniser is a CTC network that emits a character per frame, so on its own
it will print ``ঢোকা মেট্রো-গ`` or ``চ্টগ্রামগ`` for a header: nothing in a
character model knows which strings a plate can carry. A header is not free
text though - it is a district, an optional ``মেট্রো`` and a series letter - and
a number line is two digits, a dash and four digits. Both are known before the
photo is taken, so the knowledge belongs in the decode, where every candidate
spelling is scored against the network's frame probabilities, rather than in a
repair after it has already printed something else.

Measured on the 283 held-out header strips in ``Datasets/text_rec``: greedy CTC
scores CER 28.2% / exact 31.8%; the same network restricted to the forms below
scores CER 22.5% / exact 46.6%. Restricting the number line to digits changes
nothing (CER 3.12% both ways), because 88-92% of number strips already decode
well-formed - so the number side is a formatter and a shape check, not a
re-read.
"""
import logging
from collections import Counter
from typing import Optional, Sequence, Tuple

import numpy as np

from src.processing.brta_regions import (
    PRINT_DISTRICTS,
    REGIONS,
    SERIES_LETTERS,
)

logger = logging.getLogger(__name__)

NUMBER_DIGITS = "০১২৩৪৫৬৭৮৯"
NEGATIVE = np.float32(-1e30)


def compact(text: str) -> str:
    """Header text reduced to its Bengali characters, spacing and noise gone.

    CTC sees no spaces, so ``ঢাকা মেট্রো-এ`` and ``ঢাকামেট্রোএ`` are the same
    eight frames; comparing on the compact form is what makes the vocabulary
    score comparable across spellings.
    """
    return "".join(
        char for char in (text or "") if 0x0980 <= ord(char) <= 0x09FF
    )


def header_forms() -> Tuple[str, ...]:
    """Every header spelling BRTA can print."""
    forms = []
    for district in REGIONS + PRINT_DISTRICTS:
        for letter in SERIES_LETTERS:
            forms.append(f"{district} মেট্রো-{letter}")
            forms.append(f"{district}-{letter}")
        forms.append(f"{district} মেট্রো")
        forms.append(district)
    # dict keeps the first occurrence, so the metro spelling stays preferred.
    return tuple(dict.fromkeys(forms))


def canonical_number(text: str) -> Optional[str]:
    """The plate number in ``DD-DDDD`` form, or None if it is not six digits.

    BRTA prints the number line as two digits, a dash and four digits. A read
    of that line carries its digits reliably and its dash unreliably (it is one
    thin glyph and is often lost, doubled or turned into a space), so the
    digits are what the shape is checked against and the dash is re-printed
    from them. Anything that is not six digits stays untouched rather than
    being cut down to fit - some plates in the wild have shorter numbers, and a
    reading that is merely unusual is not the same as a reading that is wrong.
    """
    digits = "".join(char for char in (text or "") if char in NUMBER_DIGITS)
    if len(digits) != 6:
        return None
    return f"{digits[:2]}-{digits[2:]}"


def with_number_form(text: str) -> str:
    """Re-spell the trailing number group as ``DD-DDDD`` when it has six digits.

    The header is left exactly as read: only the number line has a fixed shape,
    and only when the digits already agree with it.
    """
    tokens = (text or "").split()
    number_tokens = []
    while tokens and any(char in NUMBER_DIGITS for char in tokens[-1]):
        number_tokens.insert(0, tokens.pop())
    number = canonical_number(" ".join(number_tokens))
    if number is None:
        return text
    return " ".join(tokens + [number])


def greedy_decode(log_probs: np.ndarray, charset: Sequence[str]) -> str:
    """Unconstrained CTC collapse of the best class per frame."""
    best = log_probs.argmax(axis=1)
    chars = []
    previous = -1
    for index in best:
        index = int(index)
        if index != 0 and index != previous and index < len(charset):
            if charset[index]:
                chars.append(charset[index])
        previous = index
    return "".join(chars)


class _CtcSequences:
    """CTC forward algorithm for a small set of fixed spellings.

    Every spelling becomes the usual ``blank char blank char ... blank`` ladder
    and the recursion over the frames is done for the whole batch at once, so a
    vocabulary of tens of spellings costs one vectorised pass per frame.
    """

    def __init__(self, sequences: Sequence[Sequence[int]]) -> None:
        self.sequences = tuple(tuple(int(cls) for cls in seq) for seq in sequences)
        self.width = max((len(seq) for seq in self.sequences), default=0)
        states = 2 * self.width + 1
        self._ext = np.zeros((len(self.sequences), states), dtype=np.int64)
        self._valid = np.zeros((len(self.sequences), states), dtype=bool)
        self._valid[:, 0] = True
        for row, sequence in enumerate(self.sequences):
            for position, cls in enumerate(sequence):
                self._ext[row, 2 * position + 1] = cls
                self._valid[row, 2 * position + 1] = True
                self._valid[row, 2 * position + 2] = True
        # A blank may be skipped (staying on the same character) only when the
        # neighbouring characters differ; CTC collapses repeats otherwise.
        self._same = np.zeros_like(self._valid)
        self._same[:, 2:] = (
            (self._ext[:, 2:] != 0)
            & (self._ext[:, 2:] != self._ext[:, :-2])
            & self._valid[:, 2:]
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def scores(self, log_probs: np.ndarray) -> np.ndarray:
        """CTC log-probability of every spelling, vectorised over the batch."""
        alpha = np.full(self._ext.shape, NEGATIVE, dtype=np.float32)
        alpha[:, 0] = log_probs[0, self._ext[:, 0]]
        if alpha.shape[1] > 1:
            alpha[:, 1] = np.where(
                self._valid[:, 1], log_probs[0, self._ext[:, 1]], NEGATIVE
            )
        for timestep in range(1, log_probs.shape[0]):
            step = alpha.copy()
            step[:, 1:] = np.logaddexp(step[:, 1:], alpha[:, :-1])
            step[:, 2:] = np.where(
                self._same[:, 2:],
                np.logaddexp(step[:, 2:], alpha[:, :-2]),
                step[:, 2:],
            )
            step += log_probs[timestep, self._ext]
            step[~self._valid] = NEGATIVE
            alpha = step
        # Padding states stay at negative infinity, so the max over a row is the
        # score of that spelling ending on its own last (character or blank)
        # state.
        return alpha.max(axis=1)


class HeaderLexicon:
    """CTC decoder restricted to the header spellings BRTA prints.

    Comparing the unconstrained read to the whole vocabulary keeps the work
    small: only spellings built from roughly the same glyphs as the free read
    are scored with the forward algorithm, and a strip that resembles no plate
    header at all is rejected so the caller can fall back to its other reader.
    That keeps the constraint from forcing a district name onto a plate frame
    or a car body.
    """

    def __init__(
        self,
        charset: Sequence[str],
        forms: Optional[Sequence[str]] = None,
        shortlist: int = 48,
        cutoff: float = 0.45,
    ) -> None:
        self.charset = list(charset)
        self.shortlist = int(shortlist)
        self.cutoff = float(cutoff)
        index: dict = {
            char: position
            for position, char in enumerate(self.charset)
            if char and position != 0
        }
        wanted = header_forms() if forms is None else tuple(forms)

        self.forms: Tuple[str, ...] = ()
        self._keys: Tuple[str, ...] = ()
        self._matrix: Optional[_CtcSequences] = None
        kept, sequences = [], []
        for form in wanted:
            sequence = [index.get(char) for char in compact(form)]
            if not sequence or any(cls is None for cls in sequence):
                # A glyph the model cannot print (``ঔ`` is missing from the
                # trained charset) makes the spelling unreachable; scoring it
                # would only waste a slot and can never win.
                continue
            kept.append(form)
            sequences.append(sequence)
        if kept:
            self.forms = tuple(kept)
            self._keys = tuple(compact(form) for form in kept)
            self._matrix = _CtcSequences(sequences)
            # Glyph counts make a shortlist pass cheap: a spelling that shares
            # almost no glyphs with the free read can never be the answer, so it
            # does not need the forward algorithm at all.
            self._counts = tuple(Counter(key) for key in self._keys)

    def __len__(self) -> int:
        return len(self.forms)

    def decode(
        self, log_probs: Optional[np.ndarray]
    ) -> Optional[Tuple[str, float]]:
        """Best header spelling and its confidence, or None to reject the strip.

        The confidence is the softmax mass of that spelling among the scorables,
        so two spellings the frames support equally score near one half however
        sure the network is of each individual glyph, and a strip that no plate
        header explains is rejected outright rather than snapped to the least
        unlikely one.
        """
        if not self.forms or self._matrix is None or log_probs is None:
            return None
        scores_in = np.asarray(log_probs, dtype=np.float32)
        if scores_in.ndim != 2 or scores_in.shape[0] == 0:
            return None
        if scores_in.shape[1] != len(self.charset):
            return None

        read = compact(greedy_decode(scores_in, self.charset))
        if not read:
            return None
        forms, matrix = self._shortlist(read)
        if not forms or matrix is None:
            return None
        scores = matrix.scores(scores_in)
        best = int(scores.argmax())
        peak = float(scores[best])
        mass = float(np.exp(scores - peak).sum())
        if not np.isfinite(mass) or mass <= 0.0:
            return None
        return forms[best], 1.0 / mass

    def _shortlist(
        self, read: str
    ) -> Tuple[Tuple[str, ...], Optional[_CtcSequences]]:
        """Vocabulary spellings that share enough glyphs with the free read."""
        assert self._matrix is not None
        if len(self.forms) <= self.shortlist:
            return self.forms, self._matrix

        read_count = Counter(read)
        slack = max(2, int(round(self.cutoff * len(read))))
        scored = []
        for row, key in enumerate(self._keys):
            if abs(len(key) - len(read)) > slack:
                continue
            counts = self._counts[row]
            shared = sum(
                min(count, counts[glyph])
                for glyph, count in read_count.items()
                if glyph in counts
            )
            if not shared:
                continue
            ratio = shared / max(len(key), len(read))
            if ratio >= self.cutoff:
                scored.append((ratio, row))
        if not scored:
            return (), None
        scored.sort(reverse=True)
        rows = [row for _, row in scored[: self.shortlist]]
        sequences = [self._matrix.sequences[row] for row in rows]
        return (
            tuple(self.forms[row] for row in rows),
            _CtcSequences(sequences),
        )
