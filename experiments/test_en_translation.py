"""Standalone demo for the experimental Bangla -> English plate translator.

This file is not imported by the pipeline and is not part of production
output. Run it directly to compare translations side by side::

    python -m experiments.test_en_translation
    python -m experiments.test_en_translation --text "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"
    python -m experiments.test_en_translation --json

To revert the experiment, delete this folder and
``src/processing/plate_en_translator.py`` (plus ``tests/test_en_translator.py``).
"""
import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.processing.plate_en_translator import translate_plate  # noqa: E402

# (label, recognised Bangla text) - the shapes the pipeline actually emits.
SAMPLES = [
    ("full, metro", "ঢাকা মেট্রো-ঘ ১২-৩৫৭৬"),
    ("full, district", "চট্টগ্রাম-গ ১১-০০৪২"),
    ("short printed form", "চট্ট মেট্রো-এ ১৮-১১৪৫"),
    ("number only", "১২-১২১২"),
    ("header only", "ঢাকা মেট্রো-ঘ"),
    ("number first", "১২-৩৫৭৬ ঢাকা মেট্রো-ঘ"),
    ("fused (no space)", "ঢাকা মেট্রো-ঘ১২-৩৫৭৬"),
    ("space around dash", "খুলনা-ক ১২ - ৩৫৭৬"),
    ("unknown district", "অজানা-ঘ ১২-৩৫৭৬"),
    ("Latin plate", "TN13U4800"),
    ("empty", ""),
]

HEADERS = ("bangla_raw", "bangla_clean", "english_text", "unmapped_tokens")


def _row(text):
    result = translate_plate(text)
    return (
        result.bangla_raw,
        result.bangla_clean,
        result.english_text,
        ",".join(result.unmapped_tokens),
    )


def _print_table(rows):
    widths = [
        max(len(HEADERS[i]), *(len(row[i]) for row in rows)) for i in range(4)
    ]
    line = "  ".join(h.ljust(w) for h, w in zip(HEADERS, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate recognised Bangla BRTA plate text to English."
    )
    parser.add_argument(
        "--text",
        action="append",
        default=None,
        help="Translate this reading instead of the built-in samples (repeatable)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print results as JSON"
    )
    args = parser.parse_args()

    texts = args.text if args.text else [text for _, text in SAMPLES]
    if args.json:
        print(
            json.dumps(
                [
                    dict(zip(HEADERS, _row(text)), label=label)
                    for label, text in (
                        list(zip([label for label, _ in SAMPLES], texts))
                        if not args.text
                        else [(None, text) for text in texts]
                    )
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    for label, text in (
        SAMPLES if not args.text else [(None, text) for text in texts]
    ):
        if label:
            print(f"\n## {label}")
    rows = [_row(text) for text in texts]
    print()
    _print_table(rows)


if __name__ == "__main__":
    main()
