"""Tests for saving one scan's stages and reading."""

import json

import cv2
import numpy as np

from src.utils.plate_dump import save_reading_run, save_result_card

FRAME = np.full((40, 80, 3), 200, dtype=np.uint8)
RECORD = {
    "file": "g.jpg",
    "plate": "ঢাকা মেট্রো-এ ১৭-৬৭৬১",
    "confidence": 0.821,
    "script": "bangla",
    "fields": {
        "header": "ঢাকা মেট্রো-এ",
        "district": "ঢাকা",
        "series": "এ",
        "number": "১৭-৬৭৬১",
    },
    "timings": {"analysis_ms": 812.5},
}


def test_a_scan_writes_every_stage_and_the_reading(tmp_path):
    folder = save_reading_run(
        tmp_path,
        "g.jpg",
        overlay=FRAME,
        plate_crop=FRAME,
        rectified=FRAME,
        ocr_input=FRAME,
        record=RECORD,
    )
    assert folder is not None
    assert folder.parent == tmp_path
    names = {path.name for path in folder.iterdir()}
    assert {
        "01-frame.jpg",
        "02-plate-crop.png",
        "03-whole-plate.png",
        "04-ocr-input.png",
        "reading.json",
        "reading.txt",
    } <= names


def test_the_reading_json_keeps_the_bengali_text_and_the_folder(tmp_path):
    folder = save_reading_run(tmp_path, "g.jpg", plate_crop=FRAME, record=RECORD)
    saved = json.loads((folder / "reading.json").read_text(encoding="utf-8"))
    assert saved["plate"] == "ঢাকা মেট্রো-এ ১৭-৬৭৬১"
    assert saved["fields"]["series"] == "এ"
    assert saved["saved_to"] == str(folder)
    assert saved["stages"] == ["02-plate-crop.png"]


def test_the_summary_is_readable(tmp_path):
    folder = save_reading_run(tmp_path, "g.jpg", record=RECORD)
    summary = (folder / "reading.txt").read_text(encoding="utf-8")
    assert "ঢাকা মেট্রো-এ ১৭-৬৭৬১" in summary
    assert "17-6761" not in summary  # Bengali digits stay Bengali
    assert "Number" in summary and "Confidence" in summary


def test_missing_stages_are_skipped_not_faked(tmp_path):
    folder = save_reading_run(
        tmp_path,
        "empty.jpg",
        overlay=None,
        plate_crop=np.empty((0, 0, 3), np.uint8),
        record={"plate": ""},
    )
    assert folder is not None
    assert not (folder / "01-frame.jpg").exists()
    assert not (folder / "02-plate-crop.png").exists()
    assert (folder / "reading.json").is_file()


def test_a_scan_can_be_saved_as_just_the_result_card(tmp_path):
    """The web scan folder holds one file: the card, no stage screenshots."""
    folder = save_reading_run(tmp_path, "g.jpg", card=FRAME)
    assert folder is not None
    assert {path.name for path in folder.iterdir()} == {"result-card.jpg"}


def test_two_scans_of_the_same_file_get_their_own_folder(tmp_path):
    first = save_reading_run(tmp_path, "b.jpg", plate_crop=FRAME, record=RECORD)
    second = save_reading_run(tmp_path, "b.jpg", plate_crop=FRAME, record=RECORD)
    assert first != second
    assert first.is_dir() and second.is_dir()


def test_a_hostile_file_name_cannot_escape_the_folder(tmp_path):
    folder = save_reading_run(tmp_path, "../../etc/pass wd?.jpg", record=RECORD)
    assert folder.parent == tmp_path
    assert "/" not in folder.name
    assert "pass" in folder.name

def test_the_result_card_is_saved_as_a_jpg(tmp_path):
    """A scan also leaves behind the result card image, as a real JPEG."""
    folder = save_reading_run(
        tmp_path,
        "g.jpg",
        overlay=FRAME,
        plate_crop=FRAME,
        ocr_input=FRAME,
        card=np.full((60, 120, 3), 240, dtype=np.uint8),
        record=RECORD,
    )
    assert folder is not None
    card_path = folder / "result-card.jpg"
    assert card_path.is_file()
    assert card_path.stat().st_size > 0
    loaded = cv2.imread(str(card_path))
    assert loaded is not None and loaded.shape == (60, 120, 3)
    saved = json.loads((folder / "reading.json").read_text(encoding="utf-8"))
    assert "result-card.jpg" in saved["stages"]


def test_a_scan_without_a_card_does_not_fake_one(tmp_path):
    folder = save_reading_run(tmp_path, "g.jpg", plate_crop=FRAME, record=RECORD)
    assert folder is not None
    assert not (folder / "result-card.jpg").exists()


def test_a_web_scan_writes_the_card_straight_into_the_outputs_folder(tmp_path):
    """No per-scan folder: outputs/ holds the card and nothing else."""
    path = save_result_card(tmp_path, "b.jpg", FRAME)
    assert path is not None
    assert path.parent == tmp_path
    assert path.name == "b_result.jpg"
    assert [entry.name for entry in tmp_path.iterdir()] == ["b_result.jpg"]
    assert cv2.imread(str(path)) is not None


def test_a_second_scan_of_the_same_file_does_not_overwrite_the_first(tmp_path):
    first = save_result_card(tmp_path, "b.jpg", FRAME)
    second = save_result_card(tmp_path, "b.jpg", FRAME)
    assert first != second
    assert second.name == "b_result-2.jpg"
    assert sorted(entry.name for entry in tmp_path.iterdir()) == [
        "b_result-2.jpg",
        "b_result.jpg",
    ]


def test_an_empty_card_is_not_written(tmp_path):
    assert save_result_card(tmp_path, "b.jpg", np.empty((0, 0, 3), np.uint8)) is None
    assert list(tmp_path.iterdir()) == []
