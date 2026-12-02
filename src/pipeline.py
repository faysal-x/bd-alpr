"""The analysis pipeline, built once and shared by the CLI and the web app.

``main.py`` used to construct every stage inline, which meant a second caller
(the upload app) either duplicated that wiring or drifted from it. The stages
now live here; both entry points call :func:`build_components` and
:func:`analyze_frame`, so a run from the terminal and a run from the browser
produce the same reading.

Nothing about the stages themselves changed - same models, same thresholds,
same order of fallbacks as ``main.py`` had.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.processing.bangla_recognizer import BanglaRecognizer
from src.processing.car_detector import CarDetector
from src.processing.detector import TextDetector
from src.processing.enhancer import Enhancer
from src.processing.plate_locator import PlateLocator, find_plates
from src.processing.plate_reader import PlateReader
from src.processing.plate_recognizer import PlateRecognizerONNX
from src.processing.recognizer import TextRecognizer
from src.utils.debug_sheet import draw_detections
from src.utils.image_ops import crop_with_padding


@dataclass
class Components:
    """Every stage one analysis needs, built once and reused per image."""

    detector: TextDetector
    car_detector: Optional[CarDetector]
    plate_locator: PlateLocator
    reader: PlateReader
    enhancer: Enhancer
    max_cars: int
    plate_padding: float
    device: str
    engine_label: str


def build_components(
    config: dict,
    engine: Optional[str] = None,
    car_detection: bool = True,
) -> Components:
    """Build the stages from ``config`` (the same wiring ``main.py`` used)."""
    if engine is None:
        engine = config.get("engine")
    if engine == "paddle":
        engine = None
    device = "gpu" if config.get("use_gpu", False) else "cpu"

    detector = TextDetector(
        lang=config["detection"].get("lang", "en"),
        device=device,
        det_score_thresh=config["detection"].get("det_score_thresh", 0.5),
        limit_side_len=config["detection"].get("limit_side_len", 960),
        det_box_thresh=config["detection"].get("det_box_thresh", 0.5),
        unclip_ratio=config["detection"].get("unclip_ratio", 1.5),
        upscale=config["detection"].get("upscale", 1.0),
        enable_mkldnn=config.get("use_mkldnn", False),
        model_name=config["detection"].get("model_name", "PP-OCRv5_mobile_det"),
        engine=engine,
    )

    enhancer = Enhancer(
        sr_model_path=config["enhancement"].get(
            "sr_model_path", "models/super_res/FSRCNN_x3.pb"
        ),
        sr_scale=config["enhancement"].get("sr_scale", 3),
        low_res_height_threshold=config["enhancement"].get(
            "low_res_height_threshold", 48
        ),
        clahe_clip_limit=config["enhancement"].get("clahe_clip_limit", 2.0),
        clahe_tile_grid_size=tuple(
            config["enhancement"].get("clahe_tile_grid_size", (8, 8))
        ),
        unsharp_sigma=config["enhancement"].get("unsharp_sigma", 1.0),
        unsharp_amount=config["enhancement"].get("unsharp_amount", 1.5),
    )

    recognizer = TextRecognizer(
        lang=config["recognition"].get("lang", "en"),
        device=device,
        confidence_threshold=config["recognition"].get(
            "confidence_threshold", 0.75
        ),
        enable_mkldnn=config.get("use_mkldnn", False),
        model_name=config["recognition"].get(
            "model_name", "PP-OCRv5_mobile_rec"
        ),
        engine=engine,
    )
    try_variants = config["recognition"].get("try_multiple_variants", True)

    # Vehicle detection + plate localisation
    car_cfg = config.get("car_detection", {})
    plate_cfg = config.get("plate", {})
    car_detector = None
    if car_cfg.get("enabled", True) and car_detection:
        car_detector = CarDetector(
            model_path=car_cfg.get("model_path", "models/car_det/yolo11n.onnx"),
            input_size=car_cfg.get("input_size", 640),
            conf_threshold=car_cfg.get("conf_threshold", 0.25),
            iou_threshold=car_cfg.get("iou_threshold", 0.45),
            classes=car_cfg.get("classes", [2, 3, 5, 7]),
        )
    plate_locator = PlateLocator(
        detector,
        upscale=plate_cfg.get("upscale", 2.0),
        min_aspect=plate_cfg.get("min_aspect", 1.8),
        max_aspect=plate_cfg.get("max_aspect", 8.0),
        min_height=plate_cfg.get("min_height", 8),
        min_width_ratio=plate_cfg.get("min_width_ratio", 0.12),
        max_height_ratio=plate_cfg.get("max_height_ratio", 0.45),
        # Trained plate detector; PP-OCR text boxes when the file is absent.
        model_path=plate_cfg.get("model_path", "models/plate_det/plate_det.onnx"),
        model_input_size=plate_cfg.get("model_input_size", 768),
        model_conf=plate_cfg.get("model_conf", 0.25),
        model_iou=plate_cfg.get("model_iou", 0.45),
        second_look_below=plate_cfg.get("second_look_below", 0.6),
    )
    max_cars = int(car_cfg.get("max_cars", 5))
    plate_padding = float(plate_cfg.get("padding", 0.03))

    # Bangla recognition (PaddleOCR has no Bengali model; Tesseract is local)
    bangla_cfg = config.get("bangla", {})
    bangla_recognizer = None
    if bangla_cfg.get("enabled", True):
        bangla_recognizer = BanglaRecognizer(
            binary=bangla_cfg.get("binary", "vendor/tess/usr/bin/tesseract"),
            tessdata=bangla_cfg.get(
                "tessdata", "vendor/tess/usr/share/tesseract/tessdata"
            ),
            lib_dir=bangla_cfg.get("lib_dir", "vendor/tess/usr/lib64"),
            lang=bangla_cfg.get("lang", "ben+eng"),
            psm=bangla_cfg.get("psm", 7),
            upscale_height=bangla_cfg.get("upscale_height", 128),
            max_side=bangla_cfg.get("max_side", 1600),
            binarize=bangla_cfg.get("binarize", True),
            min_confidence=bangla_cfg.get("min_confidence", 0.15),
        )

    # Trained Bangla line recognizer; Tesseract stays the fallback.
    rec_cfg = config.get("plate_rec", {})
    plate_recognizer = None
    if rec_cfg.get("enabled", True):
        plate_recognizer = PlateRecognizerONNX(
            model_path=rec_cfg.get("model_path", "models/plate_rec/plate_rec.onnx"),
            charset_path=rec_cfg.get(
                "charset_path", "models/plate_rec/charset.txt"
            ),
            input_height=rec_cfg.get("input_height", 32),
            max_width=rec_cfg.get("max_width", 320),
            min_confidence=rec_cfg.get("min_confidence", 0.0),
        )

    reader = PlateReader(
        enhancer=enhancer,
        recognizer=recognizer,
        bangla=bangla_recognizer,
        try_variants=try_variants,
        padding=plate_padding,
        bangla_mode=bangla_cfg.get("mode", "always"),
        auto_below=bangla_cfg.get("auto_below", 0.85),
        top_line=bangla_cfg.get("top_line", True),
        rec_model=plate_recognizer,
        header_lexicon=rec_cfg.get("header_lexicon", True),
        header_min_confidence=rec_cfg.get("header_min_confidence", 0.85),
        top_min_confidence=bangla_cfg.get("top_min_confidence", 0.45),
        missing_top_line=bangla_cfg.get("missing_top_line", ""),
        debug_lines=bangla_cfg.get("debug_lines", False),
        # Whole-plate path (rectify, enhance once, split the printed rows).
        # Off by default: the line models read tight single-line strips
        # better; see plate.whole_plate_crop in config/settings.yaml.
        whole_crop=plate_cfg.get("whole_plate_crop", False),
        whole_crop_height=int(plate_cfg.get("whole_crop_target_height", 96)),
    )

    engine_label = str(
        getattr(recognizer, "active_engine", None) or engine or "paddle"
    )
    return Components(
        detector=detector,
        car_detector=car_detector,
        plate_locator=plate_locator,
        reader=reader,
        enhancer=enhancer,
        max_cars=max_cars,
        plate_padding=plate_padding,
        device=device,
        engine_label=engine_label,
    )


def analyze_frame(
    frame: np.ndarray,
    components: Components,
    roi: Optional[tuple] = None,
) -> dict:
    """Read every plate in one frame and capture the stages for display.

    Returns a dict with ``readings``, ``vehicles``, ``work`` (the cropped
    frame), ``overlay`` (frame with boxes), ``plate_crop`` and ``enhanced``
    (the crop the OCR actually saw), and ``elapsed_ms``.
    """
    started = time.perf_counter()

    work = frame
    if roi is not None:
        rx, ry, rw, rh = roi
        work = frame[ry : ry + rh, rx : rx + rw].copy()

    readings, vehicles = find_plates(
        work,
        components.car_detector,
        components.plate_locator,
        read=components.reader.read,
        max_cars=components.max_cars,
        read_region=components.reader.read_region,
        read_whole=components.reader.read_whole,
        read_header=components.reader.read_header_row,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    plate_crop = enhanced = None
    if readings:
        best = max(readings, key=lambda reading: reading.confidence)
        plate_crop = crop_with_padding(
            work, best.plate_box, padding=components.plate_padding
        )
        if plate_crop.size:
            try:
                enhanced = components.reader.enhancer.enhance(plate_crop)
            except Exception:  # noqa: BLE001 - the sheet can show the raw crop
                enhanced = None

    return {
        "work": work,
        "readings": readings,
        "vehicles": vehicles,
        "plate_crop": plate_crop,
        "enhanced": enhanced,
        "overlay": draw_detections(work, readings, vehicles),
        "elapsed_ms": elapsed_ms,
    }
