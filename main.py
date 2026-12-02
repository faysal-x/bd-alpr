"""
Number-plate OCR over a folder of images.

Drop plate photos into ``plates/`` (or pass ``--input-dir``) and run::

    python main.py

Every image is read, the text lines are recognized, one row per image is
written to ``results/number_plates.csv`` with date and time, and a print-ready
result card is saved to ``outputs/<name>_result.jpg``.

A single image, a video file, an RTSP stream or a webcam still works via
``--source`` (the live mode logs to ``results/ocr_results.csv`` instead).
"""
import argparse
import logging
import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.capture.stream_reader import StreamReader
from src.processing.bangla_recognizer import BanglaRecognizer
from src.processing.car_detector import CarDetector
from src.processing.detector import TextDetector
from src.processing.plate_locator import PlateLocator, find_plates
from src.processing.plate_reader import PlateReader
from src.processing.plate_recognizer import PlateRecognizerONNX
from src.utils.image_ops import crop_with_padding
from src.processing.enhancer import Enhancer
from src.processing.recognizer import TextRecognizer
from src.tracking.temporal_voter import TemporalVoter
from src.pipeline import Components, analyze_frame, build_components
from src.utils.debug_sheet import write_sheet
from src.utils.result_card import card as render_card
from src.utils.result_card import write_card
from src.utils.result_logger import BatchCsvWriter, CsvResultLogger
from src.utils.visualizer import Visualizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def is_image_source(source: str) -> bool:
    return os.path.splitext(source)[1].lower() in IMAGE_EXTS


def list_images(folder: str) -> list:
    """Image files in a folder, sorted by name."""
    return sorted(
        name
        for name in os.listdir(folder)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTS
        and os.path.isfile(os.path.join(folder, name))
    )


def _vehicle_fields(vehicles) -> dict:
    """CSV fields describing the most prominent detected vehicle."""
    if not vehicles:
        return {}
    top = max(
        vehicles, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1])
    )
    return {
        "vehicle": top.label,
        "vehicle_confidence": top.score,
        "car_x1": top.box[0],
        "car_y1": top.box[1],
        "car_x2": top.box[2],
        "car_y2": top.box[3],
    }


def _sheet_meta(name: str, analysis: dict, components: Components) -> dict:
    """Caption data for the debug sheet: file, hardware, timing."""
    elapsed = f"{analysis['elapsed_ms']:.0f} ms"
    return {
        "file": name,
        "elapsed": elapsed,
        "meta": f"{components.device} · {components.engine_label} · {elapsed}",
    }


def run_batch(
    input_dir: str,
    output_dir: str,
    components: Components,
    save_images: bool,
    roi: Optional[tuple] = None,
    save_card: bool = False,
    outputs_dir: str = "outputs",
) -> int:
    """Read every image in ``input_dir``, one CSV row per plate."""
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    images = list_images(input_dir)
    if not images:
        logger.warning(
            "No images found in %s. Put your number-plate photos there and run again.",
            os.path.abspath(input_dir),
        )
        return 0

    csv_path = os.path.join(output_dir, "number_plates.csv")
    writer = BatchCsvWriter(csv_path)
    annotated_dir = os.path.join(output_dir, "annotated")
    debug_dir = os.path.join(output_dir, "debug")
    if save_images:
        os.makedirs(annotated_dir, exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)
    cards_dir = os.path.join(output_dir, "cards")
    if save_card:
        os.makedirs(cards_dir, exist_ok=True)

    logger.info("Processing %d image(s) from %s", len(images), os.path.abspath(input_dir))
    found = 0

    for name in images:
        frame = cv2.imread(os.path.join(input_dir, name), cv2.IMREAD_COLOR)
        if frame is None:
            logger.warning("Could not read %s - skipping", name)
            continue

        if roi is not None:
            rx, ry, rw, rh = roi
            work = frame[ry : ry + rh, rx : rx + rw].copy()
        else:
            work = frame

        analysis = analyze_frame(work, components)
        readings, vehicles = analysis["readings"], analysis["vehicles"]
        vehicle_count = len(vehicles)

        if readings:
            found += 1
            for reading in readings:
                px1, py1, px2, py2 = reading.plate_box
                cx1, cy1, cx2, cy2 = reading.vehicle_box
                writer.write(
                    file=name,
                    plate=reading.text,
                    full_text=reading.full_text,
                    top_text=reading.top_text,
                    bottom_text=reading.bottom_text,
                    has_top_line=reading.has_top_line,
                    low_confidence_lines="|".join(
                        reading.low_confidence_lines
                    ),
                    confidence=reading.confidence,
                    script=reading.script,
                    vehicle=reading.vehicle,
                    vehicle_confidence=reading.vehicle_confidence,
                    vehicles=vehicle_count,
                    plate_x1=px1,
                    plate_y1=py1,
                    plate_x2=px2,
                    plate_y2=py2,
                    car_x1=cx1,
                    car_y1=cy1,
                    car_x2=cx2,
                    car_y2=cy2,
                )
            summary = " | ".join(
                f"{r.text} ({r.confidence:.2f})" for r in readings
            )
        else:
            # Still record what was detected, so the row is not mostly blank.
            writer.write(
                file=name, vehicles=vehicle_count, **_vehicle_fields(vehicles)
            )
            summary = f"(no plate read, {vehicle_count} vehicle(s))"

        logger.info("%s -> %s", name, summary)

        # The debug sheet is the output of a plain run: frame with boxes,
        # plate crop, the crop the OCR saw, and the reading with its fields.
        write_sheet(
            os.path.join(debug_dir, f"{os.path.splitext(name)[0]}.png"),
            image=work,
            readings=readings,
            vehicles=vehicles,
            plate_crop=analysis["plate_crop"],
            enhanced=analysis["enhanced"],
            meta=_sheet_meta(name, analysis, components),
        )
        # The print-ready card: same design as the web page, no browser. Every
        # image gets one in outputs/, whether or not --save-card also asked for
        # the copy under <output-dir>/cards/.
        result_card = render_card(
            work,
            readings,
            vehicles,
            plate_crop=analysis["plate_crop"],
            enhanced=analysis["enhanced"],
            meta=_sheet_meta(name, analysis, components),
        )
        card_path = os.path.join(
            outputs_dir, f"{os.path.splitext(name)[0]}_result.jpg"
        )
        if cv2.imwrite(
            card_path, result_card, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        ):
            logger.info("Result card: %s", os.path.abspath(card_path))
        else:
            logger.error("Could not write the result card %s", card_path)
        if save_card:
            write_card(
                os.path.join(cards_dir, f"{os.path.splitext(name)[0]}.jpg"),
                image=work,
                readings=readings,
                vehicles=vehicles,
                plate_crop=analysis["plate_crop"],
                enhanced=analysis["enhanced"],
                meta=_sheet_meta(name, analysis, components),
            )

        if save_images:
            vis = work.copy()
            for reading in readings:
                cv2.rectangle(
                    vis, reading.vehicle_box[:2], reading.vehicle_box[2:],
                    (255, 120, 0), 2,
                )
                cv2.rectangle(
                    vis, reading.plate_box[:2], reading.plate_box[2:],
                    (0, 255, 0), 2,
                )
                cv2.putText(
                    vis,
                    f"{reading.text} {reading.confidence:.2f}",
                    (reading.plate_box[0], max(18, reading.plate_box[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
            cv2.imwrite(os.path.join(annotated_dir, name), vis)

    logger.info(
        "Done. %d/%d image(s) had readable text. CSV: %s",
        found,
        len(images),
        os.path.abspath(csv_path),
    )
    logger.info("Debug sheets: %s", os.path.abspath(debug_dir))
    logger.info("Result cards: %s", os.path.abspath(outputs_dir))
    if save_card:
        logger.info("Card copies: %s", os.path.abspath(cards_dir))
    if save_images:
        logger.info("Annotated images: %s", os.path.abspath(annotated_dir))
    return writer.rows_written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Number-plate OCR: reads a folder of images, writes a CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Folder with plate images (default: paths.input_dir, i.e. plates/)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Folder for number_plates.csv (default: paths.output_dir, i.e. results/)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Instead of the folder: single image, video file, webcam index or RTSP URL",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Process only this region (overrides config 'roi')",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default=None,
        choices=["paddle", "onnxruntime"],
        help="Inference engine (overrides config 'engine')",
    )
    parser.add_argument(
        "--no-car-detection",
        action="store_true",
        help="Skip vehicle detection and search each image directly for a plate",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Also save annotated copies of the processed images",
    )
    parser.add_argument(
        "--save-card",
        action="store_true",
        help=(
            "Also save a copy of each result card under <output-dir>/cards/ "
            "(cards always go to paths.outputs_dir, i.e. outputs/)"
        ),
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="CSV path for live --source runs (default results/ocr_results.csv)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    batch_mode = args.source is None

    paths_cfg = config.get("paths", {})
    input_dir = args.input_dir or paths_cfg.get("input_dir", "plates")
    output_dir = args.output_dir or paths_cfg.get("output_dir", "results")
    save_images = args.save_images or paths_cfg.get("save_annotated", False)
    save_card = args.save_card or paths_cfg.get("save_card", False)
    outputs_dir = paths_cfg.get("outputs_dir", "outputs")

    device = "gpu" if config.get("use_gpu", False) else "cpu"
    roi = args.roi if args.roi is not None else config.get("roi", None)

    # Inference engine; "onnxruntime" is ~2x faster on CPU for both models.
    engine = args.engine if args.engine is not None else config.get("engine")
    if engine == "paddle":
        engine = None

    components = build_components(
        config, engine=engine, car_detection=not args.no_car_detection
    )
    detector = components.detector
    reader = components.reader

    vis_cfg = config.get("visualization", {})
    visualizer = Visualizer(
        show_boxes=vis_cfg.get("show_boxes", True),
        show_text=vis_cfg.get("show_text", True),
        box_color=tuple(vis_cfg.get("box_color", (0, 255, 0))),
        text_color=tuple(vis_cfg.get("text_color", (0, 255, 0))),
        font_scale=vis_cfg.get("font_scale", 0.6),
        thickness=vis_cfg.get("thickness", 2),
    )

    # ------------------------------------------------------------------
    # Folder batch mode (default)
    # ------------------------------------------------------------------
    if batch_mode:
        run_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            components=components,
            save_images=save_images,
            roi=roi,
            save_card=save_card,
            outputs_dir=outputs_dir,
        )
        return

    # ------------------------------------------------------------------
    # Single source: image, video, webcam or RTSP
    # ------------------------------------------------------------------
    source = args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    is_image = isinstance(source, str) and is_image_source(source)

    try:
        stream = StreamReader(source, is_image=is_image)
    except Exception as exc:
        logger.error("Failed to open source: %s", exc)
        sys.exit(1)

    voter = TemporalVoter(
        iou_threshold=config["tracking"].get("iou_threshold", 0.5),
        vote_buffer_size=config["tracking"].get("vote_buffer_size", 10),
        max_age=config["tracking"].get("max_age", 5),
    )

    results_cfg = config.get("results", {})
    csv_path = args.csv or results_cfg.get("csv_path", "results/ocr_results.csv")
    source_label = f"webcam:{source}" if isinstance(source, int) else str(source)
    result_logger = CsvResultLogger(
        csv_path=csv_path,
        source=source_label,
        min_votes=1 if is_image else results_cfg.get("min_votes", 3),
        repeat_after_s=0 if is_image else results_cfg.get("repeat_after_s", 30),
        min_chars=results_cfg.get("min_chars", 1),
    )

    logger.info("Starting OCR pipeline on source: %s (image=%s)", source, is_image)
    logger.info("Results CSV: %s", os.path.abspath(csv_path))

    if is_image:
        frame = stream.read()
        if frame is None:
            logger.error("Could not read image.")
            stream.release()
            sys.exit(1)

        if roi is not None:
            x, y, w, h = roi
            frame = frame[y : y + h, x : x + w].copy()

        analysis = analyze_frame(frame, components)
        readings, vehicles = analysis["readings"], analysis["vehicles"]
        vehicle_count = len(vehicles)

        os.makedirs(output_dir, exist_ok=True)
        batch_csv = os.path.join(output_dir, "number_plates.csv")
        writer = BatchCsvWriter(batch_csv, fresh=False)
        name = os.path.basename(source)
        if readings:
            for reading in readings:
                px1, py1, px2, py2 = reading.plate_box
                cx1, cy1, cx2, cy2 = reading.vehicle_box
                writer.write(
                    file=name,
                    plate=reading.text,
                    full_text=reading.full_text,
                    top_text=reading.top_text,
                    bottom_text=reading.bottom_text,
                    has_top_line=reading.has_top_line,
                    low_confidence_lines="|".join(
                        reading.low_confidence_lines
                    ),
                    confidence=reading.confidence,
                    script=reading.script,
                    vehicle=reading.vehicle,
                    vehicle_confidence=reading.vehicle_confidence,
                    vehicles=vehicle_count,
                    plate_x1=px1,
                    plate_y1=py1,
                    plate_x2=px2,
                    plate_y2=py2,
                    car_x1=cx1,
                    car_y1=cy1,
                    car_x2=cx2,
                    car_y2=cy2,
                )
            logger.info(
                "%s -> %s",
                name,
                " | ".join(f"{r.text} ({r.confidence:.2f})" for r in readings),
            )
        else:
            writer.write(
                file=name, vehicles=vehicle_count, **_vehicle_fields(vehicles)
            )
            logger.info("%s -> no plate read (%d vehicle(s))", name, vehicle_count)
        debug_dir = os.path.join(output_dir, "debug")
        write_sheet(
            os.path.join(debug_dir, f"{os.path.splitext(name)[0]}.png"),
            image=frame,
            readings=readings,
            vehicles=vehicles,
            plate_crop=analysis["plate_crop"],
            enhanced=analysis["enhanced"],
            meta=_sheet_meta(name, analysis, components),
        )
        # Every scan leaves its card in outputs/, as in batch mode.
        os.makedirs(outputs_dir, exist_ok=True)
        result_card = render_card(
            frame,
            readings,
            vehicles,
            plate_crop=analysis["plate_crop"],
            enhanced=analysis["enhanced"],
            meta=_sheet_meta(name, analysis, components),
        )
        card_path = os.path.join(
            outputs_dir, f"{os.path.splitext(name)[0]}_result.jpg"
        )
        if cv2.imwrite(
            card_path, result_card, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        ):
            logger.info("Result card: %s", os.path.abspath(card_path))
        else:
            logger.error("Could not write the result card %s", card_path)
        if save_card:
            cards_dir = os.path.join(output_dir, "cards")
            write_card(
                os.path.join(cards_dir, f"{os.path.splitext(name)[0]}.jpg"),
                image=frame,
                readings=readings,
                vehicles=vehicles,
                plate_crop=analysis["plate_crop"],
                enhanced=analysis["enhanced"],
                meta=_sheet_meta(name, analysis, components),
            )
            logger.info("Card copy: %s", os.path.join(cards_dir, f"{os.path.splitext(name)[0]}.jpg"))
        logger.info("Appended %d row(s) to %s", writer.rows_written, batch_csv)

        if save_images:
            vis = frame.copy()
            for reading in readings:
                cv2.rectangle(
                    vis, reading.vehicle_box[:2], reading.vehicle_box[2:],
                    (255, 120, 0), 2,
                )
                cv2.rectangle(
                    vis, reading.plate_box[:2], reading.plate_box[2:],
                    (0, 255, 0), 2,
                )
                cv2.putText(
                    vis,
                    f"{reading.text} {reading.confidence:.2f}",
                    (reading.plate_box[0], max(18, reading.plate_box[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
            out_path = os.path.join(
                output_dir, "annotated_" + os.path.basename(source)
            )
            cv2.imwrite(out_path, vis)
            logger.info("Annotated frame written to %s", out_path)

        stream.release()
        return

    # Video / stream mode
    logger.info("Press 'q' to quit.")
    empty_reads = 0
    detect_every = max(1, int(config["detection"].get("every_n_frames", 1)))
    cached_boxes: list = []
    frame_index = 0

    while True:
        frame = stream.read()
        if frame is None:
            # Nothing decoded yet, or the source ended. Give the reader a
            # moment, then stop instead of spinning at 100% CPU forever.
            empty_reads += 1
            if stream.is_finished() or empty_reads > 100:
                logger.info("Source finished or unavailable; stopping.")
                break
            time.sleep(0.005)
            continue
        empty_reads = 0
        frame_started = time.time()

        if roi is not None:
            rx, ry, rw, rh = roi
            frame_roi = frame[ry : ry + rh, rx : rx + rw].copy()
        else:
            frame_roi = frame

        # Detection is the expensive stage on CPU; reuse boxes between runs.
        if frame_index % detect_every == 0:
            cached_boxes = detector.detect(frame_roi)
        frame_index += 1

        detections_roi = []
        for box in cached_boxes:
            result = reader.read(frame_roi, box)
            if result is not None:
                detections_roi.append((box, result.text, result.confidence))

        stabilized_roi = voter.update(detections_roi)
        result_logger.log(stabilized_roi)

        # Map back to full-frame coordinates for drawing
        if roi is not None:
            stabilized = [
                ((r.box[0] + rx, r.box[1] + ry, r.box[2] + rx, r.box[3] + ry), r.text)
                for r in stabilized_roi
            ]
        else:
            stabilized = [(r.box, r.text) for r in stabilized_roi]

        vis = visualizer.draw(frame, stabilized)

        # Show the window of interest so it is obvious where to hold text.
        if roi is not None:
            cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 1)

        elapsed = time.time() - frame_started
        fps_estimate = 1.0 / elapsed if elapsed > 0 else 0.0
        if frame_index % 30 == 0:
            logger.info(
                "~%.1f FPS, %d text region(s)", fps_estimate, len(stabilized)
            )
        cv2.putText(
            vis,
            f"{fps_estimate:5.1f} FPS",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Realtime OCR", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    stream.release()
    cv2.destroyAllWindows()
    logger.info(
        "Stopped. %d row(s) written to %s",
        result_logger.rows_written,
        os.path.abspath(csv_path),
    )


if __name__ == "__main__":
    main()
