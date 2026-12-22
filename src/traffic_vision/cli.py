"""Command-line interface for the traffic vision pipeline."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from traffic_vision.models import SUPPORTED_VEHICLE_CLASSES
from traffic_vision.pipeline import VideoMetadataError, process_video
from traffic_vision.plate_pipeline import process_video_with_plates
from traffic_vision.tracking import TrackerConfig


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line contract."""
    parser = argparse.ArgumentParser(
        description="Count unique vehicles in a traffic video."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the input traffic video.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.csv"),
        help="Destination CSV path (default: results.csv).",
    )
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Ultralytics detection model name or path.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detector confidence in (0, 1].",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, such as 0 or cpu (default: auto).",
    )
    parser.add_argument(
        "--plate-model",
        type=Path,
        default=None,
        help=(
            "Fine-tuned plate detector weights. When supplied, the CLI also "
            "runs plate association and EasyOCR."
        ),
    )
    parser.add_argument(
        "--plate-stride",
        type=int,
        default=3,
        help="Run plate detection every N video frames (default: 3).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    arguments = build_parser().parse_args(argv)
    try:
        config = TrackerConfig(
            model_name=arguments.model,
            confidence=arguments.confidence,
            device=arguments.device,
        )
        if arguments.plate_model is not None:
            summary = process_video_with_plates(
                input_path=arguments.input,
                output_path=arguments.output,
                plate_model_path=arguments.plate_model,
                vehicle_model_name=arguments.model,
                vehicle_confidence=arguments.confidence,
                plate_stride=arguments.plate_stride,
                device=arguments.device,
            )
            print(
                f"Processed {summary['frames_processed']} frames"
            )
            print(f"Unique vehicles: {summary['vehicles_found']}")
            for vehicle_class in sorted(SUPPORTED_VEHICLE_CLASSES):
                print(f"{vehicle_class}: {summary[vehicle_class]}")
            print(f"Plate reads: {summary['plates_read']}")
            print(f"Results written to {arguments.output}")
            return 0

        summary = process_video(
            input_path=arguments.input,
            output_path=arguments.output,
            config=config,
        )
    except (FileNotFoundError, VideoMetadataError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"Processed {summary.frames_processed} frames")
    print(f"Unique vehicles: {summary.vehicles_found}")
    for vehicle_class, count in summary.counts.items():
        print(f"{vehicle_class}: {count}")
    print(f"Results written to {summary.output_path}")
    return 0

