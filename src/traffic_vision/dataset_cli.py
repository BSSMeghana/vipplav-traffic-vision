"""CLI for selecting and inspecting traffic-video candidates."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from traffic_vision.dataset_inspection import (
    discover_videos,
    inspect_video,
    select_evenly_spaced,
    write_inventory_csv,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the dataset-inspection command interface."""
    parser = argparse.ArgumentParser(
        description="Inspect evenly spaced video candidates from a dataset."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=10)
    parser.add_argument(
        "--extension",
        action="append",
        default=None,
        help="Video extension to include; repeat for multiple types.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Inspect candidates and return a process exit code."""
    arguments = build_parser().parse_args(argv)
    extensions = tuple(arguments.extension or [".avi"])
    try:
        videos = discover_videos(arguments.input, extensions=extensions)
        if not videos:
            raise ValueError("no matching video files were found")
        candidates = select_evenly_spaced(videos, count=arguments.sample_count)
        metadata = [inspect_video(path) for path in candidates]
        write_inventory_csv(arguments.output, metadata)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    decodable = sum(
        video.sample_frames_decoded == video.sample_frames_requested
        for video in metadata
    )
    print(f"Discovered videos: {len(videos)}")
    print(f"Inspected candidates: {len(metadata)}")
    print(f"Fully decodable candidates: {decodable}")
    print(f"Inventory written to {arguments.output}")
    return 0

