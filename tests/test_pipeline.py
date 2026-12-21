import csv
from collections.abc import Iterable
from pathlib import Path

import pytest

from traffic_vision.pipeline import (
    PipelineSummary,
    VideoMetadataError,
    process_video,
)
from traffic_vision.tracking import TrackerConfig, TrackedDetection


class FakeTracker:
    def __init__(self, frames: Iterable[list[TrackedDetection]]) -> None:
        self.frames = frames
        self.received_path: Path | None = None
        self.received_config: TrackerConfig | None = None

    def track(
        self, video_path: Path, config: TrackerConfig
    ) -> Iterable[list[TrackedDetection]]:
        self.received_path = video_path
        self.received_config = config
        return self.frames


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_processes_tracked_frames_into_unique_vehicle_rows(tmp_path: Path) -> None:
    input_path = tmp_path / "traffic.mp4"
    input_path.touch()
    output_path = tmp_path / "results.csv"
    tracker = FakeTracker(
        [
            [
                TrackedDetection(track_id=4, class_id=2, confidence=0.8),
                TrackedDetection(track_id=9, class_id=0, confidence=0.9),
            ],
            [TrackedDetection(track_id=4, class_id=2, confidence=0.9)],
            [TrackedDetection(track_id=8, class_id=5, confidence=0.75)],
        ]
    )
    config = TrackerConfig(model_name="test.pt", confidence=0.3, device="cpu")

    summary = process_video(
        input_path=input_path,
        output_path=output_path,
        config=config,
        tracker=tracker,
        fps_probe=lambda _: 2.0,
    )

    assert summary == PipelineSummary(
        frames_processed=3,
        vehicles_found=2,
        counts={"car": 1, "motorcycle": 0, "bus": 1, "truck": 0},
        output_path=output_path,
    )
    assert read_rows(output_path) == [
        {
            "vehicle_class": "car",
            "plate_text": "",
            "first_seen_seconds": "0.0",
        },
        {
            "vehicle_class": "bus",
            "plate_text": "",
            "first_seen_seconds": "1.0",
        },
    ]
    assert tracker.received_path == input_path
    assert tracker.received_config == config


def test_writes_header_when_video_has_no_tracked_vehicles(tmp_path: Path) -> None:
    input_path = tmp_path / "empty.mp4"
    input_path.touch()
    output_path = tmp_path / "results.csv"

    summary = process_video(
        input_path=input_path,
        output_path=output_path,
        tracker=FakeTracker([[], []]),
        fps_probe=lambda _: 30.0,
    )

    assert summary.frames_processed == 2
    assert summary.vehicles_found == 0
    assert read_rows(output_path) == []


def test_rejects_missing_input_video(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="input video does not exist"):
        process_video(
            input_path=tmp_path / "missing.mp4",
            output_path=tmp_path / "results.csv",
            tracker=FakeTracker([]),
            fps_probe=lambda _: 30.0,
        )


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan")])
def test_rejects_invalid_video_fps(tmp_path: Path, fps: float) -> None:
    input_path = tmp_path / "invalid.mp4"
    input_path.touch()

    with pytest.raises(VideoMetadataError, match="valid FPS"):
        process_video(
            input_path=input_path,
            output_path=tmp_path / "results.csv",
            tracker=FakeTracker([]),
            fps_probe=lambda _: fps,
        )

