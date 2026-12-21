"""End-to-end vehicle tracking orchestration for one input video."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from traffic_vision.aggregation import TrackAggregator
from traffic_vision.models import SUPPORTED_VEHICLE_CLASSES, VehicleClass
from traffic_vision.output import write_results_csv
from traffic_vision.tracking import (
    TrackerConfig,
    UltralyticsByteTracker,
    VehicleTracker,
)


class VideoMetadataError(ValueError):
    """Raised when an input cannot provide valid video metadata."""


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """Small run summary suitable for CLI output and evaluation logs."""

    frames_processed: int
    vehicles_found: int
    counts: dict[VehicleClass, int]
    output_path: Path


def probe_video_fps(video_path: Path) -> float:
    """Read video FPS through OpenCV and always release the capture handle."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise VideoMetadataError(f"could not open input video: {video_path}")
        return float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()


def process_video(
    *,
    input_path: str | Path,
    output_path: str | Path,
    config: TrackerConfig | None = None,
    tracker: VehicleTracker | None = None,
    fps_probe: Callable[[Path], float] = probe_video_fps,
) -> PipelineSummary:
    """Track supported vehicles and write one CSV row per persistent ID."""
    video_path = Path(input_path)
    destination = Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"input video does not exist: {video_path}")

    fps = fps_probe(video_path)
    if not isfinite(fps) or fps <= 0:
        raise VideoMetadataError(f"input video has no valid FPS: {video_path}")

    runtime_config = config or TrackerConfig()
    runtime_tracker = tracker or UltralyticsByteTracker(runtime_config.model_name)
    aggregator = TrackAggregator()
    frames_processed = 0

    for frame_index, detections in enumerate(
        runtime_tracker.track(video_path, runtime_config)
    ):
        frames_processed += 1
        for detection in detections:
            aggregator.add(
                track_id=detection.track_id,
                frame_index=frame_index,
                class_id=detection.class_id,
                confidence=detection.confidence,
            )

    results = aggregator.results(fps=fps)
    write_results_csv(destination, results)
    counts: dict[VehicleClass, int] = {
        vehicle_class: 0
        for vehicle_class in sorted(SUPPORTED_VEHICLE_CLASSES)
    }
    for result in results:
        counts[result.vehicle_class] += 1

    return PipelineSummary(
        frames_processed=frames_processed,
        vehicles_found=len(results),
        counts=counts,
        output_path=destination,
    )

