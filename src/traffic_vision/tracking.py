"""Ultralytics YOLO and ByteTrack integration boundary."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from traffic_vision.core import COCO_VEHICLE_CLASSES
from traffic_vision.geometry import BoundingBox


@dataclass(frozen=True, slots=True)
class TrackedDetection:
    """One detector observation with a persistent tracker identity."""

    track_id: int
    class_id: int
    confidence: float
    bounding_box: BoundingBox | None = None


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Runtime options shared by tracker implementations."""

    model_name: str = "yolo26n.pt"
    confidence: float = 0.25
    device: str | None = None
    tracker_config: str = "bytetrack.yaml"

    def __post_init__(self) -> None:
        if not 0 < self.confidence <= 1:
            raise ValueError("confidence must be greater than 0 and at most 1")


class VehicleTracker(Protocol):
    """Interface consumed by the model-independent video pipeline."""

    def track(
        self, video_path: Path, config: TrackerConfig
    ) -> Iterable[list[TrackedDetection]]:
        """Yield tracked vehicle detections for every source frame."""


def _tensor_values(tensor: Any, *, as_integers: bool) -> list[int] | list[float]:
    if as_integers:
        tensor = tensor.int()
    return tensor.cpu().tolist()


def extract_tracked_detections(result: Any) -> list[TrackedDetection]:
    """Convert one Ultralytics result without leaking tensor types downstream."""
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []

    track_ids = _tensor_values(boxes.id, as_integers=True)
    class_ids = _tensor_values(boxes.cls, as_integers=True)
    confidences = _tensor_values(boxes.conf, as_integers=False)
    coordinates = _tensor_values(boxes.xyxy, as_integers=False)
    if not len(track_ids) == len(class_ids) == len(confidences) == len(coordinates):
        raise ValueError("Ultralytics box fields have different lengths")

    return [
        TrackedDetection(
            track_id=int(track_id),
            class_id=int(class_id),
            confidence=float(confidence),
            bounding_box=BoundingBox(*map(float, box_coordinates)),
        )
        for track_id, class_id, confidence, box_coordinates in zip(
            track_ids, class_ids, confidences, coordinates, strict=True
        )
    ]


class UltralyticsByteTracker:
    """Stream a complete video through YOLO with ByteTrack association."""

    def __init__(self, model_name: str) -> None:
        from ultralytics import YOLO

        self._model = YOLO(model_name)

    def track(
        self, video_path: Path, config: TrackerConfig
    ) -> Iterator[list[TrackedDetection]]:
        """Yield one lightweight detection collection per decoded frame."""
        arguments: dict[str, object] = {
            "source": str(video_path),
            "stream": True,
            "tracker": config.tracker_config,
            "classes": sorted(COCO_VEHICLE_CLASSES),
            "conf": config.confidence,
            "verbose": False,
        }
        if config.device is not None:
            arguments["device"] = config.device

        results = self._model.track(**arguments)
        for result in results:
            yield extract_tracked_detections(result)

