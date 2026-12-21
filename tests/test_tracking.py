from dataclasses import dataclass
from pathlib import Path

import pytest

from traffic_vision.geometry import BoundingBox
from traffic_vision.tracking import (
    TrackedDetection,
    TrackerConfig,
    UltralyticsByteTracker,
    extract_tracked_detections,
)


class FakeTensor:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def int(self) -> "FakeTensor":
        return FakeTensor([int(value) for value in self.values])

    def cpu(self) -> "FakeTensor":
        return self

    def tolist(self) -> list[float]:
        return self.values


@dataclass
class FakeBoxes:
    id: FakeTensor | None
    cls: FakeTensor
    conf: FakeTensor
    xyxy: FakeTensor


@dataclass
class FakeResult:
    boxes: FakeBoxes | None


def test_extracts_tracked_detections_from_ultralytics_result() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            id=FakeTensor([11, 12]),
            cls=FakeTensor([2, 7]),
            conf=FakeTensor([0.91, 0.82]),
            xyxy=FakeTensor([[10, 20, 110, 120], [200, 30, 320, 180]]),
        )
    )

    assert extract_tracked_detections(result) == [
        TrackedDetection(
            track_id=11,
            class_id=2,
            confidence=0.91,
            bounding_box=BoundingBox(10, 20, 110, 120),
        ),
        TrackedDetection(
            track_id=12,
            class_id=7,
            confidence=0.82,
            bounding_box=BoundingBox(200, 30, 320, 180),
        ),
    ]


@pytest.mark.parametrize(
    "result",
    [
        FakeResult(boxes=None),
        FakeResult(
            boxes=FakeBoxes(
                id=None,
                cls=FakeTensor([2]),
                conf=FakeTensor([0.9]),
                xyxy=FakeTensor([[0, 0, 10, 10]]),
            )
        ),
    ],
)
def test_ignores_results_without_tracking_ids(result: FakeResult) -> None:
    assert extract_tracked_detections(result) == []


def test_rejects_misaligned_ultralytics_box_fields() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            id=FakeTensor([1, 2]),
            cls=FakeTensor([2]),
            conf=FakeTensor([0.8, 0.7]),
            xyxy=FakeTensor([[0, 0, 10, 10], [10, 10, 20, 20]]),
        )
    )

    with pytest.raises(ValueError, match="different lengths"):
        extract_tracked_detections(result)


@pytest.mark.parametrize("confidence", [-0.1, 0.0, 1.1])
def test_tracker_config_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        TrackerConfig(confidence=confidence)


class FakeModel:
    def __init__(self, results: list[FakeResult]) -> None:
        self.results = results
        self.arguments: dict[str, object] | None = None

    def track(self, **arguments: object) -> list[FakeResult]:
        self.arguments = arguments
        return self.results


def test_ultralytics_adapter_streams_bytetrack_results() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            id=FakeTensor([21]),
            cls=FakeTensor([3]),
            conf=FakeTensor([0.76]),
            xyxy=FakeTensor([[15, 25, 115, 125]]),
        )
    )
    model = FakeModel([result])
    tracker = object.__new__(UltralyticsByteTracker)
    tracker._model = model
    config = TrackerConfig(confidence=0.4, device="cpu")

    frames = list(tracker.track(Path("traffic.mp4"), config))

    assert frames == [
        [
            TrackedDetection(
                track_id=21,
                class_id=3,
                confidence=0.76,
                bounding_box=BoundingBox(15, 25, 115, 125),
            )
        ]
    ]
    assert model.arguments == {
        "source": "traffic.mp4",
        "stream": True,
        "tracker": "bytetrack.yaml",
        "classes": [2, 3, 5, 7],
        "conf": 0.4,
        "verbose": False,
        "device": "cpu",
    }


def test_ultralytics_adapter_leaves_device_for_auto_selection() -> None:
    model = FakeModel([])
    tracker = object.__new__(UltralyticsByteTracker)
    tracker._model = model

    assert list(tracker.track(Path("traffic.mp4"), TrackerConfig())) == []
    assert model.arguments is not None
    assert "device" not in model.arguments

