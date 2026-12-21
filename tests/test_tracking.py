from dataclasses import dataclass

import pytest

from traffic_vision.tracking import (
    TrackerConfig,
    TrackedDetection,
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


@dataclass
class FakeResult:
    boxes: FakeBoxes | None


def test_extracts_tracked_detections_from_ultralytics_result() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            id=FakeTensor([11, 12]),
            cls=FakeTensor([2, 7]),
            conf=FakeTensor([0.91, 0.82]),
        )
    )

    assert extract_tracked_detections(result) == [
        TrackedDetection(track_id=11, class_id=2, confidence=0.91),
        TrackedDetection(track_id=12, class_id=7, confidence=0.82),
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
        )
    )

    with pytest.raises(ValueError, match="different lengths"):
        extract_tracked_detections(result)


@pytest.mark.parametrize("confidence", [-0.1, 0.0, 1.1])
def test_tracker_config_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        TrackerConfig(confidence=confidence)

