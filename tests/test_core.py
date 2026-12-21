import pytest

from traffic_vision.core import coco_vehicle_class, frame_to_seconds


@pytest.mark.parametrize(
    ("class_id", "expected"),
    [
        (2, "car"),
        (3, "motorcycle"),
        (5, "bus"),
        (7, "truck"),
    ],
)
def test_maps_supported_coco_vehicle_classes(
    class_id: int, expected: str
) -> None:
    assert coco_vehicle_class(class_id) == expected


@pytest.mark.parametrize("class_id", [0, 1, 4, 6, 8, 79])
def test_ignores_unsupported_coco_classes(class_id: int) -> None:
    assert coco_vehicle_class(class_id) is None


def test_converts_frame_index_to_seconds() -> None:
    assert frame_to_seconds(frame_index=45, fps=30.0) == 1.5


def test_first_frame_is_zero_seconds() -> None:
    assert frame_to_seconds(frame_index=0, fps=29.97) == 0.0


@pytest.mark.parametrize(
    ("frame_index", "fps"),
    [(-1, 30.0), (0, 0.0), (0, -1.0)],
)
def test_rejects_invalid_timestamp_inputs(frame_index: int, fps: float) -> None:
    with pytest.raises(ValueError):
        frame_to_seconds(frame_index=frame_index, fps=fps)

