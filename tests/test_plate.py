import math

import pytest

from traffic_vision.geometry import BoundingBox
from traffic_vision.plate import (
    PlateReading,
    choose_plate_text,
    normalize_plate_text,
    select_vehicle_for_plate,
)


def test_normalizes_plate_text_to_uppercase_ascii_alphanumeric() -> None:
    assert normalize_plate_text(" ka-01 ab 1234 ") == "KA01AB1234"


def test_normalization_removes_non_ascii_ocr_noise() -> None:
    assert normalize_plate_text("•MH 12@XY—9876!") == "MH12XY9876"


def test_consensus_combines_repeated_track_readings() -> None:
    readings = [
        PlateReading("KA01AB1234", 0.72),
        PlateReading("KA01A81234", 0.90),
        PlateReading("ka-01-ab-1234", 0.68),
    ]

    assert choose_plate_text(readings) == "KA01AB1234"


def test_consensus_returns_empty_text_without_reliable_candidate() -> None:
    readings = [PlateReading("A1", 0.95), PlateReading("NOISE", 0.20)]

    assert choose_plate_text(readings, minimum_confidence=0.40) == ""


@pytest.mark.parametrize(
    ("minimum_confidence", "minimum_length"),
    [(-0.1, 4), (1.1, 4), (0.4, 0)],
)
def test_consensus_rejects_invalid_thresholds(
    minimum_confidence: float, minimum_length: int
) -> None:
    with pytest.raises(ValueError):
        choose_plate_text(
            [],
            minimum_confidence=minimum_confidence,
            minimum_length=minimum_length,
        )


@pytest.mark.parametrize("confidence", [-0.1, 1.1, math.nan])
def test_plate_reading_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        PlateReading("ABC123", confidence)


def test_selects_vehicle_that_contains_plate() -> None:
    vehicles = {
        10: BoundingBox(0, 0, 100, 100),
        20: BoundingBox(150, 0, 250, 100),
    }
    plate = BoundingBox(20, 70, 70, 90)

    assert select_vehicle_for_plate(plate, vehicles) == 10


def test_prefers_tighter_vehicle_when_overlapping_boxes_contain_plate() -> None:
    vehicles = {
        10: BoundingBox(0, 0, 300, 200),
        20: BoundingBox(100, 50, 250, 180),
    }
    plate = BoundingBox(150, 130, 220, 165)

    assert select_vehicle_for_plate(plate, vehicles) == 20


def test_rejects_plate_without_sufficient_vehicle_containment() -> None:
    vehicles = {10: BoundingBox(0, 0, 100, 100)}
    plate = BoundingBox(90, 80, 140, 110)

    assert select_vehicle_for_plate(plate, vehicles) is None


def test_plate_association_rejects_invalid_containment_threshold() -> None:
    with pytest.raises(ValueError, match="minimum_containment"):
        select_vehicle_for_plate(
            BoundingBox(0, 0, 10, 10),
            {},
            minimum_containment=1.1,
        )


@pytest.mark.parametrize(
    "coordinates",
    [
        (10, 0, 5, 10),
        (0, 10, 10, 5),
        (0, 0, math.inf, 10),
    ],
)
def test_bounding_box_rejects_invalid_coordinates(
    coordinates: tuple[float, float, float, float],
) -> None:
    with pytest.raises(ValueError):
        BoundingBox(*coordinates)

