import pytest

from traffic_vision.aggregation import TrackAggregator
from traffic_vision.models import VehicleResult


def test_repeated_track_observations_produce_one_result() -> None:
    aggregator = TrackAggregator()
    aggregator.add(track_id=12, frame_index=30, class_id=2, confidence=0.8)
    aggregator.add(track_id=12, frame_index=31, class_id=2, confidence=0.9)

    assert aggregator.results(fps=30.0) == [
        VehicleResult(
            vehicle_class="car",
            plate_text="",
            first_seen_seconds=1.0,
        )
    ]


def test_uses_earliest_frame_even_when_observations_arrive_out_of_order() -> None:
    aggregator = TrackAggregator()
    aggregator.add(track_id=4, frame_index=50, class_id=7, confidence=0.9)
    aggregator.add(track_id=4, frame_index=20, class_id=7, confidence=0.8)

    assert aggregator.results(fps=10.0)[0].first_seen_seconds == 2.0


def test_uses_confidence_weighted_class_vote() -> None:
    aggregator = TrackAggregator()
    aggregator.add(track_id=7, frame_index=0, class_id=7, confidence=0.95)
    aggregator.add(track_id=7, frame_index=1, class_id=2, confidence=0.80)
    aggregator.add(track_id=7, frame_index=2, class_id=2, confidence=0.75)

    assert aggregator.results(fps=30.0)[0].vehicle_class == "car"


def test_ignores_unsupported_object_observations() -> None:
    aggregator = TrackAggregator()
    aggregator.add(track_id=1, frame_index=0, class_id=0, confidence=0.99)

    assert aggregator.results(fps=30.0) == []


def test_results_are_ordered_by_first_seen_time() -> None:
    aggregator = TrackAggregator()
    aggregator.add(track_id=9, frame_index=20, class_id=5, confidence=0.8)
    aggregator.add(track_id=3, frame_index=5, class_id=3, confidence=0.7)

    assert [result.vehicle_class for result in aggregator.results(fps=10.0)] == [
        "motorcycle",
        "bus",
    ]


@pytest.mark.parametrize(
    ("track_id", "frame_index", "confidence"),
    [(-1, 0, 0.8), (1, -1, 0.8), (1, 0, -0.1), (1, 0, 1.1)],
)
def test_rejects_invalid_observations(
    track_id: int, frame_index: int, confidence: float
) -> None:
    aggregator = TrackAggregator()

    with pytest.raises(ValueError):
        aggregator.add(
            track_id=track_id,
            frame_index=frame_index,
            class_id=2,
            confidence=confidence,
        )


def test_uses_consensus_plate_text_for_track_result() -> None:
    aggregator = TrackAggregator()
    aggregator.add(track_id=3, frame_index=0, class_id=2, confidence=0.9)
    aggregator.add_plate_reading(track_id=3, text="KA01AB1234", confidence=0.7)
    aggregator.add_plate_reading(track_id=3, text="KA01A81234", confidence=0.9)
    aggregator.add_plate_reading(track_id=3, text="ka-01-ab1234", confidence=0.8)

    assert aggregator.results(fps=30.0)[0].plate_text == "KA01AB1234"


def test_rejects_plate_reading_for_unknown_track() -> None:
    aggregator = TrackAggregator()

    with pytest.raises(ValueError, match="unknown track"):
        aggregator.add_plate_reading(track_id=99, text="ABC123", confidence=0.9)

