"""Aggregate repeated detector observations into unique vehicle results."""

from dataclasses import dataclass, field
from math import isfinite

from traffic_vision.core import coco_vehicle_class, frame_to_seconds
from traffic_vision.models import VehicleClass, VehicleResult


@dataclass(slots=True)
class _TrackState:
    first_frame_index: int
    class_scores: dict[VehicleClass, float] = field(default_factory=dict)

    def observe_class(self, vehicle_class: VehicleClass, confidence: float) -> None:
        current_score = self.class_scores.get(vehicle_class, 0.0)
        self.class_scores[vehicle_class] = current_score + confidence

    def most_likely_class(self) -> VehicleClass:
        return max(self.class_scores, key=self.class_scores.__getitem__)


class TrackAggregator:
    """Build one stable result from all observations of each tracker ID."""

    def __init__(self) -> None:
        self._tracks: dict[int, _TrackState] = {}

    def add(
        self,
        *,
        track_id: int,
        frame_index: int,
        class_id: int,
        confidence: float,
    ) -> None:
        """Add one COCO detector observation to its vehicle track."""
        self._validate_observation(track_id, frame_index, confidence)
        vehicle_class = coco_vehicle_class(class_id)
        if vehicle_class is None:
            return

        state = self._tracks.get(track_id)
        if state is None:
            state = _TrackState(first_frame_index=frame_index)
            self._tracks[track_id] = state
        else:
            state.first_frame_index = min(state.first_frame_index, frame_index)
        state.observe_class(vehicle_class, confidence)

    def results(self, *, fps: float) -> list[VehicleResult]:
        """Return one result per track, ordered by first appearance."""
        results = [
            VehicleResult(
                vehicle_class=state.most_likely_class(),
                plate_text="",
                first_seen_seconds=frame_to_seconds(state.first_frame_index, fps),
            )
            for state in self._tracks.values()
        ]
        return sorted(results, key=lambda result: result.first_seen_seconds)

    @staticmethod
    def _validate_observation(
        track_id: int, frame_index: int, confidence: float
    ) -> None:
        if track_id < 0:
            raise ValueError("track_id must be non-negative")
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if not isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and between 0 and 1")

