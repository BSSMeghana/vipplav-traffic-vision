"""Plate-text normalization, consensus, and vehicle association."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

from traffic_vision.geometry import BoundingBox

PLATE_CHARACTER_PATTERN = re.compile(r"[^A-Z0-9]")


@dataclass(frozen=True, slots=True)
class PlateReading:
    """One OCR observation and its normalized confidence."""

    text: str
    confidence: float

    def __post_init__(self) -> None:
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("plate confidence must be finite and between 0 and 1")


def normalize_plate_text(text: str) -> str:
    """Keep uppercase ASCII letters and digits from an OCR result."""
    return PLATE_CHARACTER_PATTERN.sub("", text.upper())


def choose_plate_text(
    readings: Iterable[PlateReading],
    *,
    minimum_confidence: float = 0.40,
    minimum_length: int = 4,
) -> str:
    """Choose a plate using confidence-weighted agreement across observations."""
    if not 0 <= minimum_confidence <= 1:
        raise ValueError("minimum_confidence must be between 0 and 1")
    if minimum_length < 1:
        raise ValueError("minimum_length must be positive")

    scores: dict[str, float] = {}
    strongest_observation: dict[str, float] = {}
    for reading in readings:
        text = normalize_plate_text(reading.text)
        if len(text) < minimum_length or reading.confidence < minimum_confidence:
            continue
        scores[text] = scores.get(text, 0.0) + reading.confidence
        strongest_observation[text] = max(
            strongest_observation.get(text, 0.0), reading.confidence
        )

    if not scores:
        return ""
    candidates = sorted(scores)
    return max(
        candidates,
        key=lambda text: (scores[text], strongest_observation[text]),
    )


def select_vehicle_for_plate(
    plate_box: BoundingBox,
    vehicle_boxes: Mapping[int, BoundingBox],
    *,
    minimum_containment: float = 0.80,
) -> int | None:
    """Associate a plate with its most specific containing vehicle box."""
    if not 0 <= minimum_containment <= 1:
        raise ValueError("minimum_containment must be between 0 and 1")

    candidates: list[tuple[float, float, int]] = []
    for track_id, vehicle_box in vehicle_boxes.items():
        containment = vehicle_box.containment_ratio(plate_box)
        if containment >= minimum_containment:
            candidates.append((containment, -vehicle_box.area, track_id))

    if not candidates:
        return None
    return max(candidates)[2]

