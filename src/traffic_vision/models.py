"""Typed records shared across pipeline stages."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

VehicleClass = Literal["car", "motorcycle", "bus", "truck"]
SUPPORTED_VEHICLE_CLASSES = frozenset({"car", "motorcycle", "bus", "truck"})


@dataclass(frozen=True, slots=True)
class VehicleResult:
    """One unique vehicle row in the required output schema."""

    vehicle_class: VehicleClass
    plate_text: str
    first_seen_seconds: float

    def __post_init__(self) -> None:
        if self.vehicle_class not in SUPPORTED_VEHICLE_CLASSES:
            raise ValueError(f"unsupported vehicle class: {self.vehicle_class}")
        if not isfinite(self.first_seen_seconds) or self.first_seen_seconds < 0:
            raise ValueError("first_seen_seconds must be non-negative and finite")

