"""Geometry primitives shared by tracking and plate association."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned box represented by top-left and bottom-right coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        coordinates = (self.x1, self.y1, self.x2, self.y2)
        if not all(isfinite(value) for value in coordinates):
            raise ValueError("bounding-box coordinates must be finite")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("bounding box must have positive width and height")

    @property
    def area(self) -> float:
        """Return box area in squared coordinate units."""
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def intersection_area(self, other: "BoundingBox") -> float:
        """Return the overlapping area with another box."""
        width = max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1))
        height = max(0.0, min(self.y2, other.y2) - max(self.y1, other.y1))
        return width * height

    def containment_ratio(self, other: "BoundingBox") -> float:
        """Return the fraction of the other box contained inside this box."""
        return self.intersection_area(other) / other.area

