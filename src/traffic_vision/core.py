"""Small, model-independent transformations used by the pipeline."""

from math import isfinite

from traffic_vision.models import VehicleClass

COCO_VEHICLE_CLASSES: dict[int, VehicleClass] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def coco_vehicle_class(class_id: int) -> VehicleClass | None:
    """Return the supported vehicle label for a COCO class ID, if any."""
    return COCO_VEHICLE_CLASSES.get(class_id)


def frame_to_seconds(frame_index: int, fps: float) -> float:
    """Convert a zero-based video frame index to seconds from video start."""
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    if not isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a positive finite number")
    return frame_index / fps

