"""Vehicle tracking with plate detection and OCR for one traffic video."""

from collections import Counter, defaultdict
from pathlib import Path
import re

from traffic_vision.geometry import BoundingBox
from traffic_vision.models import SUPPORTED_VEHICLE_CLASSES, VehicleClass
from traffic_vision.output import write_results_csv
from traffic_vision.models import VehicleResult

_VEHICLE_NAMES: dict[int, VehicleClass] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def _ocr_text(crop: object, reader: object) -> list[tuple[str, float]]:
    """Return plausible alphanumeric OCR candidates from one plate crop."""
    import cv2

    if crop is None or not getattr(crop, "size", 0):
        return []
    enlarged = cv2.resize(
        crop,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC,
    )
    readings = reader.readtext(
        enlarged,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        width_ths=0.4,
        text_threshold=0.4,
        low_text=0.3,
    )
    candidates: list[tuple[str, float]] = []
    for _, raw_text, confidence in readings:
        text = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        if 5 <= len(text) <= 8 and confidence >= 0.30:
            candidates.append((text, float(confidence)))
    return candidates


def _consensus(readings: list[tuple[str, float]]) -> str:
    """Choose a repeated plate reading or a single sufficiently strong read."""
    if not readings:
        return ""
    counts: Counter[str] = Counter()
    strongest: dict[str, float] = defaultdict(float)
    totals: dict[str, float] = defaultdict(float)
    for text, confidence in readings:
        counts[text] += 1
        strongest[text] = max(strongest[text], confidence)
        totals[text] += confidence
    best = max(counts, key=lambda text: (counts[text], totals[text]))
    return best if counts[best] >= 2 or strongest[best] >= 0.40 else ""


def process_video_with_plates(
    *,
    input_path: str | Path,
    output_path: str | Path,
    plate_model_path: str | Path,
    vehicle_model_name: str = "yolo26n.pt",
    vehicle_confidence: float = 0.25,
    plate_confidence: float = 0.40,
    plate_stride: int = 3,
    device: str | None = None,
) -> dict[str, int]:
    """Track vehicles, associate plate detections, OCR crops, and write CSV."""
    import cv2
    import easyocr
    from ultralytics import YOLO

    video_path = Path(input_path)
    destination = Path(output_path)
    model_path = Path(plate_model_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"input video does not exist: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"plate model does not exist: {model_path}")
    if plate_stride < 1:
        raise ValueError("plate stride must be positive")

    vehicle_model = YOLO(vehicle_model_name)
    plate_model = YOLO(str(model_path))
    reader = easyocr.Reader(["en"], gpu=device != "cpu")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open input video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        capture.release()
        raise ValueError(f"input video has invalid FPS: {video_path}")

    tracks: dict[int, dict[str, object]] = {}
    frame_index = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            vehicle_args: dict[str, object] = {
                "source": frame,
                "persist": True,
                "tracker": "bytetrack.yaml",
                "classes": sorted(_VEHICLE_NAMES),
                "conf": vehicle_confidence,
                "verbose": False,
            }
            if device is not None:
                vehicle_args["device"] = device
            vehicle_result = vehicle_model.track(**vehicle_args)[0]
            current_vehicles: dict[int, BoundingBox] = {}
            boxes = vehicle_result.boxes
            if boxes is not None and boxes.id is not None:
                coordinates = boxes.xyxy.cpu().tolist()
                ids = boxes.id.int().cpu().tolist()
                classes = boxes.cls.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                for raw_box, track_id, class_id, confidence in zip(
                    coordinates, ids, classes, confidences, strict=True
                ):
                    if class_id not in _VEHICLE_NAMES:
                        continue
                    current_vehicles[int(track_id)] = BoundingBox(
                        *map(float, raw_box)
                    )
                    state = tracks.setdefault(
                        int(track_id),
                        {
                            "first_frame": frame_index,
                            "class_scores": defaultdict(float),
                            "plate_readings": [],
                        },
                    )
                    state["class_scores"][_VEHICLE_NAMES[class_id]] += float(
                        confidence
                    )

            if current_vehicles and frame_index % plate_stride == 0:
                plate_args: dict[str, object] = {
                    "source": frame,
                    "conf": plate_confidence,
                    "verbose": False,
                }
                if device is not None:
                    plate_args["device"] = device
                plate_result = plate_model.predict(**plate_args)[0]
                for plate_box in plate_result.boxes:
                    coords = plate_box.xyxy[0].cpu().tolist()
                    plate_bbox = BoundingBox(*map(float, coords))
                    owners = [
                        (vehicle_box.area, track_id)
                        for track_id, vehicle_box in current_vehicles.items()
                        if vehicle_box.containment_ratio(plate_bbox) >= 0.80
                    ]
                    if not owners:
                        continue
                    track_id = min(owners)[1]
                    x1, y1, x2, y2 = map(int, coords)
                    pad_x = max(2, int((x2 - x1) * 0.10))
                    pad_y = max(2, int((y2 - y1) * 0.20))
                    height, width = frame.shape[:2]
                    crop = frame[
                        max(0, y1 - pad_y):min(height, y2 + pad_y),
                        max(0, x1 - pad_x):min(width, x2 + pad_x),
                    ]
                    tracks[track_id]["plate_readings"].extend(
                        _ocr_text(crop, reader)
                    )
            frame_index += 1
    finally:
        capture.release()

    results: list[VehicleResult] = []
    counts: Counter[str] = Counter()
    for state in tracks.values():
        class_scores = state["class_scores"]
        vehicle_class = max(class_scores, key=class_scores.__getitem__)
        plate_text = _consensus(state["plate_readings"])
        result = VehicleResult(
            vehicle_class=vehicle_class,
            plate_text=plate_text,
            first_seen_seconds=round(state["first_frame"] / fps, 2),
        )
        results.append(result)
        counts[vehicle_class] += 1
    results.sort(key=lambda result: result.first_seen_seconds)
    write_results_csv(destination, results)
    return {
        "frames_processed": frame_index,
        "vehicles_found": len(results),
        **{name: counts[name] for name in sorted(SUPPORTED_VEHICLE_CLASSES)},
        "plates_read": sum(bool(result.plate_text) for result in results),
    }
