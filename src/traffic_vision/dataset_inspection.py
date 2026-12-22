"""Reproducible discovery and quality checks for evaluation videos."""

import csv
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

VIDEO_INVENTORY_COLUMNS = (
    "path",
    "size_bytes",
    "opened",
    "fps",
    "frame_count",
    "width",
    "height",
    "duration_seconds",
    "sample_frames_requested",
    "sample_frames_decoded",
)


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Metadata and decode checks for one candidate video."""

    path: Path
    size_bytes: int
    opened: bool
    fps: float | None
    frame_count: int
    width: int
    height: int
    duration_seconds: float | None
    sample_frames_requested: int
    sample_frames_decoded: int

    def as_csv_row(self) -> dict[str, object]:
        """Return values in the stable inventory schema."""
        values = asdict(self)
        values["path"] = str(self.path)
        return values


def discover_videos(
    dataset_directory: str | Path,
    *,
    extensions: Sequence[str] = (".avi",),
) -> list[Path]:
    """Find videos recursively using case-insensitive extensions."""
    root = Path(dataset_directory)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {root}")
    normalized_extensions = {extension.lower() for extension in extensions}
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in normalized_extensions
    )


def select_evenly_spaced(paths: Sequence[Path], *, count: int) -> list[Path]:
    """Select deterministic candidates spanning the full sorted collection."""
    if count <= 0:
        raise ValueError("sample count must be positive")
    ordered_paths = sorted(paths)
    if count >= len(ordered_paths):
        return ordered_paths
    if count == 1:
        return [ordered_paths[len(ordered_paths) // 2]]

    last_index = len(ordered_paths) - 1
    indices = [
        candidate_number * last_index // (count - 1)
        for candidate_number in range(count)
    ]
    return [ordered_paths[index] for index in indices]


def _sample_frame_indices(frame_count: int) -> list[int]:
    if frame_count <= 1:
        return [0]
    return sorted({0, (frame_count - 1) // 2, frame_count - 1})


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Read metadata and verify decoding at the start, middle, and end."""
    import cv2

    path = Path(video_path)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return VideoMetadata(
                path=path,
                size_bytes=path.stat().st_size,
                opened=False,
                fps=None,
                frame_count=0,
                width=0,
                height=0,
                duration_seconds=None,
                sample_frames_requested=0,
                sample_frames_decoded=0,
            )

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sample_indices = _sample_frame_indices(frame_count)
        decoded = 0
        for frame_index in sample_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if success and frame is not None:
                decoded += 1

        valid_fps = fps if isfinite(fps) and fps > 0 else None
        duration = (
            frame_count / valid_fps
            if valid_fps is not None and frame_count > 0
            else None
        )
        return VideoMetadata(
            path=path,
            size_bytes=path.stat().st_size,
            opened=True,
            fps=valid_fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration_seconds=duration,
            sample_frames_requested=len(sample_indices),
            sample_frames_decoded=decoded,
        )
    finally:
        capture.release()


def write_inventory_csv(
    output_path: str | Path, videos: Iterable[VideoMetadata]
) -> None:
    """Write inspected metadata using a stable, reviewable schema."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=VIDEO_INVENTORY_COLUMNS,
            lineterminator="\n",
        )
        writer.writeheader()
        for video in videos:
            writer.writerow(video.as_csv_row())

