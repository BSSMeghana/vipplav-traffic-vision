import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from traffic_vision.dataset_inspection import (
    VideoMetadata,
    discover_videos,
    inspect_video,
    select_evenly_spaced,
    write_inventory_csv,
)


def test_discovers_supported_videos_recursively_in_stable_order(
    tmp_path: Path,
) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.AVI").touch()
    (tmp_path / "a.avi").touch()
    (tmp_path / "notes.txt").touch()

    assert discover_videos(tmp_path) == [
        tmp_path / "a.avi",
        tmp_path / "nested" / "b.AVI",
    ]


def test_discovery_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="dataset directory"):
        discover_videos(tmp_path / "missing")


def test_selects_candidates_across_complete_sorted_collection() -> None:
    paths = [Path(f"clip-{index:03}.avi") for index in range(20)]

    assert select_evenly_spaced(paths, count=5) == [
        Path("clip-000.avi"),
        Path("clip-004.avi"),
        Path("clip-009.avi"),
        Path("clip-014.avi"),
        Path("clip-019.avi"),
    ]


def test_selection_returns_all_paths_when_count_exceeds_collection() -> None:
    paths = [Path("a.avi"), Path("b.avi")]

    assert select_evenly_spaced(paths, count=10) == paths


@pytest.mark.parametrize("count", [0, -1])
def test_selection_rejects_non_positive_count(count: int) -> None:
    with pytest.raises(ValueError, match="count"):
        select_evenly_spaced([Path("a.avi")], count=count)


class FakeCapture:
    def __init__(self, *, opened: bool = True, readable: bool = True) -> None:
        self.opened = opened
        self.readable = readable
        self.released = False
        self.positions: list[int] = []
        self.properties = {
            1: 25.0,
            2: 100,
            3: 320,
            4: 240,
        }

    def isOpened(self) -> bool:  # noqa: N802 - mirrors OpenCV
        return self.opened

    def get(self, property_id: int) -> float:
        return float(self.properties[property_id])

    def set(self, _: int, frame_index: int) -> bool:
        self.positions.append(frame_index)
        return True

    def read(self) -> tuple[bool, object | None]:
        return self.readable, object() if self.readable else None

    def release(self) -> None:
        self.released = True


def install_fake_cv2(
    monkeypatch: pytest.MonkeyPatch, capture: FakeCapture
) -> None:
    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda _: capture,
        CAP_PROP_FPS=1,
        CAP_PROP_FRAME_COUNT=2,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_POS_FRAMES=5,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)


def test_inspects_metadata_and_decodes_start_middle_and_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "clip.avi"
    video_path.write_bytes(b"video")
    capture = FakeCapture()
    install_fake_cv2(monkeypatch, capture)

    metadata = inspect_video(video_path)

    assert metadata == VideoMetadata(
        path=video_path,
        size_bytes=5,
        opened=True,
        fps=25.0,
        frame_count=100,
        width=320,
        height=240,
        duration_seconds=4.0,
        sample_frames_requested=3,
        sample_frames_decoded=3,
    )
    assert capture.positions == [0, 49, 99]
    assert capture.released is True


def test_reports_unopenable_video_and_releases_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "broken.avi"
    video_path.touch()
    capture = FakeCapture(opened=False)
    install_fake_cv2(monkeypatch, capture)

    metadata = inspect_video(video_path)

    assert metadata.opened is False
    assert metadata.sample_frames_decoded == 0
    assert capture.released is True


def test_writes_reproducible_inventory_csv(tmp_path: Path) -> None:
    output_path = tmp_path / "reports" / "inventory.csv"
    metadata = VideoMetadata(
        path=Path("video/clip.avi"),
        size_bytes=1000,
        opened=True,
        fps=25.0,
        frame_count=100,
        width=320,
        height=240,
        duration_seconds=4.0,
        sample_frames_requested=3,
        sample_frames_decoded=3,
    )

    write_inventory_csv(output_path, [metadata])

    with output_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert rows == [
        {
            "path": "video/clip.avi",
            "size_bytes": "1000",
            "opened": "True",
            "fps": "25.0",
            "frame_count": "100",
            "width": "320",
            "height": "240",
            "duration_seconds": "4.0",
            "sample_frames_requested": "3",
            "sample_frames_decoded": "3",
        }
    ]

