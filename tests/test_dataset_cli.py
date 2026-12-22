from pathlib import Path

import pytest

from traffic_vision import dataset_cli
from traffic_vision.dataset_inspection import VideoMetadata


def test_dataset_cli_inspects_candidates_and_reports_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "video"
    input_path.mkdir()
    videos = [input_path / "a.avi", input_path / "b.avi"]
    output_path = tmp_path / "inventory.csv"
    for path in videos:
        path.touch()

    def fake_inspect(path: Path) -> VideoMetadata:
        return VideoMetadata(
            path=path,
            size_bytes=0,
            opened=True,
            fps=25.0,
            frame_count=100,
            width=320,
            height=240,
            duration_seconds=4.0,
            sample_frames_requested=3,
            sample_frames_decoded=3,
        )

    monkeypatch.setattr(dataset_cli, "inspect_video", fake_inspect)

    exit_code = dataset_cli.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--sample-count",
            "2",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()
    output = capsys.readouterr().out
    assert "Discovered videos: 2" in output
    assert "Fully decodable candidates: 2" in output


def test_dataset_cli_reports_when_no_matching_videos_exist(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = dataset_cli.main(
        [
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "inventory.csv"),
        ]
    )

    assert exit_code == 2
    assert "no matching video files" in capsys.readouterr().err

