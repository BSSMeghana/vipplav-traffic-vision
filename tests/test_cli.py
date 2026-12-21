from pathlib import Path

import pytest

from traffic_vision import cli
from traffic_vision.cli import build_parser
from traffic_vision.pipeline import PipelineSummary


def test_parses_required_and_optional_cli_arguments() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "--input",
            "traffic.mp4",
            "--output",
            "custom.csv",
            "--model",
            "custom.pt",
            "--confidence",
            "0.4",
            "--device",
            "cpu",
        ]
    )

    assert arguments.input == Path("traffic.mp4")
    assert arguments.output == Path("custom.csv")
    assert arguments.model == "custom.pt"
    assert arguments.confidence == 0.4
    assert arguments.device == "cpu"


def test_cli_requires_input_path() -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_main_prints_pipeline_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = PipelineSummary(
        frames_processed=10,
        vehicles_found=2,
        counts={"car": 1, "motorcycle": 0, "bus": 1, "truck": 0},
        output_path=Path("results.csv"),
    )
    monkeypatch.setattr(cli, "process_video", lambda **_: summary)

    exit_code = cli.main(["--input", "traffic.mp4"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Processed 10 frames" in output
    assert "Unique vehicles: 2" in output
    assert "Results written to results.csv" in output


def test_main_returns_error_code_for_invalid_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(**_: object) -> PipelineSummary:
        raise FileNotFoundError("input video does not exist: missing.mp4")

    monkeypatch.setattr(cli, "process_video", fail)

    exit_code = cli.main(["--input", "missing.mp4"])

    assert exit_code == 2
    assert "error: input video does not exist" in capsys.readouterr().err

