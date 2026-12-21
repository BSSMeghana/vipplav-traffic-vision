from pathlib import Path

import pytest

from traffic_vision.cli import build_parser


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

