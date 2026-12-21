import csv
from pathlib import Path

from traffic_vision.models import VehicleResult
from traffic_vision.output import RESULT_COLUMNS, write_results_csv


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_writes_exact_required_schema_and_values(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "results.csv"
    results = [
        VehicleResult("car", "KA01AB1234", 0.4),
        VehicleResult("motorcycle", "", 1.7),
    ]

    write_results_csv(output_path, results)

    with output_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        assert reader.fieldnames == list(RESULT_COLUMNS)

    assert read_csv(output_path) == [
        {
            "vehicle_class": "car",
            "plate_text": "KA01AB1234",
            "first_seen_seconds": "0.4",
        },
        {
            "vehicle_class": "motorcycle",
            "plate_text": "",
            "first_seen_seconds": "1.7",
        },
    ]


def test_empty_results_still_write_header(tmp_path: Path) -> None:
    output_path = tmp_path / "results.csv"

    write_results_csv(output_path, [])

    assert output_path.read_text(encoding="utf-8") == (
        "vehicle_class,plate_text,first_seen_seconds\n"
    )

