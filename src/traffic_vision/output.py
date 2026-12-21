"""Write final vehicle records using the assessment's exact CSV contract."""

import csv
from collections.abc import Iterable
from pathlib import Path

from traffic_vision.models import VehicleResult

RESULT_COLUMNS = ("vehicle_class", "plate_text", "first_seen_seconds")


def write_results_csv(
    output_path: str | Path, results: Iterable[VehicleResult]
) -> None:
    """Write vehicle results and create the destination directory if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=RESULT_COLUMNS,
            lineterminator="\n",
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "vehicle_class": result.vehicle_class,
                    "plate_text": result.plate_text,
                    "first_seen_seconds": result.first_seen_seconds,
                }
            )

