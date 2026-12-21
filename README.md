# Traffic Vision Pipeline

A reproducible computer-vision pipeline that detects and tracks vehicles in a
traffic video, reads visible number plates, and writes one row per unique
vehicle to `results.csv`.

## Required output

```csv
vehicle_class,plate_text,first_seen_seconds
car,KA01AB1234,0.4
motorcycle,,1.7
```

Supported classes are `car`, `motorcycle`, `bus`, and `truck`.

## Project status

The scope and assumptions are recorded in [PROJECT_SCOPE.md](PROJECT_SCOPE.md).
The implementation is being developed for Kaggle and will be verified in a
fresh Google Colab session before submission.

## Planned command

```bash
python run_pipeline.py --input INPUT_VIDEO --output results.csv
```

Complete installation, execution, testing, and evaluation instructions will be
maintained in [setup.md](setup.md).

## Repository layout

```text
.
├── evaluation/          Evaluation labels and documentation
├── notebooks/           Kaggle development notebooks
├── src/traffic_vision/  Reusable pipeline package
├── tests/               Unit and integration tests
├── PROJECT_SCOPE.md     Locked assumptions and non-goals
├── run_pipeline.py      Planned command-line entry point
└── setup.md             Reproduction instructions
```

