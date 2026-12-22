# Traffic Vision Pipeline

A reproducible computer-vision pipeline that detects and tracks vehicles in a
traffic video and writes one row per unique vehicle to `results.csv`. Vehicle
tracking is implemented; number-plate reading is the next pipeline stage.

## Required output

```csv
vehicle_class,plate_text,first_seen_seconds
car,KA01AB1234,0.4
motorcycle,,1.7
```

Supported classes are `car`, `motorcycle`, `bus`, and `truck`.

## Current pipeline

```text
video → YOLO26n vehicle detection → ByteTrack → track aggregation → results.csv
```

The detector processes only COCO IDs 2, 3, 5, and 7, corresponding to the four
required vehicle classes. Repeated observations with the same ByteTrack ID are
combined into one result using confidence-weighted class voting.

## Run

```bash
python run_pipeline.py --input INPUT_VIDEO --output results.csv
```

Useful options:

```text
--model MODEL          default: yolo26n.pt
--confidence FLOAT     default: 0.25
--device DEVICE        examples: 0, cpu; default: automatic selection
```

The first real run downloads the public model weights. Complete Kaggle, Colab,
and testing commands are in [setup.md](setup.md).

## Repository layout

```text
.
├── evaluation/          Evaluation labels and documentation
├── notebooks/           Kaggle development notebooks
├── src/traffic_vision/  Reusable pipeline package
├── tests/               Unit and integration tests
├── PROJECT_SCOPE.md     Locked assumptions and non-goals
├── inspect_dataset.py   Reproducible video quality inspection
├── run_pipeline.py      Command-line entry point
└── setup.md             Reproduction instructions
```

## Current limitation

`plate_text` is intentionally empty until the plate-detection and OCR stage is
implemented. Tracking IDs can also fragment after long occlusions, causing one
physical vehicle to appear more than once.

## Evaluation data preparation

`inspect_dataset.py` discovers legacy AVI files, selects deterministic candidates
across the full collection, verifies frame decoding, and writes a metadata CSV.
This keeps evaluation-video selection reviewable without committing source
videos to GitHub.

