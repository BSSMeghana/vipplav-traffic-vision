# Traffic Vision Pipeline

A computer-vision project that detects and tracks vehicles in traffic video.
The repository CLI writes one row per tracker ID to `results.csv`. An
experimental plate detection and OCR pipeline has also been run in Kaggle; see
[report.md](report.md) for its results and limitations.

## Required output

```csv
vehicle_class,plate_text,first_seen_seconds
car,KA01AB1234,0.4
motorcycle,,1.7
```

Supported classes are `car`, `motorcycle`, `bus`, and `truck`.

## Repository CLI pipeline

```text
video → YOLO26n vehicle detection → ByteTrack → track aggregation → results.csv
```

The CLI detector processes only COCO IDs 2, 3, 5, and 7, corresponding to the
four vehicle classes. Repeated observations with the same ByteTrack ID are
combined into one result using confidence-weighted class voting. The CLI does
not yet perform plate detection or OCR; its `plate_text` values remain empty.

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

## Kaggle experiment and limitations

The Kaggle notebook trained a plate detector for one epoch and ran plate
detection plus EasyOCR on two development and five held-out HWID12 videos. The
detector reached validation mAP50 0.944 on the plate image dataset, while only
two non-empty OCR strings were produced across the five evaluation videos.
Those strings were not manually verified. Tracking IDs can fragment after
occlusion, and model counts have not been compared with manual ground truth.
See [report.md](report.md) for per-video results and dataset notes.

## Evaluation data preparation

`inspect_dataset.py` discovers legacy AVI files, selects deterministic candidates
across the full collection, verifies frame decoding, and writes a metadata CSV.
This keeps evaluation-video selection reviewable without committing source
videos to GitHub.

