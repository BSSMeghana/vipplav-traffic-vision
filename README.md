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
video → YOLO26n + ByteTrack → plate detector → vehicle association → EasyOCR → results.csv
```

The CLI detector processes only COCO IDs 2, 3, 5, and 7, corresponding to the
four vehicle classes. Pass `--plate-model` to enable plate detection,
association, EasyOCR, and track-level OCR consensus. Without it, the backward
compatible vehicle-only mode leaves `plate_text` empty. The trained plate
weights are included in `models/license_plate_detector.pt`. See [setup.md](setup.md).

## Run

```bash
python run_pipeline.py \
  --input INPUT_VIDEO \
  --output results.csv \
  --plate-model models/license_plate_detector.pt
```

Useful options:

```text
--model MODEL          default: yolo26n.pt
--confidence FLOAT     default: 0.25
--device DEVICE        examples: 0, cpu; default: automatic selection
--plate-model PATH     enable plate detection and OCR
--plate-stride INTEGER run plate detection every N frames; default: 3
```

The first real run downloads the public model weights. Complete Kaggle, Colab,
and testing commands are in [setup.md](setup.md).

## Repository layout

```text
.
├── evaluation/          Reproduction notebook and recorded metrics
├── models/              Fine-tuned plate detector weights
├── notebooks/           Kaggle development notebooks
├── src/traffic_vision/  Reusable pipeline package
├── tests/               Unit and integration tests
├── PROJECT_SCOPE.md     Locked assumptions and non-goals
├── inspect_dataset.py   Reproducible video quality inspection
├── run_pipeline.py      Command-line entry point
└── setup.md             Reproduction instructions
```

## Kaggle experiment and limitations

The plate detector trained for one epoch reached validation mAP50 0.944 on the
plate image dataset. The Kaggle experiment produced two non-empty OCR strings
across five HWID12 evaluation videos. Those strings were not manually
verified. Tracking IDs can fragment after occlusion, and model counts have not
been compared with manual ground truth. See [report.md](report.md) for results.

## Evaluation data preparation

The original low-resolution AVI inspection is available through
`inspect_dataset.py`. For the final HWID12 experiment, see
[evaluation/reproduce.ipynb](evaluation/reproduce.ipynb) for the fixed split,
configuration and reproduction steps. The source videos and plate images are
not distributed in the repository.

