# Setup and reproduction

## Requirements

- Python 3.10 or newer
- NVIDIA GPU recommended (the assessment uses a free Colab T4)
- Internet access to install Python packages and download the public YOLO26n
  vehicle weights
- Internet access for EasyOCR's pretrained recognition models

The trained plate weights are committed at `models/license_plate_detector.pt`.
Cloning the repository supplies them. No Google Drive mount or credentials are
required. The first inference run automatically downloads the public vehicle
and EasyOCR weights.

## Fresh Google Colab

1. Select a T4 GPU in **Runtime → Change runtime type**.
2. Upload a short traffic video to the Colab session, for example
   `/content/input.mp4`.
3. Clone and install the repository:

```bash
!git clone https://github.com/BSSMeghana/vipplav-traffic-vision.git
%cd /content/vipplav-traffic-vision
!python -m pip install -e .
```

4. Run the combined pipeline with the bundled plate weights. Replace the input
   path if the uploaded video has a different name.

```bash
!python run_pipeline.py \
  --input /content/input.mp4 \
  --output /content/results.csv \
  --plate-model models/license_plate_detector.pt \
  --device 0
```

The output file is `/content/results.csv`. It contains exactly
`vehicle_class`, `plate_text`, and `first_seen_seconds`; `plate_text` is empty
when OCR did not produce a sufficiently confident read. Do not run the
vehicle-only command without `--plate-model` when reproducing the complete
pipeline.

## Kaggle evaluation reproduction

The Kaggle notebook used these fixed video splits:

- Development: `negative_samples_1050.mp4`, `negative_samples_155.mp4`
- Evaluation: `negative_samples_260.mp4`, `negative_samples_471.mp4`,
  `negative_samples_523.mp4`, `negative_samples_788.mp4`,
  `negative_samples_893.mp4`

Attach the HWID12 video dataset and the Vehicle Number Plate Dataset, enable
a GPU and open [evaluation/reproduce.ipynb](evaluation/reproduce.ipynb) in
Kaggle. Run the cells in order with internet enabled. The notebook uses the
bundled checkpoint to validate plate detection, then reruns the original video
experiment on the fixed split. It writes per-video CSVs and a summary beneath
`/kaggle/working/reproduction_results`. The original aggregate outputs are in
`evaluation/recorded_video_results.csv` and `evaluation/plate_training_metrics.csv`.

## CLI options

```text
--input PATH             input video (required)
--output PATH            result CSV (default: results.csv)
--model NAME_OR_PATH     vehicle detector (default: yolo26n.pt)
--confidence FLOAT       vehicle confidence (default: 0.25)
--device DEVICE          e.g. 0 or cpu (default: automatic)
--plate-model PATH       fine-tuned plate detector; enables plate/OCR stage
--plate-stride INTEGER   plate inference interval in frames (default: 3)
```

Without `--plate-model`, the CLI runs vehicle tracking only and writes empty
plate text, for backward compatibility.

## Tests

```bash
python -m pip install -e '.[dev]'
pytest -q
```
