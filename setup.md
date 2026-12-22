# Setup and reproduction

These commands install and run the vehicle detection and tracking stage. The
number-plate stage will be added without changing the public command.

## Target environment

- Python 3.10 or newer
- NVIDIA T4 GPU when available
- No API keys
- No mounted Google Drive
- Internet access during dependency and public-weight installation

## Fresh Google Colab

Enable a T4 GPU under **Runtime → Change runtime type**, then run:

```bash
git clone https://github.com/BSSMeghana/vipplav-traffic-vision
cd vipplav-traffic-vision
python -m pip install -e .
python run_pipeline.py --input /content/input.mp4 --output /content/results.csv
```

Replace the repository URL after the GitHub repository is created. Upload the
input video to `/content/input.mp4`, or pass its actual path through `--input`.

The required output from this example is `/content/results.csv`.

## Kaggle

Create a GPU notebook, add a licensed traffic-video dataset, and run:

```bash
git clone https://github.com/BSSMeghana/vipplav-traffic-vision
cd vipplav-traffic-vision
python -m pip install -e .
python run_pipeline.py \
  --input /kaggle/input/YOUR_DATASET/video.mp4 \
  --output /kaggle/working/results.csv
```

Kaggle input datasets are read-only. Write results beneath `/kaggle/working`.

## Kaggle evaluation-video inspection

The Highway Traffic Videos Dataset contains 254 legacy AVI clips. Inspect ten
deterministically spaced candidates before choosing development and held-out
evaluation clips:

```bash
python inspect_dataset.py \
  --input /kaggle/input/datasets/aryashah2k/highway-traffic-videos-dataset/video \
  --output /kaggle/working/video_inventory.csv \
  --sample-count 10
```

The command checks the first, middle, and final frame of every selected clip and
writes resolution, FPS, duration, and decode results to
`/kaggle/working/video_inventory.csv`. It does not modify the read-only source
videos.

## Pipeline options

```bash
python run_pipeline.py \
  --input INPUT_VIDEO \
  --output results.csv \
  --model yolo26n.pt \
  --confidence 0.25 \
  --device 0
```

Omit `--device` to let Ultralytics choose the available GPU or CPU. The first
run downloads `yolo26n.pt`; no API key is required.

## Development and verification

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest --cov=traffic_vision --cov-report=term-missing
ruff check src tests run_pipeline.py
```

The unit suite mocks ML and video dependencies, so it does not download weights
or require a GPU. A real-video Kaggle smoke test is still required before final
submission.

## Output contract

The file passed to `--output` is created with exactly these columns:

```text
vehicle_class,plate_text,first_seen_seconds
```

At the current stage, `plate_text` is empty. The file still contains its header
when no supported vehicles are tracked.

