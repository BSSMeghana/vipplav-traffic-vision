# Setup and reproduction

This file will contain the exact commands used by evaluators in a fresh Google
Colab session. Commands are intentionally marked as pending until their pinned
dependencies and model downloads have been verified in both Kaggle and Colab.

## Target environment

- Python 3.10 or newer
- NVIDIA T4 GPU when available
- No API keys
- No mounted Google Drive
- Internet access during dependency and public-weight installation

## Planned pipeline command

```bash
python run_pipeline.py --input /content/input.mp4 --output /content/results.csv
```

The required output for this example will be written to
`/content/results.csv`.

## Verification commands

```bash
pytest
```

Installation and evaluation commands will be added after the first working
vertical slice is validated.

