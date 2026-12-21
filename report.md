# 1. Summary

Pending implementation and evaluation.

# 2. Data

Pending dataset selection and licence verification.

# 3. Approach

The current vehicle stage streams the input through the pretrained YOLO26n
COCO detector using Ultralytics 8.4.250 and ByteTrack. Inference is restricted
to the COCO car, motorcycle, bus, and truck classes. Observations sharing a
tracking ID are aggregated into one vehicle; confidence-weighted voting chooses
the track-level class, and the earliest frame divided by the video FPS gives
`first_seen_seconds`. Plate detection and OCR are not implemented yet.

# 4. Results

| What you measured | Result | How many items | On which data |
|---|---:|---:|---|
| Pending | Pending | Pending | Pending |

# 5. Where it fails

Pending evaluation.

# 6. What you cut or did not finish, and why

At the current checkpoint, plate detection, OCR, real-video evaluation, and the
final Colab compatibility run remain unfinished.

# 7. How to reproduce your results

See [setup.md](setup.md). Exact commands will be added after validation.

