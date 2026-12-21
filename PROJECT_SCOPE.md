# Traffic Vision Pipeline — Locked Scope

## Goal

Build a reproducible command-line pipeline that accepts one traffic video and
writes `results.csv` with one row per unique supported vehicle.

Required output columns, in this exact order:

```text
vehicle_class,plate_text,first_seen_seconds
```

## Supported vehicles

Only these normalized classes are included:

- `car`
- `motorcycle`
- `bus`
- `truck`

People, bicycles, trains, and other detected objects are ignored.

## Counting and tracking assumptions

- Every unique supported vehicle visible in the video is counted; no virtual
  counting line is used.
- A tracker ID is treated as a unique vehicle during normal processing.
- Repeated detections belonging to the same tracker ID produce one CSV row.
- The final vehicle class is chosen using confidence-weighted voting over the
  track instead of trusting a single frame.
- `first_seen_seconds` is calculated as `first_frame_index / video_fps`.
- Vehicles already visible in the first frame may have a first-seen time of
  `0.0` seconds.

## Plate-reading assumptions

- Plate detection and OCR are attempted on multiple useful frames from each
  vehicle track.
- OCR candidates are normalized to uppercase alphanumeric text.
- The final plate is selected using confidence-weighted consensus across the
  saved observations.
- If no reliable reading is available, `plate_text` is left empty.
- The pipeline does not invent or manually complete uncertain plate text.
- Country-specific plate-format correction is out of scope unless the chosen
  evaluation data supports one clearly documented format.

## Runtime contract

The primary interface will be:

```bash
python run_pipeline.py --input INPUT_VIDEO --output results.csv
```

The implementation may be developed and evaluated in Kaggle, but it must also:

- run in a fresh free Google Colab session with a T4 GPU;
- require no API keys or mounted Google Drive;
- accept arbitrary input and output paths;
- download only public model weights and dependencies;
- complete a short-video run within 20 minutes; and
- write a valid CSV even when no supported vehicles are detected.

## Planned technical approach

- Vehicle detection: pretrained YOLO model.
- Multi-object tracking: ByteTrack.
- Plate localization: public pretrained licence-plate detector.
- OCR: local open-source OCR model, with no external service.
- Video and image processing: OpenCV.
- Evaluation: pandas and scikit-learn where useful.
- Unit tests: pytest.

The vehicle baseline is currently locked to `yolo26n.pt`, Ultralytics 8.4.250,
and `bytetrack.yaml`. It still requires a real-video Kaggle and Colab smoke test
before final submission.

## Evaluation targets

The evaluation script will reproduce at least:

- true and predicted vehicle count for each supported class;
- absolute count error for each class;
- mean absolute count error across the four classes;
- OCR coverage on legible plates;
- exact plate-text match rate on legible plates; and
- the number of evaluated vehicles and legible plates used as denominators.

The report will also document qualitative examples of missed detections,
duplicate tracks, class confusion, incorrect plate association, and OCR errors.

## Non-goals for the take-home version

- Training a vehicle detector from scratch.
- Building a web application, dashboard, database, or live-camera interface.
- Supporting vehicle classes outside the four required labels.
- Guaranteed recognition of every visible plate.
- Optimizing for real-time processing.
- Comprehensive multi-object tracking benchmark metrics.
- Supporting every national plate format.

## Definition of done

The project is complete when:

1. A fresh Colab user can follow `setup.md` without undocumented steps.
2. The pipeline accepts a video path and produces the required `results.csv`.
3. Each output row represents one unique tracked vehicle.
4. Unit tests pass.
5. The evaluation command reproduces every headline number in the report.
6. Data sources, licences, model weights, limitations, and AI assistance are
   disclosed.
7. The final tested Git commit and repository link are accessible without the
   submitter's login.

