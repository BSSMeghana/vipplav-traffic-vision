# Traffic Vision Assessment Report

## Summary

The project contains a vehicle detection and tracking CLI with an optional
number-plate detection and OCR mode. Kaggle results demonstrate the combined
pipeline on two development and five held-out videos.

The pipeline uses YOLO26n for vehicle detection, ByteTrack for track IDs, a
fine-tuned YOLO26n model for plate detection, and EasyOCR for attempted plate
text recognition. It writes one CSV row per tracker ID with
`vehicle_class`, `plate_text`, and `first_seen_seconds`.

## Data

| Dataset | Use | Notes |
|---|---|---|
| HWID12 negative samples | Development and held-out video evaluation | Seven selected videos: two development and five evaluation; selected clips are 720p or 1080p and approximately 6–12 seconds long. |
| Vehicle Number Plate Dataset (Roboflow) | Plate detector training and validation | 18,528 train, 1,765 validation, and 882 test images; 21,941 labelled boxes and 18 empty-label background images. Dataset metadata identifies CC BY 4.0. |
| Highway Traffic Videos Dataset | Rejected initial candidate | Sampled videos were 320×240 with distant or occluded vehicles, so this dataset was not used for the final video evaluation. |

The source videos and dataset images are not included in this repository.
Attribute the plate dataset to the original Roboflow project linked from its
`data.yaml`. The HWID12 dataset page lists its files as © original authors;
this project does not redistribute those videos.

## Approach

1. Detect COCO vehicle classes (car, motorcycle, bus, truck) with YOLO26n.
2. Track detections with ByteTrack and aggregate observations by track ID.
3. Detect plate boxes with a YOLO26n model fine-tuned for one epoch on the
   plate dataset.
4. Associate plate boxes with containing vehicle boxes.
5. Run EasyOCR on plate crops sampled every three frames and retain a
   confidence-weighted consensus when evidence passes basic length/confidence
   filters.
6. Write the requested three-column CSV.

## Results

### Plate detector validation

| Metric | Result | Split |
|---|---:|---|
| Precision | 0.965 | Plate dataset validation |
| Recall | 0.912 | Plate dataset validation |
| mAP50 | 0.944 | Plate dataset validation |
| mAP50–95 | 0.583 | Plate dataset validation |

These measure plate bounding-box detection, not OCR character accuracy or
vehicle tracking accuracy. Training ran for one epoch as a time-limited smoke
baseline.

### HWID12 video runs

| Split | Video | Frames | Vehicle tracks | Non-empty plate strings | Runtime (s) |
|---|---|---:|---:|---:|---:|
| Development | negative_samples_1050.mp4 | 228 | 93 | 2 | 20.06 |
| Development | negative_samples_155.mp4 | 166 | 65 | 3 | 7.67 |
| Evaluation | negative_samples_260.mp4 | 351 | 44 | 1 | 8.38 |
| Evaluation | negative_samples_471.mp4 | 107 | 48 | 0 | 3.06 |
| Evaluation | negative_samples_523.mp4 | 224 | 76 | 1 | 8.25 |
| Evaluation | negative_samples_788.mp4 | 364 | 33 | 0 | 7.25 |
| Evaluation | negative_samples_893.mp4 | 217 | 48 | 0 | 21.52 |

The five evaluation clips yielded 249 tracker IDs and two non-empty OCR strings.
The OCR strings were not manually verified and must be treated as uncertain
attempts, not ground-truth plate reads. Vehicle counts are tracker outputs and
were not compared with manual ground truth.

## Limitations

- OCR coverage is low: two non-empty strings across five evaluation clips.
- OCR output can contain incorrect characters; no character-level accuracy
  claim is made.
- Plate and vehicle detector false positives or missed detections remain.
- COCO classes can confuse vans, buses, and trucks.
- ByteTrack can fragment identities, especially in dense traffic or occlusion;
  track counts are not manually validated counts.
- The plate detector was trained for one epoch only to fit the assessment
  deadline.
- The combined CLI path has been added after Kaggle experimentation and still
  needs a fresh Colab run with the trained weights to confirm packaging.

## Reproduction

Run the Kaggle notebook with the HWID12 and plate datasets attached, using the
fixed `hwid12_video_split.csv`. The notebook outputs include per-video result
CSVs, evaluation summary, and the trained plate detector weights. Download the
generated `vipplav_submission_artifacts.zip` from Kaggle outputs.

The CLI runs vehicle tracking and can enable plate detection/OCR when supplied
with the fine-tuned detector weights:

```bash
python -m pip install -e .
pytest -q
python run_pipeline.py \
  --input INPUT_VIDEO \
  --output results.csv \
  --plate-model PATH_TO_LICENSE_PLATE_DETECTOR
```

The `--output` path receives the required three-column CSV. The Kaggle trained
weights must be available separately as described in [setup.md](setup.md). A
fresh Colab run is still needed to confirm the complete CLI in the assessor's
environment.
