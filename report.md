# Traffic Vision Assessment Report

## 1. Summary

YOLO26n, ByteTrack, a fine-tuned plate detector and EasyOCR produce one CSV row per track.
Five held-out videos yielded 249 vehicle tracks and two non-empty, unverified plate strings (0.8% coverage).
Plate detection on the image validation split reached 0.944 mAP50.
The full repository CLI completed a Kaggle development run with 93 tracks and two non-empty plate strings.

## 2. Data

| Source and licence | Preparation and use |
|---|---|
| [HWID12, Landry Kezebou (Kaggle)](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset). Listing says © original authors; explicit reuse permission has not been verified. | Sampled 20 of 1,112 normal-traffic videos, selected seven 720p/1080p clips (6–12 seconds) by visibility, then fixed a two-video development and five-video evaluation split. |
| [Vehicle Number Plate Dataset (Kaggle)](https://www.kaggle.com/datasets/kandatiharshavardhan/vechicle-number-plate-dataset), [Augmented Startups, Roboflow version 2](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as identified by its YAML. | Preserved 18,528 train, 1,765 validation and 882 test images. Corrected YAML paths, verified image/label pairs and annotation format (21,941 boxes, 18 empty labels, zero format errors). Fine-tuned on training images and measured detection on validation images. |
| [Highway Traffic Videos Dataset, Arya Shah (Kaggle)](https://www.kaggle.com/datasets/aryashah2k/highway-traffic-videos-dataset), CC0 as displayed by Kaggle. | Inspected 10 of 254 legacy AVI clips and ran a preliminary experiment on two. Rejected for final evaluation because 320×240 resolution and distant or occluded vehicles prevented reliable manual annotation. |
| [License Plate Recognition for Red-Light Violation (Kaggle)](https://www.kaggle.com/datasets/farzadnekouei/license-plate-recognition-for-red-light-violation), licence unverified. | Previewed as a candidate and excluded from training and final evaluation because its two versions show the same underlying scene. |

Dataset footage and plate images are omitted from this repository. The plate
training dataset supplies bounding boxes but no text transcriptions. HWID12 is
publicly accessible through Kaggle, but its copyright notice does not establish
a permissive licence. That remains an unresolved data-use limitation.

## 3. Approach

- Pretrained YOLO26n detects COCO car, motorcycle, bus and truck classes at a
  confidence threshold of 0.25. A small pretrained detector avoids training
  vehicle classes from scratch within the compute budget.
- ByteTrack associates detections across frames. A track yields one row, its
  class is aggregated across observations, and its first detected frame divided
  by video FPS supplies `first_seen_seconds`.
- A separate YOLO26n checkpoint fine-tuned for one epoch detects plate boxes at
  confidence 0.40, every third frame. Plates with at least 80% containment in a
  vehicle box can be associated with that track.
- EasyOCR reads enlarged plate crops. Results are normalized to uppercase
  alphanumeric strings of 5–8 characters, with confidence at least 0.30.
  Repeated readings or a single reading of at least 0.40 determine the final
  selection. Insufficient evidence yields empty text.
- The repository CLI supports the combined pipeline using the bundled trained
  weights. The original Kaggle implementation is preserved in the reproduction
  notebook, since the CLI adaptation differs slightly in class voting and
  plate association.

## 4. Results

| What you measured | Result | How many items | On which data |
|---|---:|---:|---|
| Plate detector precision | 0.965 | 1,765 images, 1,840 boxes | Plate validation split, best checkpoint |
| Plate detector recall | 0.912 | 1,765 images, 1,840 boxes | Plate validation split |
| Plate detector mAP50 | 0.944 | 1,765 images, 1,840 boxes | Plate validation split |
| Plate detector mAP50–95 | 0.583 | 1,765 images, 1,840 boxes | Plate validation split |
| Predicted vehicle tracks | 249 | 5 clips, 1,263 frames | HWID12 evaluation split |
| Non-empty OCR coverage | 2/249 (0.8%) | 249 predicted tracks | HWID12 evaluation split |

### Video runs on Kaggle T4

| Split | Video | Frames | Vehicle tracks | Non-empty plate strings | Runtime (s) |
|---|---|---:|---:|---:|---:|
| Development | negative_samples_1050.mp4 | 228 | 93 | 2 | 20.06 |
| Development | negative_samples_155.mp4 | 166 | 65 | 3 | 7.67 |
| Evaluation | negative_samples_260.mp4 | 351 | 44 | 1 | 8.38 |
| Evaluation | negative_samples_471.mp4 | 107 | 48 | 0 | 3.06 |
| Evaluation | negative_samples_523.mp4 | 224 | 76 | 1 | 8.25 |
| Evaluation | negative_samples_788.mp4 | 364 | 33 | 0 | 7.25 |
| Evaluation | negative_samples_893.mp4 | 217 | 48 | 0 | 21.52 |

Detector metrics measure bounding-box accuracy on the plate image dataset.
Vehicle tracks and OCR coverage are model outputs without manual ground truth.
Neither counting accuracy nor exact plate transcription accuracy was measured.

After integrating the combined pipeline into the CLI, a Kaggle run on
`negative_samples_1050.mp4` completed all 228 frames with 75 car, 1 motorcycle,
0 bus and 17 truck tracks, two non-empty plate strings and all three required
CSV columns. The existing test suite passed all 81 tests on Kaggle earlier in
development and again locally after preparing the submission.

## 5. Where it fails

- A container truck was labelled as a bus in a development tracking preview.
  Similar silhouettes and COCO class boundaries can cause this error.
- The plate detector sometimes enclosed an entire vehicle rear, a van's printed
  panel or a bicycle rack. Small highway plates and the different training
  camera angles cause missed and inaccurate detections.
- Tesseract returned mostly blank or very short fragments. EasyOCR improved
  coverage but produced substitutions and other incorrect characters on blurred
  crops. Three of the five evaluation clips produced no non-empty plate text.
- Dense traffic, occlusion and tracker ID changes can split one physical vehicle
  into multiple tracks. A fixed-camera scene can contain many vehicles at time
  zero. The resulting counts are estimates of distinct tracker IDs.

## 6. What you cut or did not finish, and why

To fit the assessment deadline, I limited plate fine-tuning to one epoch and
the final video sample to five clips. I did not complete manual vehicle counts,
plate transcriptions, character-level OCR accuracy, duplicate-track correction,
longer training, or a full plate-image test-split evaluation. A full fresh Colab
run remains unverified; the combined CLI was successfully exercised in Kaggle.
HWID12's explicit reuse permission also remains unresolved.

## 7. How to reproduce your results

Follow [setup.md](setup.md) for the fresh-Colab pipeline command, with the
committed plate checkpoint and the supplied input video. The command writes
`/content/results.csv` with `vehicle_class`, `plate_text` and
`first_seen_seconds`. No Drive mount or API key is needed.

Use [evaluation/reproduce.ipynb](evaluation/reproduce.ipynb) to rerun validation
and the original fixed video experiment on Kaggle. Compare to the recorded
aggregate CSVs in `evaluation/`. The original ZIP also contains individual
evaluation result files; the public repository contains only aggregate metrics
and no video or plate images.
