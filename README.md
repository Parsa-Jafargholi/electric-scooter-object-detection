# Electric Scooter Object Detection — YOLOv9 vs. YOLO12

A computer vision research project for detecting fallen and upright rental e-scooters in street scenes. It extends my [parking classification project](https://github.com/Parsa-Jafargholi/electric-scooter-parking-classification) from whole-image classification to bounding-box detection, with a focus on pedestrian accessibility and human-reviewed alerts.

[Notebook](notebooks/scooter_object_detection.ipynb) · [Dataset setup](data/README.md) · [Experiment results (CSV)](results/experiment_summary.csv)

![Scooter detection workflow from 392 annotated street photos through grouped splitting and YOLO model selection to held-out test results](assets/scooter-object-detection-overview.webp)

## Highlights

- 392 manually annotated photographs, 772 bounding boxes and two object classes.
- Group-aware splitting eliminated overlap among recorded scooter IDs between training and test (24 overlapping IDs in the original random split).
- YOLOv9s with additional offline augmentation was selected by validation mAP50–95 (69.9%). On the Colab group-based test set: **87.6% mAP50, 70.3% mAP50–95, 90.5% fallen recall and 75.5% fallen precision**.
- Local WSL2 experiments reproduced the validation model ranking and ran faster than Colab on the tested hardware.

## Dataset and leakage control

313 images from the earlier project (228 suitable, 85 fallen) were supplemented with 82 new photographs collected in Liverpool and Salford. SHA-256 checks of files and orientation-corrected RGB pixels found no exact duplicates. Three unclear images were removed. Every visible scooter was annotated in Roboflow using YOLO bounding boxes: class 0 fallen, class 1 upright.

| Partition | Images | Fallen boxes | Upright boxes |
|---|---:|---:|---:|
| Train | 272 | 145 | 313 |
| Validation | 61 | 41 | 126 |
| Test | 59 | 21 | 126 |
| Total | 392 | 207 | 565 |

The 82 new photographs had no recorded scooter IDs and were assigned to training. Group isolation reduces known leakage but does not establish independence for unrecorded scooters or all locations. Extra Roboflow augmentation produced 811 training images using horizontal flips and ±15% brightness; validation and test were unchanged and augmented source membership was checked.

## Experimental design

COCO-pretrained YOLOv9s and YOLO12s were fine-tuned using Ultralytics. After two-epoch smoke checks, each configuration was trained for 30 epochs at 640 px, batch 16, seed 0, AdamW (automatic optimizer selection), mixed precision and `close_mosaic=0`. Standard Ultralytics online augmentation remained enabled. Checkpoints were selected using validation fitness; the final configuration was selected by validation mAP50–95.

## Effect of the dataset split

| Model | Random test mAP50–95 | Group-based test mAP50–95 |
|---|---:|---:|
| YOLOv9s | 77.2% | 67.5% |
| YOLO12s | 74.1% | 64.5% |

The approximately ten-point drop illustrates the risk of optimistic evaluation with repeated photographs. The test sets differ, so the entire drop cannot be attributed to leakage alone.

## Detection results

All four group-based runs use the same real validation and test partitions (Colab).

| Model | Setup | Val mAP50–95 | Test mAP50 | Test mAP50–95 | Fallen recall | Fallen precision |
|---|---|---:|---:|---:|---:|---:|
| YOLOv9s | Baseline | 62.2% | 88.1% | 67.5% | 76.2% | 85.5% |
| **YOLOv9s** | **Augmented** | **69.9%** | 87.6% | **70.3%** | **90.5%** | 75.5% |
| YOLO12s | Baseline | 58.3% | 82.1% | 64.5% | 77.2% | 73.0% |
| YOLO12s | Augmented | 65.7% | 84.6% | 69.8% | 78.9% | **89.2%** |

![Group-based detection metrics](assets/model_comparison.png)

YOLOv9s augmented is preferred for the proposed screening use case because missed fallen scooters are more consequential than alerts requiring staff review. The reported recall corresponds approximately to 19 of 21 fallen objects at the metric operating point; the saved low-confidence confusion matrix uses a different evaluation procedure and should not be treated as the same count. Crowded scenes and overlapping scooters remain challenging.

## Cloud vs. local GPU

The report compares Google Colab (Tesla T4) with Ubuntu 24.04 / WSL2 (RTX 4060 Laptop GPU). These are recorded measurements, not new benchmarks.

| Run | Colab train (min) | Local train (min) | Colab inference (ms/img) | Local inference (ms/img) | Local test mAP50–95 |
|---|---:|---:|---:|---:|---:|
| YOLOv9s baseline | 4.4 | 2.5 | 11.3 | 4.7 | 65.7% |
| YOLO12s baseline | 5.6 | 2.8 | 9.7 | 5.4 | 59.0% |
| YOLOv9s augmented | 11.5 | 5.8 | 10.0 | 4.7 | 74.5% |
| YOLO12s augmented | 11.6 | 6.9 | 9.8 | 5.4 | 68.0% |

![Recorded training times](assets/training_time.png)

Local training was about 1.7–2.0× faster. Results differ across hardware, CUDA builds and data-loading configurations. The supplied notebook is the Colab experiment log; the separate local notebook and environment lockfile referenced in the report were not supplied and are not included.

## Reproducing the experiments

Open `notebooks/scooter_object_detection.ipynb` in Google Colab. Install the listed dependencies if needed, mount your Google Drive, supply the private source archives and labels, and provide authorised Roboflow access when prompted. See [data setup](data/README.md). GPU training is required for the original `device=0` commands. The saved notebook retains numerical results and selected quantitative plots; source-photo previews are omitted. No models were retrained during portfolio preparation.

## Limitations and future work

- Only 21 fallen test boxes; one missed box changes recall by approximately 4.8 percentage points.
- Single training seed, one scooter model, limited locations and handheld camera viewpoints rather than a deployed fixed camera.
- Offline augmentation increased the number of optimisation steps at fixed epochs; this comparison does not isolate augmentation from training budget.
- Leaning and improper placement are excluded. Future work should add new locations and viewpoints, repeated seeds and matched update budgets.
- Not a production enforcement system. Staff review and privacy safeguards are necessary.

## Repository layout

```text
notebooks/scooter_object_detection.ipynb
assets/                         # Aggregate performance charts
results/experiment_summary.csv   # Reported metrics and timings
data/README.md                   # Private input requirements
requirements.txt
.gitignore
```

## Technology and references

Python, PyTorch, Ultralytics, Roboflow, pandas, Matplotlib, Google Colab and Ubuntu/WSL2.

- [YOLOv9 paper](https://arxiv.org/abs/2402.13616)
- [YOLOv12 paper](https://arxiv.org/abs/2502.12524)
- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [Leakage and reproducibility](https://doi.org/10.1016/j.patter.2023.100804)

Results are transcribed from the supplied coursework report (Tables 1, 5–7) and saved Colab notebook. The coursework report itself, raw photographs, label files, checkpoints and credentials are not distributed. The report acknowledges Claude assistance with parts of the local Linux setup and debugging.
