# Final Lab

# Multi-Scale Ulcer Detection: Classical ML vs CNN vs Vision Transformer

**Author:** Osam Sami &nbsp;|&nbsp; **Course:** Computer Vision &nbsp;|&nbsp; **Semester:** 7

> Detecting diabetic foot ulcers in clinical photographs with three very different detector paradigms, and measuring honestly where each one wins and where it breaks.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Repository Layout](#2-repository-layout)
3. [Dataset and Exploratory Analysis](#3-dataset-and-exploratory-analysis)
4. [Stage 1: Classical Detector (HOG/LBP/Colour + SVM)](#4-stage-1-classical-detector-hoglbpcolour--svm)
5. [Stage 2: CNN Detector (YOLOv8s)](#5-stage-2-cnn-detector-yolov8s)
6. [Stage 3: Vision Transformer Detector (RT-DETR-L)](#6-stage-3-vision-transformer-detector-rt-detr-l)
7. [Stage 4: IoU, GIoU and NMS by Hand](#7-stage-4-iou-giou-and-nms-by-hand)
8. [Head-to-Head Comparison](#8-head-to-head-comparison)
9. [Key Findings](#9-key-findings)
10. [Limitations](#10-limitations)
11. [How to Run](#11-how-to-run)
12. [Viva Preparation](#12-viva-preparation)

---

## 1. Overview

Diabetic foot ulcers (DFU) are small, irregular wounds that appear on skin under uncontrolled clinical lighting, and they are exactly the kind of object that makes detectors struggle. Ulcers range from a few pixels across to a large part of the frame, many images contain several ulcers, and about **80% of the images contain specular glare** that looks a lot like a bright wound bed.

In this lab I built and compared three detector families on the same data, the same split and the same evaluation protocol:

| Paradigm | Model | Idea |
|---|---|---|
| Classical ML | Sliding window + HOG / LBP / colour features + SVM | Hand-crafted features, one classifier call per window |
| Deep CNN | **YOLOv8s** | Single-stage, anchor-free convolutional detector |
| Vision Transformer | **RT-DETR-L** | End-to-end transformer detector, no NMS required in the architecture |

The goal was not just to report a leaderboard. I wanted to understand **why** the numbers look the way they do: small-object behaviour, glare-induced false positives, convergence speed, and the speed/accuracy trade-off.

---

## 2. Repository Layout

```
LabFinal/
└── Multi-Scale-Ulcer-Detection/
    ├── Multi_Scale_Ulcer_Detection.ipynb   # full pipeline: data -> models -> evaluation
    ├── README.md                           # this report
    ├── Viva-QA.pdf                         # viva questions with answers
    └── assets/                             # figures, tables and JSON summaries used below
```

---

## 3. Dataset and Exploratory Analysis

Before training anything I analysed the data, because the dataset statistics explain most of the results later.

| Statistic | Value |
|---|---|
| Images | **985** |
| Ulcer bounding boxes | **1,253** |
| Mean boxes per image | 1.27 |
| Images with no ulcer | 2.34% |
| Images with 2 or more ulcers | 19.90% |
| Images with touching / overlapping ulcers | 4.26% |
| Small ulcers (area below 32x32 px) | **27.93%** |
| Median box side | 47.6 px |
| Images containing specular glare | **80.67%** |

**Split:** 686 train / 100 validation / 199 test.

### Sample images

Green boxes are ground truth, cyan pixels mark detected specular glare.

![Dataset samples](assets/dataset_samples.png)

### Size and count distributions

![Dataset statistics](assets/dataset_statistics.png)

What this tells me:

- The ulcer size distribution is right-skewed with a big mass near and below the 32 px line, so **multi-scale handling matters**. A detector that only does well on large wounds will look fine on AP_large and fail on clinically important early-stage wounds.
- Most images hold a single ulcer, but a meaningful minority hold several, some touching each other. That stresses NMS.
- Glare is present in four out of five images. A detector that cannot tell glare from wound tissue will pay for it in false positives.

---

## 4. Stage 1: Classical Detector (HOG/LBP/Colour + SVM)

The classical pipeline slides windows across the image at multiple scales, extracts HOG, LBP and colour features per window, and classifies each window with an SVM.

### Hard negative mining

A first-round SVM produced a huge number of false positives. I mined **1,200 hard negatives** (windows the model wrongly scored as ulcer) and retrained.

| Stage | Precision | Recall | Total FP | Glare FP | FP / image | AP@0.50 |
|---|---|---|---|---|---|---|
| Before mining | 0.0085 | 0.4219 | 12,614 | 1,206 | 63.39 | 0.0380 |
| After mining | 0.0136 | 0.3672 | 6,797 | 1,025 | 34.16 | 0.0388 |

![Hard negative mining effect](assets/hard_negative_mining_effect.png)

Hard negative mining roughly **halved false positives per image (63.4 to 34.2)** and improved precision by about 60%, at the cost of some recall (0.42 to 0.37). That is the expected trade. But the detector remains unusable: with a precision of about 1.4%, almost every box it draws is wrong. Windows on wet skin, shadows, sheets and glare all look ulcer-like to hand-crafted features.

It is also extremely slow: **0.19 FPS** on CPU, roughly 5 seconds per image, because every image requires thousands of window evaluations.

---

## 5. Stage 2: CNN Detector (YOLOv8s)

YOLOv8s was trained for **50 epochs**. It learns features end to end, so it does not depend on hand-designed descriptors, and it predicts boxes for all scales in a single forward pass through a multi-scale feature pyramid.

| Metric | Value |
|---|---|
| mAP@0.50 | **0.8815** |
| mAP@0.50:0.95 | **0.6470** |
| AP small / medium / large | 0.377 / 0.737 / 0.813 |
| Precision / Recall (conf 0.25) | 0.827 / 0.840 |
| TP / FP / FN | 215 / 45 / 41 |
| False positives per image | 0.226 |
| Glare-induced FP | 7 |
| Speed | **60.9 FPS** |

### Training behaviour and results

![YOLOv8s results](assets/yolov8s_results.png)

### Precision-Recall curve and confusion matrix

<p align="center">
  <img src="assets/yolov8s_pr_curve.png" width="48%" alt="YOLOv8s PR curve">
  <img src="assets/yolov8s_confusion_matrix.png" width="48%" alt="YOLOv8s confusion matrix">
</p>

---

## 6. Stage 3: Vision Transformer Detector (RT-DETR-L)

RT-DETR-L was trained for **40 epochs**. It uses a CNN backbone with a hybrid encoder and a transformer decoder that predicts a fixed set of boxes matched to ground truth with bipartite matching, which is why it does not need NMS as part of its design.

| Metric | Value |
|---|---|
| mAP@0.50 | **0.8072** |
| mAP@0.50:0.95 | **0.4533** |
| AP small / medium / large | 0.145 / 0.534 / 0.774 |
| Precision / Recall (conf 0.25) | 0.416 / 0.855 |
| TP / FP / FN | 219 / 308 / 37 |
| False positives per image | 1.548 |
| Glare-induced FP | 68 |
| Speed | **20.0 FPS** |

### Training behaviour and results

![RT-DETR results](assets/rtdetr_results.png)

### Precision-Recall curve and confusion matrix

<p align="center">
  <img src="assets/rtdetr_pr_curve.png" width="48%" alt="RT-DETR PR curve">
  <img src="assets/rtdetr_confusion_matrix.png" width="48%" alt="RT-DETR confusion matrix">
</p>

RT-DETR actually has the **highest recall** (0.855, 219 of 256 ulcers found), but it pays for that with many more false positives, and its small-object AP (0.145) is far behind YOLOv8s (0.377).

---

## 7. Stage 4: IoU, GIoU and NMS by Hand

To make sure I understand the geometry behind every number above, I implemented IoU, GIoU and NMS from scratch and checked them on a real test image (image id 0).

| Box | Coordinates (x1, y1, x2, y2) | Score |
|---|---|---|
| B_gt (ground truth) | (195, 231, 225, 263) | n/a |
| B1 (prediction 1) | (194, 231, 224, 263) | 0.7046 |
| B2 (prediction 2) | (194, 231, 225, 263) | 0.6384 |

| Pair | IoU | GIoU |
|---|---|---|
| B1 vs B_gt | 0.9355 | 0.9355 |
| B2 vs B_gt | 0.9677 | 0.9677 |
| B1 vs B2 | 0.9677 | n/a |

![IoU GIoU NMS example](assets/iou_giou_nms_example.png)

Observations:

- GIoU equals IoU here because the boxes overlap almost perfectly, so the smallest enclosing box is nearly the same as the union and the GIoU penalty term is about zero. GIoU only differs noticeably when boxes are **disjoint or poorly aligned**, which is exactly where plain IoU gives a flat zero gradient.
- B1 and B2 overlap at IoU 0.968, far above a typical NMS threshold, so they are duplicates of the same ulcer. NMS keeps the higher-scoring **B1 (index 0)** and suppresses B2.

---

## 8. Head-to-Head Comparison

### Benchmark table

| Detector | mAP@0.50 | mAP@0.50:0.95 | AP small | AP large | FP / image | FPS |
|---|---|---|---|---|---|---|
| Classical (HOG/LBP/Colour + SVM) | 0.0388 | 0.0080 | 0.0002 | 0.0167 | 34.16 | 0.19 |
| **YOLOv8s (CNN)** | **0.8815** | **0.6470** | **0.3765** | **0.8134** | **0.226** | **60.9** |
| RT-DETR-L (Transformer) | 0.8072 | 0.4533 | 0.1452 | 0.7738 | 1.548 | 20.0 |

### Operating-point summary

| Detector | Threshold | Precision | Recall | TP | FP | FN | Glare FP | AP medium |
|---|---|---|---|---|---|---|---|---|
| Classical | 0.00 | 0.0136 | 0.3672 | 94 | 6,797 | 162 | 1,025 | 0.0108 |
| YOLOv8s | 0.25 | 0.8269 | 0.8398 | 215 | 45 | 41 | 7 | 0.7369 |
| RT-DETR-L | 0.25 | 0.4156 | 0.8555 | 219 | 308 | 37 | 68 | 0.5338 |

### Precision-Recall trade-off

![PR curves](assets/pr_curves.png)

### Qualitative comparison

Green is ground truth, red is predictions. Rows are two clustered-ulcer images followed by two glare-heavy images.

![Qualitative comparison](assets/qualitative_comparison.png)

The classical detector floods the image with boxes. YOLOv8s gives tight, confident boxes and even separates the clustered ulcers in row 2. RT-DETR finds the ulcers too, but adds extra low-confidence boxes.

### Glare-induced false positives

| Detector | Glare FP |
|---|---|
| Classical (HOG/SVM) | 1,025 |
| CNN (YOLOv8s) | **7** |
| Transformer (RT-DETR-L) | 68 |

![Glare false positives](assets/glare_false_positives.png)

### Training convergence

| Detector | Epochs run | Best val mAP@0.50 | Epochs to reach 90% of best |
|---|---|---|---|
| YOLOv8s | 50 | 0.9595 | **11** |
| RT-DETR-L | 40 | 0.9235 | 27 |

![Convergence comparison](assets/convergence_comparison.png)

![Training curves](assets/training_curves.png)

---

## 9. Key Findings

1. **Learned features beat hand-crafted features by a huge margin.** mAP@0.50 jumped from 0.039 (classical) to 0.882 (YOLOv8s). Hard negative mining helped the classical model, but could not close a gap of this size.
2. **YOLOv8s was the best overall detector on this dataset.** It won on mAP, small-object AP, precision, false positives per image and speed.
3. **Small ulcers are the hard case.** AP_small is far below AP_large for every model. YOLOv8s keeps 0.377 while RT-DETR drops to 0.145, so the CNN's multi-scale feature pyramid handled tiny wounds noticeably better here.
4. **Glare is a real failure mode.** YOLOv8s produced 7 glare-induced false positives, RT-DETR 68, and the classical model 1,025.
5. **RT-DETR trades precision for recall.** It had the best recall (0.855) but only 0.416 precision at the same threshold.
6. **The CNN converged much faster.** YOLOv8s reached 90% of its best validation mAP in 11 epochs, while RT-DETR needed 27, which matches the usual observation that transformer detectors are slower to train, especially with a small dataset (686 training images).
7. **Speed matters clinically.** 60.9 FPS vs 20.0 FPS vs 0.19 FPS decides whether a model could run live on a phone or clinic workstation.

---

## 10. Limitations

- Only **985 images**, with 199 in the test set, so results have a real margin of error and should not be over-read.
- A single train/val/test split and a single run per model, with no cross-seed variance reported.
- Validation mAP (best 0.96 for YOLOv8s) is higher than test mAP (0.88), a reminder that the 100-image validation set is small and optimistic.
- Results come from one ulcer dataset with one acquisition style. Generalisation to other clinics, skin tones and cameras is untested.
- Detector hyper-parameters were not exhaustively tuned. RT-DETR in particular may improve with longer training.

---

## 11. How to Run

1. Open `Multi_Scale_Ulcer_Detection.ipynb` in Google Colab or a local Jupyter environment with a GPU.
2. Install the dependencies the first notebook cell asks for (Ultralytics, OpenCV, scikit-learn, scikit-image, PyTorch and the usual scientific stack).
3. Point the dataset path cell at your copy of the data.
4. Run all cells top to bottom. Figures and CSV/JSON summaries are written into `assets/`.

---

## 12. Viva Preparation

A full set of viva questions with worked answers is in [`Viva-QA.pdf`](Viva-QA.pdf).

---

*Prepared by Osam Sami for the Computer Vision final lab.*
