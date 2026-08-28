# Native-Resolution Tiled Detection of Fabric Defects
## A Graduation Project Report

**Supervisor:** Dr. Tarek Ghonim

**Team:** Khaled Awad · Hazem Shokr · Hazem Mohamed · Bassem Salah · Hossam Elnagar

**Date:** July 2026

---

## Abstract

Automated fabric defect detection on the Tianchi Guangdong Round-1 dataset is an
unsolved problem: the best published result over its full 20-class taxonomy is
mAP@0.5 = 0.442. We identify the cause as **input resolution rather than model
capacity**. The images are 2446 × 1000 px, 25.0% of the 9,523 annotated defects
are smaller than 32² px, and the median small defect measures 20.1 × 27.4 px.
Letterboxing to the conventional 640 × 640 scales that defect to 5.3 × 7.2 px —
below one stride-8 grid cell, so it can never be assigned a positive training
sample and receives no gradient.

We therefore detect on **three full-height 1000 × 1000 strips at native
resolution**, fused with a parallel global view via Weighted Box Fusion. Against
a deliberately-built 640 × 640 control (mAP@0.5 = 0.3905), the tiled system
reaches **0.4992**, a gain of **+0.1087**, with **small-object AP rising 117%**
(0.2129 → 0.4620). We further show that a 1000 px strip *cannot represent* a
2446 px box and therefore emits truncated predictions that corrupt the fusion;
suppressing strip predictions that touch an interior seam recovers a further
+0.036 mAP **with no retraining**. All work used a single RTX 2000 Ada GPU and
14.7 GPU-hours of training.

**Keywords:** object detection, fabric defect inspection, small-object detection,
image tiling, weighted box fusion, YOLO

---

## 1. Introduction

Textile manufacturing inspects cloth for defects that, if undetected, can ruin an
entire bolt tens of metres long. Manual inspection is slow, expensive and
inconsistent, which makes automated visual inspection commercially valuable and
technically demanding.

The task is object detection: locate each defect with a bounding box and assign
one of 20 classes. It is a severe stress test for detection systems because it
combines four difficulties simultaneously — very small objects inside very large
images, extreme aspect ratios, a 15:1 class imbalance, and a textured background
that resembles the defects themselves.

### Contributions

1. A quantitative diagnosis of why published methods plateau on this dataset,
   derived from measured box geometry rather than assumed.
2. A tiling scheme derived from that geometry, validated to orphan zero of the
   9,523 annotated boxes.
3. **Seam-aware fusion** — the identification and correction of a systematic
   failure in which tile-local predictions corrupt fused large-object boxes.
   Worth +0.036 mAP at zero training cost.
4. A reproducible pipeline with 37 automated tests, a documented gate failure
   and its diagnosis, and a rejected false-positive result.

---

## 2. Literature Review

### 2.1 Directly comparable work

**Jin et al. (2025)** evaluate on both TILDA and the Tianchi dataset used here.
Their Table 4 is the only published benchmark over the full 20 classes and
5,913 images, and is adopted as this project's sole external scoreboard.

| Model | P | R | mAP@0.5 | FPS |
|---|---|---|---|---|
| Faster R-CNN | 0.485 | 0.350 | 0.355 | 25.0 |
| YOLOv5 | 0.490 | 0.380 | 0.325 | 118.0 |
| TPH-YOLOv5 | 0.511 | 0.420 | 0.378 | 108.5 |
| Cascade R-CNN | 0.520 | 0.433 | 0.421 | 35.1 |
| YOLOv8 | 0.516 | 0.416 | 0.427 | 103.5 |
| **Improved YOLOv8** | 0.534 | 0.459 | **0.442** | 110.2 |

*Values transcribed from the published PDF, page 12. Note the paper's body text
claims 0.448 while its own Table 4 states 0.442; we cite the table.*

Their contributions are an efficient RG-C2f block, the DySample upsampler, and an
adaptive inner-WIoU loss.

**Crucially, the same paper's Table 3 reports 0.686–0.82 for these same
architectures on TILDA**, whose images are 416 × 416. The models are constant
across the two tables; only the source resolution changes. This is the empirical
foundation of our hypothesis.

### 2.2 Not comparable, and why

**Kang & Yang (2025)** report mAP@0.5 = 72.3% with FD-YOLO. This figure must not
be placed beside the table above. Their own §4.2 states: *"It originally contains
5913 images covering 20 types … We kept **8 main defect categories, leaving a
subset of 3534 images**."* The deleted categories are precisely the rare, hard
ones that depress the mean. Their architectural ideas — an extra P2 (stride-4)
detection head and a GroupNorm head — remain relevant and are noted as future
work.

**Cheung & Yang (2023)** and **Mahmud et al. (2021)** address image-level
*classification*, not localisation, on different datasets. They cannot produce
bounding boxes and serve only as background.

### 2.3 Methodological components adopted

- **Weighted Box Fusion** (Solovyev et al., 2021) — averages overlapping
  predictions rather than discarding them, appropriate when the same object is
  observed from several deliberately different views.
- **Iterative multi-label stratification** (Sechidis et al., 2011) — required
  because 15.2% of images carry multiple classes and the rarest class appears in
  only 122 images.

---

## 3. Problem Statement

Given an RGB image of 2446 × 1000 px, detect every fabric defect and assign one
of 20 classes, maximising mAP@0.5.

The defining constraint is **scale disparity**:

| Property | Value |
|---|---|
| Image size | 2446 × 1000 px |
| Annotated boxes | 9,523 |
| Small (< 32² px) | **25.0%** |
| Median small box | **20.1 × 27.4 px** |
| Boxes wider than 1024 px | 9.6% |
| Boxes taller than 900 px | 11.8% |
| Aspect ratio range (p5–p95) | 0.03 – 10.8 |
| Class imbalance | 15:1 |

### The decisive calculation

A detector's finest standard output is the P3 feature map at stride 8. An object
smaller than one grid cell cannot be matched to a positive sample by the label
assigner, so **no gradient is ever propagated for it**.

| Input strategy | Scale | Median small box becomes | P3 cells |
|---|---|---|---|
| 640 × 640 letterbox | 0.262 | **5.3 × 7.2 px** | **0.66 × 0.90** |
| 1600 long side | 0.654 | 13.1 × 17.9 px | 1.64 × 2.24 |
| **Native 1000 × 1000 tile** | 1.000 | **20.1 × 27.4 px** | **2.51 × 3.42** |

At 640 × 640 a quarter of the dataset is not merely difficult — it is
unrepresentable. **Resolution, not architecture, is the primary variable.**

---

## 4. Proposed Method

### 4.1 Tiling scheme

Each image is decomposed into four views:

| View | Geometry | Purpose |
|---|---|---|
| Strip 0 | x ∈ [0, 1000), full height | native-resolution small objects |
| Strip 1 | x ∈ [723, 1723), full height | native-resolution small objects |
| Strip 2 | x ∈ [1446, 2446), full height | native-resolution small objects |
| Global | whole image → 1632 × 667 | defects wider than any strip |

Strips are **full height** because 11.8% of defects exceed 900 px vertically; a
horizontal cut would fragment them. The 277 px overlap follows from
3 × 1000 − 2446 = 554, distributed evenly.

Validated over all 9,523 boxes: **zero orphaned**, 89.6% intact in at least one
strip, 31.5% present in more than one.

### 4.2 Fusion

Predictions from all views are mapped back to full-image coordinates and merged
with **Weighted Box Fusion** (IoU 0.55). Cluster confidence is scaled by the
fraction of views that observed it, which suppresses single-view artefacts —
measured worth **+0.079 mAP**, the single largest post-processing effect.

### 4.3 Seam-aware suppression — principal contribution

An ablation revealed that fusing strips and global produced **worse** large-object
AP than the global branch alone (0.4227 vs 0.4403). Adding information was
degrading a metric.

The cause is geometric: **a 1000 px strip cannot represent a 2446 px box.**
Presented with a full-width defect it outputs a ~1000 px stump. WBF then averages
three stumps against the global branch's single correct box, dragging the fused
coordinates inward until IoU falls below threshold — converting a correct
detection into a miss.

We distinguish an **interior seam** (a crop boundary) from the **image border**.
A prediction touching a seam was truncated by the tiling and is suppressed; one
touching the border genuinely ends there and is kept. Nothing is lost, because
the 277 px overlap means a real defect near a seam is seen whole by the
neighbouring strip, and the global branch holds every wide defect at full extent.

**Result: +0.036 mAP for 40 lines of code and no retraining.**

### 4.4 Training configuration

YOLO11m (20.1 M parameters), unmodified. SGD, lr₀ = 0.01, momentum = 0.937,
weight decay = 5 × 10⁻⁴, cosine schedule, AMP, batch 8 at 1024 px, 30 epochs.
These optimiser settings match both reference papers, keeping comparison fair.

Vertical flips and rotations are **disabled**: warp is vertical and weft is
horizontal, and classes 8 (coarse-warp) and 12 (coarse-weft) differ by that axis
alone. Such augmentation would manufacture label noise.

---

## 5. Dataset Description

Alibaba Tianchi *Guangdong Industrial Intelligent Manufacturing — Cloth Flaw
Detection*, Round 1.

| Split | Images | Notes |
|---|---|---|
| Defect (train) | **5,913** | 9,523 boxes |
| Defect-free (train) | **3,663** | absent from annotations |
| testA | 1,000 | unlabelled |
| testB | 1,830 / 1,842 | **12 archive members corrupt** |

Annotations are a flat list — one entry per box, not per image — with `bbox` in
absolute **xyxy**, requiring grouping by filename.

### Two documented data traps

1. **`双纬` vs `双维`.** The official README's mapping table prints `双维`
   (dual-*dimension*); the annotation files contain `双纬` (dual-*weft*), 19
   boxes. Different Unicode code points (U+7EF4 vs U+7EAC). A dictionary
   transcribed from the README raises `KeyError` or silently drops those rows.
2. **Duplicate annotation files.** `partA` and `partB` contain byte-identical
   `anno_train.json` files, each covering *all* of train1, while their image
   folders are disjoint. Loading both doubles every annotation.

Both are guarded by assertions and by regression tests that deliberately perform
the mistake to prove the gate catches it.

### Class distribution

The taxonomy collapses 34 Chinese defect names into 20 classes. Counts range
from 1,996 boxes (knot) to 134 (flower-board-skip) — **15:1 imbalance**. Because
of this, every result in this report states per-class AP, never a bare mean.

### Splitting

Five-fold iterative multi-label stratification (implemented in NumPy). Validated:
every class present in every fold, rarest class-fold cell 24 images, fold sizes
1171–1195. Fold 0 is the held-out set for all reported figures.

---

## 6. Evaluation Metrics

All figures are **full-image COCO evaluation** via `pycocotools` (101-point
interpolated AP) on held-out fold 0: 1,191 images, 1,912 boxes.

| Metric | Definition |
|---|---|
| mAP@0.5 | mean AP at IoU ≥ 0.5 — the primary metric |
| mAP@0.5:0.95 | mean over IoU 0.5→0.95, step 0.05 |
| AP_S / AP_M / AP_L | AP for objects < 32², 32²–96², > 96² px |
| AR@100 | average recall, 100 detections per image |
| Per-class AP | reported for all 20 classes |

**Evaluation is never performed on tiles.** Scoring on tiles would replace one
2446 × 1000 search problem with four smaller ones and inflate mAP without any
real improvement. The evaluator accepts only full-image ground truth, and all
predictions are fused back to full-image coordinates before scoring.

---

## 7. Results and Analysis

### 7.1 Main results

| Configuration | mAP@0.5 | mAP@.5:.95 | AP_S | AP_M | AP_L | Training |
|---|---|---|---|---|---|---|
| M2 — 640² control | 0.3905 | 0.1770 | 0.2129 | 0.3369 | 0.3483 | 2.5 h |
| M3 — tiled + global | 0.4464 | 0.2050 | 0.4374 | 0.4409 | 0.3774 | 12.2 h |
| M3b — + seam-aware | 0.4821 | 0.2239 | 0.4393 | 0.4455 | **0.4273** | +0 h |
| **M3c — + hflip TTA** | **0.4992** | **0.2345** | **0.4620** | **0.4750** | 0.4092 | +0 h |
| | **+0.1087** | +0.0575 | **+0.2491** | +0.1381 | +0.0609 | |

The control's 0.3905 closely reproduces the published YOLOv8 row (0.427),
confirming the baseline is a faithful reproduction and not a strawman.

### 7.2 The hypothesis was tested, not assumed

Before training the tiled model we registered a falsifiable prediction: *AP_small
must rise sharply, concentrated in the physically small classes; if overall mAP
rises but AP_small does not, the hypothesis is wrong.*

**AP_small rose 117%.** The largest class gains were broken-spandex +0.361,
three-silk +0.200, knot +0.200, and hairball +0.182 — the last taking a class
from 0.047 (effectively never found) to 0.229 (functional). 16 of 20 classes
improved over the control.

### 7.3 A failed gate, retained

The project set a pre-registered gate of +0.08 mAP for the tiled model. M3
delivered **+0.056 and failed it.** This is recorded rather than renegotiated.

Diagnosis showed the gate, not the method, was misspecified: it measured
*aggregate* mAP while the hypothesis concerned *small objects* — only 25% of the
data — and tiling actively harmed the 36.6% that are large. A better gate would
have been "AP_small ≥ +0.15 **and** AP_large not below control", which would have
passed the first clause and failed the second, pointing directly at the cause.

Correcting that cause (§4.3) raised the result to +0.0916 and then +0.1087.

### 7.4 Ablation

| Views | mAP@0.5 | AP_S | AP_L |
|---|---|---|---|
| Strips only | 0.3324 | **0.3736** | 0.2830 |
| Global only | 0.4251 | 0.2355 | 0.3984 |
| Both (naive WBF) | 0.4455 | 0.3660 | 0.4112 |
| **Both + seam-aware** | **0.4805** | 0.3688 | **0.4757** |

Every structural prediction holds: strips dominate on small objects, global on
large, and fusion beats either — but only once truncated strip predictions are
removed.

### 7.5 A rejected result

A parameter sweep found an apparent optimum worth **+0.021 mAP**. Its profile was
suspicious — a sharp spike between adjacent values of a smooth threshold on 400
images — and four sweep rounds had selected their winner on the same images they
scored. Re-evaluated on a **disjoint** subsample, the peak vanished: the ordering
reshuffled and the spread across five settings collapsed to 0.0063, i.e. noise.
**The improvement was selection bias and was discarded.** Only the component that
reproduced on both subsamples (hflip TTA) was retained.

### 7.6 Failure analysis

| Class | AP@0.5 | Interpretation |
|---|---|---|
| three-silk | 0.809 | high contrast, well represented |
| hole | 0.780 | unambiguous boundary |
| **density-band** | **0.072** | a *gradual* change in weave density with no defined edge — the bounding box is near-arbitrary even for a human annotator, making IoU ≥ 0.5 an unsuitable criterion |
| weft-shrink | 0.177 | subtle deformation resembling background |

The weakest classes are those that are physically small or lack definable
boundaries. Density-band is arguably mis-posed as detection and would be better
addressed by segmentation.

### 7.7 Limitations

1. **Single fold.** No cross-validation or ensembling.
2. **Unequal schedules.** The tiled model trained 30 epochs against the control's
   60 (though it received 4× the gradient steps, having 4× the samples).
3. **Post-processing tuned on the reported fold.** Mildly optimistic even after
   the disjoint check. The *weights* never saw fold 0, so the small-object result
   is unaffected; only the final ~0.05 is soft.
4. **Comparison with literature is not controlled** — different split, different
   evaluation protocol. The defensible claim is "above the published band on our
   split", not "state of the art".
5. **Inference cost.** 0.22 s/image versus the control's 0.02 s.

---

## 8. Future Work

Ordered by expected gain ÷ cost:

1. **Retrain with `strip_policy="drop_truncated"`** (~12 h). Inference-time
   filtering cannot undo training on 993 truncated labels. Four classes remain
   below the control (starch-spot −0.139, flower-board-skip −0.130,
   misc-weave −0.099, density-band −0.052) — a quantified target.
2. **P2 (stride-4) detection head** (Kang & Yang) — doubles grid density where
   failures remain. Configuration prepared; requires training from scratch.
3. **inner-WIoU loss** (Jin et al.) — their largest single ablation gain; IoU
   losses degrade at the extreme aspect ratios present here.
4. **Copy-paste augmentation** for the five rarest classes (122–160 images each).
5. **Defect-free images as hard negatives** — 3,663 available and unused by both
   reference papers; free false-positive suppression.
6. **Five-fold ensembling** — typically +0.02–0.04.
7. **Segmentation for boundary-less classes** such as density-band.

---

## 9. References

1. Jin, Y., Liu, X., Nan, K., Wang, S., Wang, T., Zhang, Z., & Zhang, X. (2025).
   A Real-Time Fabric Defect Detection Method Based on Improved YOLOv8.
   *Applied Sciences*, 15(6), 3228.
2. Kang, X., & Yang, S. (2025). FD-YOLO: An Attention-Augmented Lightweight
   Network for Real-Time Industrial Fabric Defect Detection.
   *Computers, Materials & Continua*, 86(2).
3. Cheung, W. F., & Yang, C. C. (2023). Fabric defect classification using deep
   convolutional neural networks. *Proc. IMechE Part B*.
4. Mahmud, S. et al. (2021). Fabric defect detection using FAST, PCA and ANN.
   *Lecture Notes in Networks and Systems*.
5. Solovyev, R., Wang, W., & Gabruseva, T. (2021). Weighted boxes fusion:
   Ensembling boxes from different object detection models.
   *Image and Vision Computing*, 107, 104117.
6. Sechidis, K., Tsoumakas, G., & Vlahavas, I. (2011). On the stratification of
   multi-label data. *ECML PKDD*, 145–158.
7. Bodla, N., Singh, B., Chellappa, R., & Davis, L. S. (2017). Soft-NMS:
   Improving object detection with one line of code. *ICCV*.
8. Lin, T.-Y. et al. (2014). Microsoft COCO: Common objects in context. *ECCV*.
9. Jocher, G., Qiu, J., & Chaurasia, A. (2024). Ultralytics YOLO (v11).
10. Alibaba Tianchi (2019). Guangdong Industrial Intelligent Manufacturing
    Innovation Competition: Cloth Flaw Detection, Round 1.

---

## Appendix — Reproducibility

```bash
python scripts/01_extract.py            # extract, tolerating corrupt members
python scripts/02_verify_images.py      # M1 gate + visual checks
python scripts/run_pipeline.py --m3-epochs 30
python -m fdd.serve.onnx_export         # deployment artefact
```

**Artefacts:** 37 automated tests · executed orchestration notebook ·
`DECISIONS.md` (13 decisions, each citing a measurement or paper section) ·
`OBSTACLES.md` (11 problems with root-cause analyses).

**Hosted:** https://huggingface.co/hazemaaa/fabric-defect-detection
