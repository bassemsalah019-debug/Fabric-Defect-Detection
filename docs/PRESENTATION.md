# Fabric Defect Detection
## Native-Resolution Tiled Detection on the Tianchi Guangdong Dataset

**Supervisor:** Dr. Tarek Ghonim
**Team:** Khaled Awad · Hazem Shokr · Hazem Mohamed · Bassem Salah · Hossam Elnagar

---

# 1 · Introduction

## Slide 1 — The problem domain

- Textile mills inspect cloth for defects; a missed defect can ruin a **bolt tens of metres long**
- Manual inspection: slow, costly, inconsistent
- **Task:** locate every defect with a bounding box + classify into **20 types**

**Why it is a hard detection problem — four difficulties at once:**

| | |
|---|---|
| Tiny objects in huge images | 20 × 27 px defects in 2446 × 1000 images |
| Extreme aspect ratios | 0.03 → 10.8 |
| Class imbalance | 15 : 1 |
| Camouflaging background | the weave itself resembles the defects |

> **Say:** "This is not a classification problem. It is a *scale* problem — and that turns out to be the whole story."

---

## Slide 2 — Result up front

| | mAP@0.5 |
|---|---|
| Best published (Jin et al. 2025) | 0.442 |
| **Ours** | **0.4992** |

- **Small-object AP: +117%**
- Stock YOLO11m — **no architectural modification**
- 14.7 GPU-hours total on one RTX 2000 Ada

> ⚠️ **Say honestly:** "Different split, different protocol — so the claim is *above the published band on our split*, not *state of the art*."

---

# 2 · Literature Review

## Slide 3 — What has been published

**Jin et al. 2025** — the only benchmark on the full 20 classes / 5,913 images:

| Model | mAP@0.5 | FPS |
|---|---|---|
| Faster R-CNN | 0.355 | 25.0 |
| YOLOv5 | 0.325 | 118.0 |
| Cascade R-CNN | 0.421 | 35.1 |
| YOLOv8 | 0.427 | 103.5 |
| **Improved YOLOv8** | **0.442** | 110.2 |

**Every model plateaus below 0.45.** The problem is unsolved.

---

## Slide 4 — The clue hiding in the same paper ⭐

The *same paper*, Table 3, on the **TILDA** dataset (416 × 416 images):

| Model | TILDA | Tianchi |
|---|---|---|
| YOLOv5 | 0.686 | 0.325 |
| YOLOv8 | 0.756 | 0.427 |
| Improved YOLOv8 | 0.820 | 0.442 |

**Same architectures. Half the score.**

The only structural difference: TILDA images are 416 × 416 and lose nothing to resizing; Tianchi images are 2446 × 1000 and are downscaled by 74%.

> **Say:** "The models are constant across these two tables. Only the resolution changes. That is what pointed us at the real variable."

---

## Slide 5 — One number we deliberately exclude

**FD-YOLO (Kang & Yang 2025) reports 72.3%** — we do **not** compare against it.

From their own §4.2, quoted directly:

> *"It originally contains 5913 images covering 20 types… We kept **8 main defect categories, leaving a subset of 3534 images**."*

| | Jin et al. | FD-YOLO |
|---|---|---|
| Classes | 20 | **8** |
| Images | 5,913 | **3,534** |
| Rare classes | kept | **deleted** |

The deleted classes are exactly the hard ones that drag the mean down.

> **Expect:** *"Why not compare to the higher number?"*
> **Answer:** "Because it is a different benchmark. Comparing them would make a working system look like a failure. We do adopt their architectural ideas."

---

# 3 · Problem Statement

## Slide 6 — Measured, not assumed

We measured all **9,523** annotated boxes:

| Property | Value |
|---|---|
| Image size | 2446 × 1000 px |
| Small objects (< 32²) | **25.0%** |
| **Median small box** | **20.1 × 27.4 px** |
| Wider than 1024 px | 9.6% |
| Taller than 900 px | 11.8% |

---

## Slide 7 — The decisive calculation ⭐⭐⭐

```
scale        = 640 / 2446              = 0.262
defect       = 20.1 × 27.4 px × 0.262  = 5.3 × 7.2 px
P3 grid cell = 8 px (stride 8)
             → the defect covers 0.66 × 0.90 of ONE cell
```

**An object smaller than one grid cell cannot be assigned a positive training sample — so it receives NO GRADIENT AT ALL.**

> **Say slowly:** "It is not *hard to detect*. It is **outside the model's hypothesis space**. No backbone, no attention module and no loss function can recover information that was destroyed before the first layer."

**Show:** `resolution_comparison.png` — the same defect at 640 (indistinguishable mush) vs native (two clear specks).

---

# 4 · Proposed Method

## Slide 8 — Tiled native-resolution detection

```
2446 × 1000
├── strip 0 : x=[0,1000)      full height, native
├── strip 1 : x=[723,1723)    full height, native
├── strip 2 : x=[1446,2446)   full height, native
└── global  : whole image → 1632 × 667
```

| Decision | Evidence |
|---|---|
| Native resolution | defect stays 20 × 27 px = 2.5 × 3.4 cells |
| **Full height** | 11.8% of defects are taller than 900 px |
| 277 px overlap | 3 × 1000 − 2446 = 554, split evenly |
| Global branch | 9.6% of defects fit in **no** strip |
| WBF, not NMS | 31.5% of defects appear in >1 strip |

**Validated on all 9,523 boxes: zero orphaned.**

---

## Slide 9 — Our main contribution ⭐⭐⭐

**The ablation showed something that should be impossible:**

| Views | AP_large |
|---|---|
| Global alone | 0.4403 |
| Strips + global | **0.4227** ← *worse!* |

**Adding a branch made a metric worse.**

**Cause — pure geometry:** a **1000 px strip cannot represent a 2446 px box.** It emits a ~1000 px *stump*. WBF then averages three stumps against the global branch's one correct box and drags it inward → a correct detection becomes a miss.

**Fix:** distinguish an **interior seam** (crop boundary) from the **image border**. Suppress predictions touching a seam.

**+0.036 mAP · 40 lines of code · zero retraining**

---

## Slide 10 — Proof it is causal, not luck

The three classes that gain most from the fix are **exactly** the three the defect damaged most:

| Class | Control | Damaged | Fixed | Recovery |
|---|---|---|---|---|
| hundred-feet | 0.4665 | 0.3026 | **0.4960** | +0.193 |
| starch-spot | 0.7135 | 0.3865 | 0.5748 | +0.188 |
| flower-board-skip | 0.7173 | 0.4029 | 0.5872 | +0.184 |

Plus: small-object classes **untouched** (hairball +0.0007) → the fix is *surgical*.
And detections **fell** 62,838 → 53,404 → it removes wrong boxes, not invents right ones.

---

# 5 · Dataset Description

## Slide 11 — The data

**Alibaba Tianchi — Guangdong Cloth Flaw Detection, Round 1**

| | |
|---|---|
| Defect images | 5,913 (9,523 boxes) |
| Defect-free images | 3,663 |
| Test | testA 1,000 · testB 1,830/1,842 |
| Classes | 20 (from 34 Chinese names) |
| Imbalance | knot 1,996 boxes vs flower-board-skip 134 |

**Split:** 5-fold *iterative multi-label stratification* — needed because 15.2% of images are multi-class and the rarest class appears in only 122 images.
Validated: every class in every fold.

---

## Slide 12 — Two traps we defused

**1 · `双纬` vs `双维`**
The official README prints `双维` (dual-*dimension*); the data contains `双纬` (dual-*weft*) — **different Unicode characters**. Copying the README silently drops 19 boxes.

**2 · Duplicate annotation files**
`partA` and `partB` have **byte-identical** `anno_train.json`, each covering *all* of train1, while their image folders are disjoint. Loading both **doubles every annotation** — training still runs and reports plausible numbers.

> **Say:** "Both fail *silently*. We wrote tests that deliberately perform each mistake to prove the gate catches it."

**3 · Corrupt archive** — 12 testB images unrecoverable (3 different exception types). Zero impact: all metrics come from held-out training folds.

---

# 6 · Evaluation Metrics

## Slide 13 — How we measure

| Metric | Why |
|---|---|
| **mAP@0.5** | primary — comparable to the literature |
| mAP@0.5:0.95 | stricter localisation |
| **AP_S / AP_M / AP_L** | **the hypothesis is about small objects** |
| Per-class AP | 15:1 imbalance hides failure behind a mean |
| AR@100 | recall ceiling |

**Rule: we never report a bare mAP.**

> ⚠️ **Critical:** evaluation is on **full images, never on tiles**. Scoring on tiles turns one hard search into four easy ones and inflates mAP for free. Our evaluator *rejects* non-full-image ground truth.

---

# 7 · Results & Analysis

## Slide 14 — Main results

| Configuration | mAP@0.5 | AP_S | AP_L | Training |
|---|---|---|---|---|
| 640² control | 0.3905 | 0.2129 | 0.3483 | 2.5 h |
| Tiled + global | 0.4464 | 0.4374 | 0.3774 | 12.2 h |
| + seam-aware | 0.4821 | 0.4393 | **0.4273** | **+0 h** |
| **+ hflip TTA** | **0.4992** | **0.4620** | 0.4092 | **+0 h** |
| **Total gain** | **+0.1087** | **+0.2491** | +0.0609 | |

**The final +0.053 cost zero training** — identical weights, changed inference only.

Control at 0.3905 ≈ published YOLOv8 at 0.427 → our baseline is a faithful reproduction, not a strawman.

---

## Slide 15 — We tested the hypothesis, not assumed it

**Registered *before* training:**
> *AP_small must rise sharply in the physically small classes. If mAP rises but AP_small does not, the hypothesis is wrong.*

**Result: AP_small +117%** (0.2129 → 0.4620)

| Class | Before | After |
|---|---|---|
| **hairball** | **0.047** | **0.229** |
| broken-spandex | 0.190 | 0.551 |
| three-silk | 0.609 | 0.809 |

Hairball went from a class the model **never found** to a working one. 16/20 classes improved.

---

## Slide 16 — A gate we failed, and kept ⭐

We set a pre-registered gate: **+0.08 mAP**. The tiled model delivered **+0.056**.

**It failed. We recorded it as a failure.**

**Diagnosis:** the *gate* was wrong, not the method. It measured **aggregate** mAP while the hypothesis was about **small objects** — only 25% of the data — and tiling *harms* the 36.6% that are large.

**A correct gate:** `AP_small ≥ +0.15` **AND** `AP_large ≥ control`
→ would have passed clause 1, failed clause 2, and pointed straight at the cause.

Fixing that cause → +0.0916 → +0.1087.

> **Say:** "We kept the failed row. The sequence *failure → diagnosis → fix* **is** the evidence that the fix is causal."

---

## Slide 17 — A result we rejected ⭐⭐

A sweep found an improvement worth **+0.021 mAP**. We were about to ship it.

**What made us suspicious:** a sharp spike between adjacent values of a smooth parameter — 0.4879 → **0.5011** → 0.4917 — on only 400 images.

**The real flaw:** four sweep rounds had chosen the winner **on the same images that scored it**.

**Test:** re-run on a **disjoint** subsample.
**Outcome:** the peak **vanished**. Ordering reshuffled, spread collapsed to 0.0063 = noise.

**It was selection bias. We discarded it.**

> **Say:** "We rejected a result we wanted to be true. An honest negative row is worth more than an unexamined headline."

---

## Slide 18 — Where we are weak

| Class | AP | Why |
|---|---|---|
| **density-band** | **0.072** | a *gradual* density change with **no defined edge** — the box is near-arbitrary even for a human. IoU ≥ 0.5 is the wrong criterion. Better posed as **segmentation** |
| weft-shrink | 0.177 | subtle, resembles background |

**Honest limitations:**
- Single fold — no ensemble
- 30 vs 60 epochs (uncontrolled schedule)
- Post-processing tuned on the reported fold (weights were not → small-object result is clean)
- 4.5 FPS vs their 110 — deliberate accuracy/speed trade

---

## Slide 19 — Deployment

- **ONNX export** — parity verified: PyTorch 0.5313 vs ONNX 0.5305 (Δ 0.0008)
- **FastAPI** `/predict` · **Streamlit** demo · **Dockerfile**
- Published: `huggingface.co/hazemaaa/fabric-defect-detection`

**Operating default is m3b, *not* m3c** — TTA raises mAP but **lowers large-object AP** and doubles latency. A factory cares about throughput and about large defects that ruin whole bolts.

> **Say:** "The leaderboard config and the production config are genuinely different choices."

---

# 8 · Future Work

## Slide 20 — Ranked by gain ÷ cost

1. **Retrain with `drop_truncated` labels** (~12 h) — quantified target: 4 classes still below control (starch-spot −0.139 …)
2. **P2 stride-4 head** (Kang & Yang) — doubles grid density; config prepared
3. **inner-WIoU loss** (Jin et al.) — their largest single gain; IoU losses degrade at our extreme aspect ratios
4. **Copy-paste augmentation** for the 5 rarest classes
5. **3,663 defect-free images as hard negatives** — unused by *both* papers
6. **5-fold ensemble** — typically +0.02–0.04
7. **Segmentation** for boundary-less classes like density-band

---

# 9 · References

1. **Jin, Y. et al. (2025).** A Real-Time Fabric Defect Detection Method Based on Improved YOLOv8. *Applied Sciences*, 15(6), 3228.
2. **Kang, X. & Yang, S. (2025).** FD-YOLO: An Attention-Augmented Lightweight Network for Real-Time Industrial Fabric Defect Detection. *CMC*, 86(2).
3. **Cheung, W. F. & Yang, C. C. (2023).** Fabric defect classification using deep CNNs. *Proc. IMechE Part B*.
4. **Mahmud, S. et al. (2021).** Fabric defect detection using FAST, PCA and ANN. *LNNS*.
5. **Solovyev, R., Wang, W. & Gabruseva, T. (2021).** Weighted boxes fusion. *Image and Vision Computing*, 107, 104117.
6. **Sechidis, K. et al. (2011).** On the stratification of multi-label data. *ECML PKDD*.
7. **Bodla, N. et al. (2017).** Soft-NMS. *ICCV*.
8. **Lin, T.-Y. et al. (2014).** Microsoft COCO. *ECCV*.
9. **Jocher, G. et al. (2024).** Ultralytics YOLO v11.
10. **Alibaba Tianchi (2019).** Guangdong Cloth Flaw Detection, Round 1.

---

## Closing slide

**Three things to leave them with:**

1. **Resolution was the variable** — measured, not guessed. +117% small-object AP.
2. **A branch that *hurt* a metric** led to our main contribution: +0.036 mAP for 40 lines and no retraining.
3. **We kept a failed gate and rejected a result we wanted** — the discipline is the deliverable.

> **Final line:** "An ablation table with an honest negative row is worth more than a headline number nobody checked."
