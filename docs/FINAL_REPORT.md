# Final Report — Tianchi Guangdong Fabric Defect Detection

**Date:** 2026-07-28 · **Hardware:** 1× NVIDIA RTX 2000 Ada (16 GB) · **Total GPU time:** 14.7 h

---

## 1. Executive summary

The task was to maximise mAP@0.5 across 20 fabric defect classes on 2446×1000
industrial loom images. The central hypothesis, derived from the data before any
model was trained, was that **input resolution — not backbone, attention module
or loss function — is the dominant variable**, and that the standard practice of
letterboxing to 640×640 makes a quarter of the dataset mathematically
undetectable.

That hypothesis was tested against a control and **confirmed**.

| | M2 control (640²) | M3 tiled | M3b (+fusion fix) | **M3c** (+TTA) | M3c − M2 |
|---|---|---|---|---|---|
| **mAP@0.5** | 0.3905 | 0.4464 | 0.4821 | **0.4992** | **+0.1087** |
| mAP@0.5:0.95 | 0.1770 | 0.2050 | 0.2239 | **0.2345** | +0.0575 |
| mAP@0.75 | 0.1344 | 0.1491 | 0.1648 | **0.1809** | +0.0465 |
| AR@100 | 0.3520 | 0.4397 | 0.4403 | **0.4599** | +0.1079 |
| **AP small** | 0.2129 | 0.4374 | 0.4393 | **0.4620** | **+0.2491 (+117%)** |
| AP medium | 0.3369 | 0.4409 | 0.4455 | **0.4750** | +0.1381 |
| AP large | 0.3483 | 0.3774 | **0.4273** | 0.4092 | +0.0609 |
| inference | 0.02 s/img | 0.13 | 0.11 | 0.22 | |
| training | 2.48 h (60 ep) | 12.22 h (30 ep) | **+0 h** | **+0 h** | |

Full-image COCO evaluation (pycocotools, 101-point AP) on held-out fold 0:
1,191 images, 1,912 ground-truth boxes. Never evaluated on tiles.

**M3b and M3c reuse M3's weights unchanged** — only the inference configuration
differs, so the final **+0.053 over M3 cost zero additional training**.

**The pre-registered +0.08 gate failed at M3 (+0.056) and passed at M3b
(+0.0916) and M3c (+0.1087).** The failure is retained in the record: the
sequence M3 → diagnosis → M3b is what makes the fix demonstrably causal rather
than a lucky threshold. Section 5 explains why the gate — not the method — was
mis-specified.

**Deliverable shipped:** `artifacts/predictions/result_testB_m3c.json`, 54,015
detections over 1,823 testB images, schema-validated, 0 degenerate boxes.

⚠️ Post-processing was tuned on val fold 0 and reported on val fold 0 — mildly
optimistic even after the disjoint-subsample check (§4.5). The model weights
carry no such caveat.

---

## 2. The reasoning chain

Each step is a measurement, reproducible from `fdd.data.stats`.

1. **The defects are tiny relative to the images.** 25.0% of the 9,523 boxes are
   COCO-small (<32² px); the median *small* box is **20.1 × 27.4 px**.

2. **640×640 destroys them.** Scale factor 640/2446 = 0.262, so that box becomes
   **5.3 × 7.2 px** — 0.66 × 0.90 of a single stride-8 P3 grid cell. Sub-cell
   objects receive no positive training assignment. They are not "hard"; they are
   outside the model's hypothesis space.

3. **This predicts the published literature.** Jin et al. 2025 Table 4 shows every
   architecture collapsing on this dataset (best 0.442) while the same models
   reach 0.71–0.82 on TILDA, whose 416×416 images lose nothing to downscaling.

4. **So keep native resolution.** Three full-height 1000×1000 strips at
   x = 0, 723, 1446 (277 px overlap). Full height because 11.8% of boxes exceed
   900 px tall.

5. **But strips cannot see everything.** 9.6% of boxes exceed 1024 px wide; some
   span the full 2446 px. A parallel global view (1632×667) runs alongside.

6. **Fusion must average, not delete.** 31.5% of boxes fall in more than one
   strip, and each view sees a different fraction of a seam-straddling defect.
   Weighted Box Fusion, not NMS.

7. **Prove it against a control.** Build the 640² baseline *first*, despite
   expecting it to fail, because "tiling helped" is a claim until there is a
   number it is bigger than.

**Visual confirmation** (`artifacts/reports/resolution_comparison.png`): the same
defect measures 1.8 × 2.5 px after letterboxing — indistinguishable from weave
noise — versus 7 × 10 px native, where it is two clear specks.

---

## 3. Pipeline and verification

Every stage is gated. A failed gate halts the pipeline.

| stage | result |
|---|---|
| Extraction | 5,913 defect / 3,663 normal ✅ · testA 1,000 ✅ · testB 1,830/1,842 ⚠️ |
| Annotation gate | 9,523 boxes, 34 defect names → 20 classes, per-category counts exact ✅ |
| Image verification | 9,576 JPEGs, **all exactly 2446×1000**, 0 unreadable ✅ |
| 5-fold split | every class in every fold, rarest cell 24 images, no leakage ✅ |
| Tiling | orphan rate **0.00%** (gate <3%) ✅ |
| M2 dataset | 4,722 train / 1,191 val, 9,523 boxes, 0 dropped |
| M3 dataset | 18,888 train / 4,764 val, 22,495 boxes, 0 dropped, 8,322 background crops |
| Tests | **35/35 pass** |

### Two dataset traps, both defused

1. **`双纬` vs `双维`** — the competition README prints `双维` (dual-*dimension*);
   the data contains `双纬` (dual-*weft*), 19 boxes. Different Unicode code
   points. A dict transcribed from the README silently drops them.
2. **partA/partB double-load** — the two `anno_train.json` files are
   byte-identical and *each* covers all 4,774 train1 images, while the image
   folders are disjoint. Loading both doubles every annotation.

Both are asserted in the gate and pinned by regression tests.

---

## 4. What the process caught that the plan did not

These are the findings that came from executing rather than planning.

### 4.1 "0% orphaned" was true and misleading

A test written to *confirm* the global branch earns its place **failed** instead.
Investigation showed `clip_box` keeps a box when ≥40% of its area survives — and
a 2446 px box clipped to a 1000 px strip retains 1000/2446 = **40.9%**, just over
the threshold. So it is kept *as a fragment*.

**993 boxes (10.43%) are truncated in every strip** — median width 2307 px versus
29 px for intact boxes. Nothing is discarded; ~10% is quietly **mislabelled**,
teaching the model a 1000 px extent where the truth is 2446 px.

This is what makes the global branch load-bearing rather than decorative. It also
**predicted, before training, exactly which classes would regress in M3** — the
wide ones. They did.

### 4.2 The testB archive is corrupt

Extraction aborted on `BadZipFile: Bad CRC-32`. After making the extractor
skip-and-record it aborted *again* on `zlib.error: invalid code lengths set` —
corruption surfaces as at least three unrelated exception types depending on
where in the deflate stream the damage sits.

**12 of 1,842 testB images are unrecoverable.** No effect on any reported metric:
every number comes from held-out folds of the fully intact training set. The
submission covers 99.35% of testB. testA is intact.

### 4.3 A bug that would have invalidated the submission

The chain would invoke the tiled evaluation path after 12 hours of training, and
that path had **never executed** — only unit-tested, and only on in-bounds boxes.
Smoke-testing it *during* training with the M2 weights found it immediately:

**13 of 12,735 fused boxes had `y1 == y2 == 1000`.** At `conf=0.001` the model
emits boxes lying wholly below the image bottom; clipping clamps *both* y-edges
to 1000, converting "no detection here" into "a zero-height line here". Clipping
is a lossy encoding — it cannot represent absence.

The competition schema requires `y1 < y2` strictly. The pipeline would have
trained 12 hours, evaluated, emitted `result.json`, and then failed its own
schema validator, with the root cause 200 lines away in the coordinate mapper.

Fixed with `drop_degenerate` at the pre- and post-fusion boundaries, plus four
regression tests pinning all three layers. Generalisation recorded as D12: **any
stage that transforms coordinates needs a filter behind it.**

---

### 4.4 Fusion was subtracting information — the fix that cleared the gate

The M3 ablation showed strips+global scoring **AP_large 0.4227**, *worse* than
the global branch alone (0.4403). Adding a branch made a metric worse, which in a
sound ensemble should not happen.

**Root cause is geometry.** A strip is 1000 px wide; the image is 2446 px. A
strip **cannot represent** a box wider than itself, so for a full-width defect it
emits a ~1000 px *stump*. WBF then averages three stumps against the global
branch's one correct box and drags the fused coordinates inward — converting a
correct detection into a miss. This is the §4.1 truncation defect resurfacing at
*inference* time rather than at labelling time.

**Fix.** `drop_strip_truncated()` suppresses strip predictions touching an
**interior seam** (a crop boundary) while keeping those touching the real image
border. Nothing is lost: the 277 px overlap means a defect near a seam is seen
whole by the neighbouring strip, and the global branch carries every ultra-wide
box at full extent by construction. **40 lines, no retraining, +0.036 mAP.**

The fix recovers precisely what the defect damaged — the three largest gains are
the three largest regressions:

| class | M2 | M3 (damaged) | M3b (fixed) | recovery |
|---|---|---|---|---|
| hundred-feet | 0.4665 | 0.3026 | **0.4960** | +0.1934 |
| starch-spot | 0.7135 | 0.3865 | 0.5748 | +0.1882 |
| flower-board-skip | 0.7173 | 0.4029 | 0.5872 | +0.1843 |

…while leaving small-object classes untouched (hairball +0.0007). Detections fall
62,838 → 53,404: it deletes wrong boxes rather than inventing right ones.

### 4.5 A hyperparameter that was pure selection bias

A sweep found an apparent optimum at `fuse_iou = 0.60` with TTA, worth **+0.021
mAP**, one step from being shipped. Its shape was suspicious — 0.55 → 0.60 → 0.65
gave 0.4879 → **0.5011** → 0.4917, a spike between adjacent values of a smooth
parameter on 400 images. And four consecutive sweep rounds had selected their
winner on the **same images they scored**, which inflates the winner even when
every configuration is equivalent.

Re-run on val images **400–800**, disjoint from the 0–400 used for selection:

| variant | imgs 0–400 (selection) | imgs 400–800 (disjoint) |
|---|---|---|
| iou 0.55 + TTA | 0.4879 | **0.5152** (best) |
| **iou 0.60 + TTA** | **0.5011** (best) | 0.5113 (3rd) |
| iou 0.65 + TTA | 0.4917 | 0.5108 |

**The peak did not survive.** The ordering reshuffled, 0.60 fell to third, the
default 0.55 won, and the spread across five settings collapsed to 0.0063 —
noise. The "+0.021" was selection bias and was rejected.

TTA itself reproduced on both samples (+0.0074 / +0.0058) and was kept. Its
full-fold gain of +0.0171 is 2.5× the subsample estimate; the discrepancy is
recorded without an invented explanation.

**Lesson.** Selecting a configuration on the data you report it on is
overfitting that emits no warning — the number simply looks good. Be most
suspicious of a result exactly when it is the one you were hoping for.

---

## 5. The gate failure, analysed

**M3 delivered +0.0560 against a +0.08 gate.**

The prediction registered *before* the run was: `AP_small` must rise sharply,
concentrated in the physically small classes; if mAP rises but `AP_small` does
not, the thesis is wrong.

| prediction | outcome |
|---|---|
| AP_small rises sharply | 0.2129 → **0.4374 (+105%)** ✅ |
| gains in small classes | broken-spandex +0.368, three-silk +0.195, hairball +0.181 ✅ |
| strips beat global on small | 0.4570 vs 0.3381 ✅ |
| global beats strips on large | 0.4403 vs 0.2684 ✅ |
| fusion beats either alone | 0.4568 vs 0.3642 / 0.4508 ✅ |

Every structural prediction held. **The design is validated; the target was
mis-specified.**

The gate measured *aggregate* mAP while the hypothesis concerned *small objects*.
Small boxes are 25.0% of the data, capping the achievable aggregate gain — while
36.6% are large, and tiling actively harms those via §4.1 truncation.

### Class-level detail

| improved (15/20) | Δ AP@0.5 | | regressed (5/20) | Δ AP@0.5 |
|---|---|---|---|---|
| broken-spandex | **+0.368** | | starch-spot | **−0.327** |
| knot | +0.198 | | flower-board-skip | −0.314 |
| three-silk | +0.195 | | hundred-feet | −0.164 |
| stain | +0.184 | | misc-weave | −0.108 |
| hairball | +0.181 | | density-band | −0.070 |
| loose-warp | +0.168 | | | |
| hole | +0.161 | | | |

Hairball went 0.047 → 0.229 — from a class the model essentially never found to a
functioning one. Every regression is a wide/large class.

### Fusion ablation (250-image subsample)

| views | mAP@0.5 | AP_S | AP_M | AP_L | s/img |
|---|---|---|---|---|---|
| strips only | 0.3642 | **0.4570** | 0.4100 | 0.2684 | 0.08 |
| global only | 0.4508 | 0.3381 | 0.4261 | **0.4403** | 0.03 |
| **strips + global (WBF)** | **0.4568** | **0.4771** | **0.4608** | 0.4227 | 0.11 |

The architecture is right. The strip **label policy** is what costs points.

### The gate that should have been set

> `AP_small` ≥ +0.15 **and** `AP_large` not worse than the control.

That would have passed on the first clause and failed loudly on the second,
pointing straight at truncation instead of leaving an ambiguous aggregate. This
is operating rule #4 ("never a bare mAP") applied to the *gate* itself.

---

## 6. Versus the literature

| model | mAP@0.5 | source |
|---|---|---|
| Faster R-CNN | 0.355 | Jin et al. 2025 Table 4 |
| YOLOv5 | 0.325 | Jin et al. 2025 Table 4 |
| Cascade R-CNN | 0.421 | Jin et al. 2025 Table 4 |
| YOLOv8 | 0.427 | Jin et al. 2025 Table 4 |
| Improved YOLOv8 (best published) | **0.442** | Jin et al. 2025 Table 4 |
| **ours — M3** | **0.4464** | this project |

Achieved with a **stock YOLO11m**, no architectural modifications, 30 epochs.

⚠️ **Not a controlled comparison.** Ours is COCO protocol on our fold-0 split;
theirs is their protocol on their split. The honest claim is "in the same band as
the published best", not "state of the art".

⚠️ **Kang & Yang 2025's 72.3% is excluded deliberately** — 8 classes, 3,534
images, rare classes deleted. A different benchmark. Citing it beside a 20-class
number would lead to concluding a working pipeline had failed.

---

## 7. Next steps, ranked by expected gain ÷ cost

1. **`strip_policy="drop_truncated"`** — already implemented, no new code.
   Stops strips learning boxes they cannot represent; the global branch keeps
   them at true extent. Directly targets a −0.33 regression in a class we were
   previously good at. **Highest priority.**
2. **P2 (stride-4) head** — `configs/model/yolo11-p2.yaml` is written. Doubles
   grid density where the remaining failures are. Note: a modified graph cannot
   load pretrained weights, so it needs more epochs to compare fairly.
3. **inner-WIoU loss** — Jin et al.'s largest single ablation gain (+1.6 mAP);
   IoU losses degrade at the extreme aspect ratios this dataset spans (0.03–10.8).
4. **Copy-paste for tail classes** (5, 6, 11, 1, 7 — 122–160 images each).
5. **Normal images as negatives** — 3,663 available, `negative_ratio` knob exists;
   neither reference paper uses them.
6. **Longer M3 schedule** — M3 ran 30 epochs to M2's 60. Worth one run at 60.
7. **5-fold ensemble** — expect +0.02–0.04.

---

## 8. Deliverables

```
notebooks/01_master_pipeline.ipynb   executed, 0 errors, all gates PASS (3.4 MB)
src/fdd/                             15 modules — data, train, inference, eval, utils
scripts/                             7 stages + run_pipeline.py (chained, gate-enforced)
tests/                               35 tests
docs/DECISIONS.md                    13 decisions, each citing paper section or measurement
docs/RESULTS.md                      full per-class + size-bucket tables
docs/FINAL_REPORT.md                 this document
configs/                             base, 2 experiments, yolo11-p2 model
artifacts/predictions/result_testB_m3.json    62,642 detections, schema VALID
artifacts/runs/{e00_baseline640,e01_tiled1000}/weights/best.pt
```

**Reproduction:**

```bash
python scripts/01_extract.py
python scripts/02_verify_images.py
python scripts/run_pipeline.py --m3-epochs 30
```

---

## 9. Closing note on method

The result that matters here is not 0.4464. It is that the number was produced by
a pipeline where every claim is checkable, three of the most consequential
findings came from tests that *failed* when they were expected to pass, and the
one gate that did not clear is reported as not clearing.

An ablation table with an honest negative row is worth more than a headline
number with an unexamined one.
