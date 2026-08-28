# Architecture decisions

Every row cites either a measurement in this repo or a paper/repo section.
Operating rule #5: no decision lands here without a source.

---

## D1 — Tile at native resolution; never letterbox the full image to 640²

**Decision.** Train and infer on three full-height 1000×1000 strips at native
scale, plus one downscaled global view. Do not resize 2446×1000 → 640×640.

**Evidence.**
- Measured (`fdd.data.stats.box_geometry`, all 9,523 boxes): 25.0% of boxes are
  COCO-small (<32² px); the median *small* box is **20 × 27 px**.
- At a 640 letterbox the scale factor is 640/2446 = 0.262, so that box becomes
  **5.3 × 7.2 px** — smaller than one stride-8 P3 grid cell. It cannot be
  assigned a positive sample, so it is not "hard", it is outside the model's
  hypothesis space.
- Corroboration: Jin et al. 2025 (`applsci-15-03228.pdf`) Table 4 — every model
  they test collapses on this dataset (best mAP@0.5 **0.442**) while the same
  models reach 0.71–0.82 on TILDA, whose images are 416×416 and therefore lose
  nothing to downscaling.

**Consequence.** Resolution is architectural decision #1. Backbone, attention
module and loss function are all second-order next to it.

---

## D2 — Full-height vertical strips, not square tiles

**Decision.** Strips are 1000 px wide × the full 1000 px height, at x = 0, 723,
1446 (277 px overlap).

**Evidence.** Measured: **11.8%** of boxes are taller than 900 px (near
full-height vertical warp defects) but only 9.6% are wider than 1024 px. Cutting
vertically would fragment the taller group; cutting horizontally costs almost
nothing because the overlap plus the global view covers the wide group.

**Verification.** `tiling.tile_assignment_stats` over all 9,523 real boxes:
orphan rate **0.00%** (gate was <3%), duplication across strips 31.49%.

---

## D3 — A parallel global branch, fused with WBF

**Decision.** Also predict on the whole image downscaled to 1632×667 and fuse
all four views with Weighted Box Fusion at IoU 0.55.

**Evidence.** 9.6% of boxes are wider than 1024 px — wider than any strip, so no
strip can ever contain them. The global view is the only view in which those
boxes exist intact. WBF rather than NMS because 31.5% of boxes land in more than
one strip: NMS discards the duplicates, WBF averages them, and each view sees a
different fraction of a seam-straddling defect.

**Sources.** Solovyev et al. 2021 (WBF); chuliuT README reports ~+1 mAP from
soft-NMS on this exact dataset.

---

## D4 — Iterative multi-label stratified 5-fold, not `train_test_split`

**Evidence.** Measured: 898 defect images (15.2%) carry more than one distinct
class, so there is no single label to stratify on; the rarest class (5,
`花板跳`) appears in only 122 images. Naive splitting routinely leaves a fold
with zero positives for it, which makes per-class AP and early stopping
meaningless.

**Verification.** `split.fold_report`: every class present in every fold, rarest
class-fold cell = 24 images, fold sizes 1191/1171/1178/1195/1178.

**Source.** Sechidis, Tsoumakas & Vlahavas (2011), implemented inline in
`split.py` (numpy only — no `iterative-stratification` dependency).

---

## D5 — Both `双纬` and `双维` in the label map

**Evidence.** The competition README's mapping table prints `双维`
(dual-*dimension*); the annotation files contain `双纬` (dual-*weft*), 19 boxes.
Different Unicode code points. A dict transcribed from the README raises
`KeyError` or silently drops those rows.

**Guard.** `tests/test_data.py::test_the_shuangwei_trap` asserts both keys exist,
map to 20, and are genuinely different characters. `convert.verify` additionally
fails if `双纬` is absent from the loaded data.

**Source.** Independently hit and fixed the same way by
chuliuT/Tianchi_Fabric_defects_detection, `JsonToCoco.py`.

---

## D6 — Load `anno_train.json` exactly once

**Evidence.** `partA/Annotations/anno_train.json` and its partB twin are
byte-identical (md5 `8ca9efa45e3f4ade805a12019a5880a3`) and *each* covers all
4,774 train1 defect images, while the two image folders are disjoint. Loading
both doubles every annotation.

**Guard.** `tests/test_data.py::test_partA_partB_double_load_is_detected`.

---

## D7 — Evaluate on full images only, never on tiles

**Evidence.** Risk R4. A tiled val set replaces one 2446×1000 search problem
with four smaller ones and inflates mAP without any real improvement.

**Guard.** `fdd.eval.coco_eval.build_gt_subset` accepts only the full-image COCO
GT and raises if any requested val image is missing from it. The predictor fuses
back to full-image coordinates *before* anything is scored.

---

## D8 — Ultralytics, not MMDetection, as the primary path

**Decision.** YOLO11m via `pip install ultralytics`.

**Reasoning.** chuliuT's proven configuration is mmdetection 0.6.0 pinned to
PyTorch 1.1 / CUDA 10.0; its custom CUDA extensions will not compile for Ada
(sm_89), and its `final_commit/` folder both targets the *wrong* (Round 2,
15-class) dataset and contains unresolved git merge-conflict markers. Reviving
it is days of mmcv/CUDA version work for zero accuracy benefit over a modern
anchor-free detector. Operating rule #6: if a build step exceeds 45 minutes,
take the pip-installable path.

**What we keep from it.** The dataset-specific priors — extreme anchor aspect
ratios (0.02 … 50.0, independently confirmed by our measured p5/p95 of
0.03/10.81), soft-NMS, GN at small batch, and copy-paste ("duck-filling")
augmentation for tail classes.

---

## D9 — Anchor-free, but verify extreme-AR handling

**Evidence.** Measured aspect ratios span **0.03 (p5) → 10.81 (p95)** — hair-thin
vertical warp lines and full-width horizontal weft bands in the same dataset.
chuliuT's README names anchor redesign as his single biggest score gain, which
is exactly the problem an anchor-free assigner removes. It does *not* remove the
need to check that the assigner and the DFL regression range can represent a box
whose width is 100× its height.

---

## D10 — Use the 3,663 defect-free images as hard negatives

**Evidence.** Neither reference paper uses them — Jin et al. and Kang & Yang both
report on the 5,913 defect images only. Loom images are highly structured, so
false positives on clean fabric are the obvious failure mode; the negatives are
free supervision against exactly that.

**Cost control.** `dataset_builder` takes a `negative_ratio` knob rather than
hardcoding them in, because at ratio 1.0 they are 38% of the training set and
every epoch pays for them.

---

## D13 — The M3 gate failed; the hypothesis it tested did not

**Outcome.** M3 scored +0.0560 over M2 against a **+0.08** gate. Recorded as a
failure, not renegotiated after the fact.

**Why the gate was the wrong instrument.** It was set on *aggregate* mAP, but the
hypothesis under test was specifically about *small objects*. Those are 25.0% of
boxes, so even a perfect fix to every small object caps the achievable aggregate
gain well below what the target implied — while 36.6% of boxes are large, and
tiling actively harms those (D2/D3 truncation). A single scalar averaged over a
15:1-imbalanced 20-class problem was never going to isolate the mechanism. This
is operating rule #4 ("never a bare mAP") applying to the *gate itself*, not
just to reporting.

**Measured outcome, against the prediction registered before the run:**

| | predicted | measured |
|---|---|---|
| AP_small rises sharply | yes | 0.2129 → **0.4374 (+105%)** |
| gains in physically small classes | yes | broken-spandex +0.368, hairball +0.181, three-silk +0.195 |
| strips beat global on small | yes | 0.4570 vs 0.3381 |
| global beats strips on large | yes | 0.4403 vs 0.2684 |
| fusion beats either alone | yes | 0.4568 vs 0.3642 / 0.4508 |

Every structural prediction held. The design is validated; the target was
mis-specified.

**Correct next step.** Not "loosen the gate" and not "abandon tiling", but fix
the identified regression: `strip_policy="drop_truncated"`. Future gates on this
project should be set per size bucket, e.g. "AP_small +0.15 **and** AP_large not
worse than the control", which would have passed on the first clause and failed
loudly on the second — pointing straight at the cause instead of leaving an
ambiguous aggregate.

---

## D12 — Clipping cannot express "this detection is off the image"

**Decision.** `_to_full` clips predictions to the image bounds, and
`drop_degenerate` then removes anything clipping collapsed to under 1 px.

**Evidence.** Measured on real fused predictions (25 val images, M2 weights):
**13 of 12,735 boxes (0.10%) had `y1 == y2 == 1000`**. Every one touched an
image edge; every one scored below 0.001.

The cause is structural, not a typo. At `conf=0.001` the model emits boxes lying
wholly below the image bottom (`y1, y2` both > 1000). Clipping clamps *both*
edges to 1000, which turns "no detection here" into "a zero-height line here".
Clipping is a lossy encoding: it cannot represent absence.

**Why it mattered.** The competition schema requires `y1 < y2` strictly, so a
single such box invalidates the entire `result.json`. The pipeline would have
trained for 12 hours, evaluated, emitted a submission, and then failed its own
schema validator — with the root cause 200 lines away in the coordinate mapper.

**How it was found.** Not by the unit tests, which exercised `_to_full` only on
in-bounds boxes. It took an end-to-end smoke test of the tiled inference path
against a real model, run *during* training specifically because that path had
never executed outside a unit test. `MIN_BOX_SIZE = 1.0` is justified by the
data: the smallest ground-truth box in the dataset is 6.7 × 8.5 px, so a
sub-pixel detection cannot be a real defect.

**Guards.** `tests/test_pipeline.py` now pins all three layers — that clipping
produces the zero-height line, that `drop_degenerate` removes it, and that the
submission validator rejects it if both fail.

**Generalisation.** Any pipeline stage that *transforms* coordinates rather than
*filtering* them needs a filter behind it. Assume clip/scale/pad operations
manufacture degenerate geometry, and check for it before the data crosses a
schema boundary.

---

## D11 — Scoreboard is Jin et al. Table 4, never FD-YOLO's 72.3%

Kang & Yang 2025 report mAP@0.5 = 72.3%, but on a curated **8-class / 3,534-image**
subset with rare classes deleted. Jin et al. report on the **same 20 classes and
5,913 images we use**. The two numbers are not comparable and must never be cited
side by side (risk R10). Target to beat: **0.442**.

FD-YOLO's *architectural* contributions (extra P2 stride-4 head, GroupNorm head)
remain worth adopting and are re-measured under our protocol in M5.
