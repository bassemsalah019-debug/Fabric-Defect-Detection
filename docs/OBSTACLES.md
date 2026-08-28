# Obstacles — every problem hit, and how it was resolved

Each entry records: what happened, how it was discovered, the root cause, the
fix, alternatives considered, and the transferable lesson. Nothing here is
reconstructed from memory — every number cites a file in `artifacts/reports/`,
a test, or a log.

Ordered by when they were hit.

---

## O1 — The dataset's two documented traps (pre-empted, not hit)

**Problem.** Two defects in the released data that silently *reduce* your
training set instead of crashing:

1. The competition README's class-mapping table prints **`双维`**
   (dual-*dimension*). The annotation files contain **`双纬`** (dual-*weft*) —
   19 boxes. Different Unicode code points (`U+7EF4` vs `U+7EAC`).
2. `partA/Annotations/anno_train.json` and its partB twin are **byte-identical**
   and *each* covers all 4,774 train1 images, while the two image folders are
   disjoint.

**Why it matters.** Trap 1 either raises `KeyError` mid-load or, in the common
`dict.get(name, default)` idiom, silently drops those rows. Trap 2 doubles every
annotation — training would run, converge, and report plausible numbers built on
duplicated data.

**How it was handled.** Both spellings are in `DEFECT_NAME_TO_LABEL`; `verify()`
fails if `双纬` is absent from the loaded data; annotation counts are asserted
against measured constants (`EXPECTED_BOXES = 9523`).

**Guards.** `tests/test_data.py::test_the_shuangwei_trap` asserts both keys exist
*and* that the characters genuinely differ.
`test_partA_partB_double_load_is_detected` deliberately double-loads and asserts
the gate catches it — verified live in the notebook (§2), which reports
`defect images: 11826 != 5913`.

**Lesson.** A validation gate that only checks "did it load" is not a gate. Assert
exact counts against independently measured values, and write a test that
*performs* the mistake to prove the gate catches it.

---

## O2 — "0% orphaned" was true, and misleading

**Problem.** The inherited M1 report celebrated **orphan rate 0.00%** — the
3-strip layout loses no annotation. Read as "tiling is free", which it is not.

**How it was discovered.** By a test that *failed when it was expected to pass*.
`test_dropping_the_global_view_costs_exactly_the_ultra_wide_boxes` asserted that
disabling the global branch would orphan some boxes, proving the branch earns its
place. It orphaned **zero**.

**Root cause.** `clip_box` keeps a box when **≥40% of its area** survives the
crop. A 2446 px-wide box clipped into a 1000 px strip retains
1000 / 2446 = **40.9%** — just over the threshold. So it is kept *as a fragment*.

**Measured impact** (`tiling.tile_assignment_stats`, all 9,523 boxes):

| outcome | count | share |
|---|---|---|
| orphaned (in no strip) | 0 | 0.00% |
| intact in ≥1 strip | 8,530 | 89.57% |
| **truncated in every strip** | **993** | **10.43%** |

Median width of a truncated box **2,307 px**; of an intact box **29 px**. The
truncated set is almost exactly the ultra-wide group.

**Consequence.** Nothing is discarded — ~10% is **mislabelled**. Those strips
teach the model a 1000 px extent where the truth is 2446 px.

**Fix.** Added a `truncation_rate` diagnostic so the 0% figure can never again be
read as "no cost"; added `strip_policy="drop_truncated"` to
`dataset_builder.build_tiled` as the alternative label policy; corrected the
README, which had published the misleading framing.

**Alternatives considered.** Raise `MIN_VISIBLE_FRACTION` above 0.409 — rejected,
because it would silently orphan boxes instead of truncating them, trading a
labelling problem for a data-loss problem. Wider strips — rejected, they cost
resolution, which is the whole point of the design.

**Why it mattered later.** This finding **predicted, before any training ran,
exactly which classes would regress in M3.** They did: starch-spot −0.327,
flower-board-skip −0.314, hundred-feet −0.164 — all wide classes (see O6).

**Lesson.** When a metric looks perfect, ask what it is *not* measuring. "Zero
loss" and "zero harm" are different claims. And a test that fails when you
expected it to pass is worth more than ten that pass.

---

## O3 — The testB archive is partially corrupt

**Problem.** Extraction aborted:

```
zipfile.BadZipFile: Bad CRC-32 for file
  'guangdong1_round1_testB_20190919/a2cef834b4b3be320943235702.jpg'
```

**First fix, and why it was not enough.** Made `extract()` catch
`(BadZipFile, OSError)`, record the member, and continue. It aborted **again**:

```
zlib.error: Error -3 while decompressing data: invalid code lengths set
```

**Root cause.** Zip corruption surfaces as at least three unrelated exception
types depending on where in the deflate stream the damage sits: a CRC mismatch
after a clean decompress (`BadZipFile`), a broken huffman table mid-stream
(`zlib.error`), or a truncated member (`EOFError`). `zlib.error` is not a
`BadZipFile` subclass, so the first fix caught only one of three cases.

**Final fix.** `CORRUPT_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError,
OSError)`, plus deletion of any partially written file — a half-written JPEG is
worse than none, since it passes a glob and then fails deep inside the
dataloader. Added `scan_integrity()`, which reads every member and reports *all*
failures, because `ZipFile.testzip()` stops at the first and so cannot
distinguish "one bad JPEG" from "half the archive is shredded".

**Measured impact** (`artifacts/reports/extraction.json`):

| split | extracted | expected | |
|---|---|---|---|
| defect | 5,913 | 5,913 | ✅ |
| normal | 3,663 | 3,663 | ✅ |
| testA | 1,000 | 1,000 | ✅ |
| testB | **1,830** | 1,842 | ⚠️ 12 corrupt |

**Effect on results: none.** Every reported metric comes from held-out folds of
the fully intact training set. The submission covers 99.35% of testB; testA is
intact if full coverage is ever required.

**Gate design change.** The verification gate was split: a short **train** split
blocks the pipeline; a short **test** split is reported. Conflating them would
either hide a real defect or cry wolf about an unfixable one.

**Lesson.** Partial failure in third-party data is normal; design the ingest to
degrade and *account*, not to abort. And when catching exceptions from a decoder,
enumerate the failure modes rather than assuming one base class covers them.

---

## O4 — M3 training was 6× over its time budget

**Problem.** M3 was configured for 60 epochs. Measured epoch time from
`results.csv`: **1,482 s and 1,471 s** — i.e. **24.6 h**, against a 4 h target.

**Root cause.** Not a performance bug. The tiled dataset has **4× the samples**
(18,888 vs 4,722), because each image yields 3 strips + 1 global view. Per-step
cost was as predicted: M2 processed 6.55 M px/step at 2.3 it/s; M3 processes
8.4 M px/step at 1.7 it/s — a 1.35× ratio for 1.28× the pixels.

**Why it could not be deferred.** Ultralytics checkpoints every epoch, so the run
*could* be stopped at any point — but the cosine LR schedule is sized to the
configured epoch count, and much of a cosine run's gain arrives in the final
low-LR phase. Killing a 60-epoch schedule at 30 yields a materially worse model
than running a proper 30-epoch schedule. Restarting cost only the ~1.5 h spent.

**Decision.** Escalated per operating rule #7 ("if a milestone runs 2× over
target, report and propose a cut") with a quantified trade-off:

| epochs | wall-clock | grad steps | vs M2 |
|---|---|---|---|
| 60 | 24.6 h | 141,660 | 8.0× |
| **30** | **12.3 h** | **70,830** | **4.0×** |
| 20 | 8.2 h | 47,220 | 2.7× |

30 epochs was chosen: still 4× M2's total gradient budget, so a weak result would
be a real result rather than an undertraining artefact.

**Housekeeping.** The abandoned partial run was **renamed**, not deleted
(`e01_tiled1000_abandoned_60ep_2epochs`), so the schedule change stays auditable.

**Residual limitation, stated honestly.** M3 ran 30 epochs to M2's 60. It
received 4× the gradient steps, but the comparison is not perfectly controlled on
schedule length. A 60-epoch M3 remains open work.

**Lesson.** Estimate wall-clock from a *measured* epoch, not from intuition about
model size — the sample-count multiplier of a tiling scheme is easy to overlook.
And schedule-shape changes (cosine LR) must be decided up front, not improvised
by early-stopping.

---

## O5 — A bug that would have invalidated the submission

**Problem.** The chain would invoke the tiled evaluation path ~11 h after
training began. That path — strips + global → inverse coordinate map → WBF →
COCO — had **never executed end-to-end**. It was unit-tested only, and only on
in-bounds boxes. M2's evaluation exercised a *different* branch
(`use_whole=True`).

**How it was discovered.** By deliberately smoke-testing the untested path
*during* training, using the M2 weights on 25 images. The score would be
meaningless; the machinery was the point. It failed immediately:

```
AssertionError: degenerate box
```

**Measured.** **13 of 12,735 fused boxes (0.10%)** had `y1 == y2 == 1000`. Every
one touched an image edge; every one scored below 0.001.

**Root cause.** At `conf=0.001` the model emits boxes lying wholly below the
image bottom (`y1`, `y2` both > 1000). `_to_full` clips both edges into
`[0, 1000]`, so **both collapse to 1000**. Clipping is a lossy encoding: it can
express "partly outside" but not "entirely outside". "No detection here" became
"a zero-height line here".

**Why it mattered.** The competition schema requires `y1 < y2` **strictly**. One
such row invalidates the entire `result.json`. The pipeline would have trained
12 h, evaluated, emitted a submission, and then failed its **own** schema
validator — with the root cause 200 lines away in the coordinate mapper, and
suspicion falling on the tiling.

**Fix.** `drop_degenerate()` applied at two boundaries: before fusion (a
zero-area box has undefined IoU and would seed a junk cluster) and after fusion
(WBF averages coordinates, so a cluster could in principle collapse).
`MIN_BOX_SIZE = 1.0` px is justified by the data: the smallest ground-truth box
in the dataset is 6.7 × 8.5 px, so a sub-pixel detection cannot be a real defect.

**Verification after the fix.** Coordinates in bounds; **6,670 boxes starting
beyond x = 1100**, which is impossible unless the strip inverse map is correct;
WBF merging 37.2%, consistent with the 31.5% duplication measured from ground
truth; COCOeval, size buckets, report formatting and submission rows all
executing. Final shipped file: **0 degenerate boxes**.

**Alternatives considered.** Clamp `y2 = max(y2, y1 + 1)` — rejected, it
fabricates a detection where there is none. Filter before clipping — rejected,
partially-visible boxes are legitimate and must survive.

**Guards.** Four regression tests pin all three layers: that clipping produces
the zero-height line, that `drop_degenerate` removes it, and that the submission
validator rejects it if both fail.

**Lesson (generalised as D12).** Any stage that **transforms** coordinates needs
a filter behind it — clip, scale, pad and rotate can all manufacture degenerate
geometry. And: a code path that has never run end-to-end is untested no matter
how many unit tests it has. Smoke-test the expensive path *before* the expensive
thing runs.

---

## O6 — The M3 gate failed

**Problem.** M3 scored **+0.0560** over M2 against a pre-registered **+0.08**
gate. Recorded as a failure; not renegotiated.

**Diagnosis.** The gate's stated purpose was *"if it does not clear, the tiling
or the fusion is wrong"*. Direct evidence says neither is:

* coordinate round-trips are lossless (`tests/test_pipeline.py`);
* 6,670 boxes land beyond x = 1100 — impossible unless `to_global` works;
* WBF merges 37.2%, matching the measured 31.5% duplication;
* **AP_small 0.2129 → 0.4374 (+105%)** — the mechanism tiling exists to fix.

**Root cause of the shortfall.** The gate measured *aggregate* mAP while the
hypothesis concerned *small objects*. Small boxes are 25.0% of the data, capping
the achievable aggregate gain — while 36.6% are large, and tiling actively harms
those via the **O2 truncation defect**. Five wide classes regressed:
starch-spot −0.327, flower-board-skip −0.314, hundred-feet −0.164,
misc-weave −0.108, density-band −0.070.

**Confirming ablation** (`scripts/20_evaluate.py --ablation`):

| views | mAP@0.5 | AP_S | AP_L |
|---|---|---|---|
| strips only | 0.3642 | **0.4570** | 0.2684 |
| global only | 0.4508 | 0.3381 | **0.4403** |
| strips + global | **0.4568** | **0.4771** | 0.4227 |

Every structural prediction held — strips win small, global wins large, fusion
beats both. **The design is validated; the target was mis-specified.**

**The gate that should have been set.**

> `AP_small ≥ +0.15` **and** `AP_large` not worse than the control.

That would have passed the first clause and failed loudly on the second,
pointing straight at truncation instead of leaving an ambiguous aggregate.

**Lesson.** Operating rule #4 — "never report a bare mAP" — applies to the
**gate**, not just to the report. A pass/fail threshold on a single scalar,
averaged over a 15:1-imbalanced 20-class problem, cannot isolate the mechanism it
was written to test.

---

## O7 — Fusion was subtracting information about large objects

**Problem.** Follow-on from O6. Note in the ablation above that
**strips + global (AP_L 0.4227) is worse than global alone (AP_L 0.4403)**.
Adding the strip branch makes large-object detection *worse*.

**Root cause.** A strip physically cannot represent a box wider than 1000 px, so
it emits a 1000 px stump. WBF then averages that stump with the global branch's
correct box, dragging the fused coordinates inward. For large objects the strips
are not adding information — they are subtracting it. This is the O2 truncation
defect resurfacing at *inference* time rather than at labelling time.

**Fix (no retraining required).** `drop_strip_truncated()` — the inference-time
twin of `strip_policy="drop_truncated"`. A strip prediction touching an
**interior seam** (a crop boundary, as opposed to the real image border) was cut
off by the tiling and is suppressed. `interior_seams()` encodes which edges are
which: strip 0's left edge is the image border but its right edge is a crop;
strip 2 is the reverse; strip 1 is a crop on both sides.

Nothing is lost by dropping these: the 277 px overlap means a genuine defect near
a seam is seen whole by the neighbouring strip, and the global branch carries
every ultra-wide box at full extent by construction.

**Why this before the retrain.** It reuses the existing `best.pt` and costs
minutes, whereas `strip_policy="drop_truncated"` costs ~12 GPU-hours. If the
diagnosis is right, the cheap fix should recover most of the AP_large gap — and
that result tells us whether the retrain is worth funding.

**Result — the fix works, and the M3 gate now passes.**

Sweep (`artifacts/reports/postprocess_sweep.json`, 400 val images, 12 variants,
all on the same `best.pt`):

| variant | mAP@0.5 | AP_S | AP_L | detections |
|---|---|---|---|---|
| baseline (M3 as evaluated) | 0.4455 | 0.3660 | 0.4112 | 20,775 |
| edge downweight 0.5 | 0.4732 | 0.3670 | 0.4496 | 20,782 |
| edge downweight 0.25 | 0.4785 | 0.3651 | 0.4658 | 20,802 |
| **edge_policy=drop** | **0.4805** | 0.3688 | **0.4757** | 17,936 |

Confirmed on the **full 1,191-image fold** as `m3b`:

| | mAP@0.5 | mAP@.5:.95 | AP_S | AP_M | AP_L | detections |
|---|---|---|---|---|---|---|
| M2 | 0.3905 | 0.1770 | 0.2129 | 0.3369 | 0.3483 | 33,169 |
| M3 | 0.4464 | 0.2050 | 0.4374 | 0.4409 | 0.3774 | 62,838 |
| **M3b** | **0.4821** | **0.2239** | 0.4393 | 0.4455 | **0.4273** | 53,404 |

**M3b − M2 = +0.0916 → the +0.08 gate that M3 failed now PASSES**, at zero
retraining cost.

**Why this is causal and not a lucky threshold.** The three classes that gained
most from the fix are precisely the three the defect damaged most:

| class | M2 | M3 (damaged) | M3b (fixed) | recovery |
|---|---|---|---|---|
| hundred-feet | 0.4665 | 0.3026 | **0.4960** | +0.1934 |
| starch-spot | 0.7135 | 0.3865 | 0.5748 | +0.1882 |
| flower-board-skip | 0.7173 | 0.4029 | 0.5872 | +0.1843 |

And it is surgical: small-object classes are untouched (hairball +0.0007,
broken-spandex −0.0071). Plus a monotonic dose-response across suppression
strengths, and fewer detections (62,838 → 53,404) — it deletes wrong boxes
rather than inventing right ones.

**Residual damage, and what it implies.** Four classes remain below M2:
starch-spot −0.139, flower-board-skip −0.130, misc-weave −0.099,
density-band −0.052. Inference-time filtering cannot undo the fact that the
model was *trained* on truncated labels. That residue is the precise, quantified
target for `strip_policy="drop_truncated"` retraining — which now has a
measurable hypothesis rather than a hunch.

**Lesson.** When an ablation shows that adding a component *hurts* a metric, that
is a measurement of a specific defect, not noise to average away. Chase the
mechanism. And prefer the cheap experiment that discriminates between hypotheses
over the expensive one that assumes you already know the answer — 40 lines of
fusion logic recovered what a 12-hour retrain was queued to attempt.

---

## O8 — TTA made things worse, which exposed a third bug

**Problem.** Test-time augmentation (horizontal flip) scored **0.4176** against a
**0.4455** baseline. An augmentation that reliably helps in the literature was
reliably hurting.

**How it was discovered.** It was a row in the O7 sweep. Had TTA merely failed to
help it would have been written off as "doesn't transfer to fabric"; scoring
*below* baseline was implausible enough to be worth reading the code for.

**Root cause.** `predict_image` passed `n_views=len(views)` to
`weighted_box_fusion`. That is **4**. With `tta_hflip` there are **8** prediction
passes (4 views × 2 flips). `conf_type="box_and_model"` scales a cluster's
confidence by `min(cluster_size, n_views) / n_views`, so with 8 passes the ratio
saturates at 1.0 — a box seen by only half the passes kept **full** confidence.

TTA was therefore silently disabling the single-view false-positive penalty. And
that penalty is the single largest lever in the whole sweep: `conf_type=avg`
(i.e. no penalty) costs **−0.0793**, the biggest negative row measured.

**Fix.** `n_passes = len(views) * (2 if cfg.tta_hflip else 1)` — count prediction
*passes*, not view *geometries*.

**Guard.** `test_box_and_model_penalty_scales_with_pass_count` asserts a 4-box
cluster scores 0.8 under 4 passes and 0.4 under 8.

**Note on the affected rows.** The two TTA rows in the round-1 sweep table were
produced *before* this fix and are therefore invalid; they are retested in the
combos round. No other row is affected, because every other variant runs with
`tta_hflip=False`, where `n_passes == len(views)` exactly as before. `m3b` is
unaffected, so the headline number stands.

**Lesson.** A parameter that means "how many independent observations were
there?" must be derived from the code path that actually generates them, never
passed alongside it as a parallel constant — the two drift the moment a feature
flag changes the count. And an "improvement" that makes things *worse* is a bug
report, not a null result.

---

## O9 — I nearly shipped a hyperparameter that was pure selection bias

**Problem.** A sweep found an apparent optimum at `fuse_iou = 0.60` combined with
TTA, worth **+0.021 mAP** over the shipped configuration. It was one step from
being promoted to the final submission.

**What made it suspicious.** The neighbouring settings gave
0.55 → **0.4879**, 0.60 → **0.5011**, 0.65 → **0.4917**. A 0.013 spike between
adjacent values of a smooth threshold parameter, measured on 400 images, has the
shape of sampling variance at least as much as the shape of an optimum. Real
threshold optima are usually broad; this one was a spike.

**The deeper flaw.** Four consecutive sweep rounds had selected a winner on the
**same 400 images they scored**. Picking the maximum of ~25 configurations on one
sample inflates the winner's apparent score even when every configuration is
genuinely equivalent — the winner is partly being rewarded for fitting that
sample's noise.

**How it was tested.** Re-ran the `fuse_iou` grid on val images **400–800**, a
subsample disjoint from the 0–400 on which the value had been chosen.

| variant | imgs 0–400 (selection) | imgs 400–800 (disjoint) |
|---|---|---|
| edge=drop + iou 0.55 + TTA | 0.4879 | **0.5152** (best) |
| edge=drop + iou 0.575 + TTA | — | 0.5135 |
| **edge=drop + iou 0.60 + TTA** | **0.5011** (best) | 0.5113 (3rd) |
| edge=drop + iou 0.65 + TTA | 0.4917 | 0.5108 |
| edge=drop + iou 0.625 + TTA | — | 0.5089 |

**The peak did not survive.** The ordering reshuffles completely, 0.60 falls from
1st to 3rd, the default 0.55 wins, and the entire spread across five settings is
**0.0063** — noise. The "+0.021" was selection bias.

**What did survive.** TTA itself, reproducibly and much more modestly:

| | imgs 0–400 | imgs 400–800 |
|---|---|---|
| edge=drop | 0.4805 | 0.5094 |
| edge=drop + TTA | 0.4879 | 0.5152 |
| **TTA gain** | **+0.0074** | **+0.0058** |

**Resolution.** `fuse_iou` stays at its 0.55 default. TTA is adopted as `m3c` on
the strength of reproducing on both samples, at 2× inference cost.

**Note on absolute levels.** The two subsamples score ~0.48 and ~0.51 for
identical configurations, because they contain different images of different
difficulty. Only *within-sample ordering* is interpretable — which is a second,
independent reason the cross-sample check was necessary.

**Standing caveat this exposes.** All post-processing hyperparameters
(`edge_policy`, `fuse_iou`, TTA) were tuned on **val fold 0** and the headline
numbers are reported on **val fold 0**. Even with the disjoint check, that is
mildly optimistic. The clean protocol is to tune on fold 1 and report fold 0 —
the 5-fold split exists precisely to permit this. Recorded as a genuine
limitation, not a technicality.

The **model weights** carry no such caveat: M2 and M3 training never saw fold 0,
so the +105% AP_small result and the M2 → M3 comparison are unaffected. It is
specifically the last ~0.01 from post-processing that is soft.

**Lesson.** Selecting a configuration on the data you report it on is a form of
overfitting that produces no warning signal — the number simply looks good. The
cost of a disjoint check is one extra run; the cost of skipping it is shipping a
finding that does not exist. Be most suspicious of a result exactly when it is
the one you were hoping for.

---

## O10 — A refactor silently deleted every detection, and the check said "OK"

**Problem.** Splitting `predict_image` into `predict_image` + `predict_array`
(so the serving layer could work from an uploaded byte stream) caused the ONNX
parity check to report **0.0000 mAP with zero detections — for both models**.

**Root cause — variable shadowing.** The new method takes a `name` parameter for
the image file name. Inside it, the per-view loop already used `name`:

```python
def predict_array(self, img, *, name: str = "array"):
    ...
    for i, res in enumerate(results):
        name, crop, tile = views[i % len(views)]   # overwrites the parameter
```

Before the refactor `name` was a harmless local. After it, the loop overwrote
the parameter, so every prediction came back identified as `"g"` (the last
view) instead of its file name. `to_coco_detections` looks predictions up **by
file name**, matched nothing, and dropped all of them.

No exception, no warning — just a clean, plausible-looking zero.

**The second failure — the check gave a false pass.** The parity script compared
the two mAP values, found them equal, and printed **"PARITY OK"**. Both were
zero. *Two broken things agree perfectly.* An equality test with no liveness
test is not a test.

**Fix.**
1. Rename the loop variable to `_view_name`.
2. Make the parity check assert **liveness before agreement**: it now fails as
   `INVALID` if either model emits zero detections, or if the PyTorch baseline
   is implausibly low, *before* it is allowed to compare the two.
3. `tests/test_pipeline.py::test_predict_array_returns_the_image_name_not_a_view_label`
   pins the behaviour with a stub model, so it needs no GPU and no weights.

**After the fix — the real parity result:**

| | mAP@0.5 | mAP@.5:.95 | detections | s/img |
|---|---|---|---|---|
| PyTorch `.pt` | 0.5313 | 0.2507 | 6,120 | 0.114 |
| ONNX `.onnx` | 0.5305 | 0.2494 | 6,139 | 0.141 |

Delta **0.0008 (0.16%)** — FP16 noise. Note ONNX is **slower** here; the reason
to deploy it is image size and dependency isolation, not latency.

**Did this affect any published number?** No. Every reported result (M2, M3,
M3b, M3c) was computed *before* this refactor, and re-verified after the fix.

**Lesson.** Two lessons, and the second is the bigger one. (1) Adding a
parameter whose name already exists as a local is a silent overwrite in Python —
there is no shadowing warning. (2) **A comparison test must prove the thing
under test is alive before it compares.** "The numbers match" is worthless if
the numbers are zero, and a green check that means nothing is more dangerous
than no check at all.

---

## O11 — The API promised a threshold it did not honour

**Problem.** Requesting `POST /predict?conf=0.25` returned a detection scoring
**0.076**.

**Root cause.** `conf` was passed to the *model*, but the pipeline runs WBF
afterwards with `conf_type="box_and_model"`, which multiplies a cluster's score
by `min(views_that_saw_it, n_views) / n_views`. A box could clear 0.25 at the
model and emerge at 0.076 after down-weighting. The endpoint was thresholding
one quantity and reporting a different one.

**Fix.** The model floor is now a fixed low `MODEL_CONF_FLOOR = 0.05` — WBF
*needs* weak candidates to form clusters, and filtering at the model would
delete the very evidence that determines the final score — and the caller's
threshold is applied to the **fused** score instead.

A side effect worth noting: the surviving detection's score *rose* 0.318 →
0.385, because the lower floor let more views join its cluster and raised the
`box_and_model` factor. The fusion behaving exactly as designed.

**Guard.** The API test asserts every returned score satisfies the requested
threshold.

**Lesson.** When a pipeline transforms scores after the point where a filter is
applied, the filter is measuring a different quantity than the one you return.
Threshold at the boundary you report from.

---

## O12 — The retrain that closed the question by failing

**Hypothesis.** `drop_strip_truncated` fixes truncated predictions at
*inference*; it cannot undo the fact that the model was *trained* on 993
truncated labels. Retraining with `strip_policy="drop_truncated"` should
therefore recover more — and four classes were still below the M2 control as a
quantified target.

**Outcome. The hypothesis was wrong.** M4c scored **0.4935** against M3c's
**0.4992** (−0.0057). Twelve GPU-hours, no improvement.

**But the experiment paid for itself**, because the design isolated something
the headline could not:

| training labels | no seam filter | + seam filter | filter gain |
|---|---|---|---|
| `clip` (M3) | 0.4464 | 0.4821 | **+0.0357** |
| `drop_truncated` (M4) | 0.4775 | 0.4776 | **+0.0001** |

**The seam filter is worth +0.036 with truncated labels and nothing with clean
ones.** This is why the three-config evaluation (`m4` / `m4b` / `m4c`) was worth
running instead of just the best one: the *pure* label-policy row is what makes
the mechanism visible.

**What it establishes.** The filter removes predictions the model learned to make
*from truncated labels*. Train on clean labels and it never emits stumps, so
there is nothing to remove. The two fixes are **redundant, not complementary** —
the same defect attacked at two points. And the cheaper point is the better one:
inference-time correction (0.4821) beats training-time correction (0.4776) at
12 GPU-hours less.

**Why the label fix underperforms.** `drop_truncated` removes 2,792 real labels
and converts 2,180 crops to pure background (`build_m4.json` vs `build_m3.json`).
The model loses positive signal, visible directly as **AP_S 0.4620 → 0.4256**.
Filtering at inference keeps every training example and cleans up afterwards.

> **The seam problem is a fusion defect, not a training defect.**

**Qualification, not buried.** M4c beats M3c on **AP_large (0.4318 vs 0.4092)**
and **AP_medium (0.4986 vs 0.4750)**. If large-defect recall mattered more than
aggregate mAP — plausible on a real line, where a wide defect ruins a whole bolt
— **M4c would be the better model.** Both checkpoints are kept.

**Process note — an error of my own.** The training run wrote to
`e02_tiled_droptrunc-4`, Ultralytics having auto-incremented past three
earlier killed attempts. I renamed that directory to the canonical name **while
the process was still alive**: all 30 epochs were done and the weights saved and
stripped, but it was still writing its final plots, and it crashed on
`FileNotFoundError: BoxPR_curve.png`. The checkpoint was verified intact
afterwards (38.7 MB, 20,068,428 params, loads cleanly) and only the diagnostic
PNGs were lost, but that was luck. **Wait for a process to exit before touching
its output directory** — "the file I want already exists" is not the same as
"the process is finished".

**Lesson.** A negative result that *explains* itself is worth more than a
positive one that does not. This run did not improve the score; it converted "the
seam filter helps" into "the seam filter helps *because* the model was trained on
truncated labels, and fixing the labels instead is strictly worse" — which is a
mechanism, not a correlation.

---

## O13 — Deployment: three failures, three different signatures

Getting the demo onto Streamlit Cloud took three fixes, and the instructive part
is that **each one presented completely differently**.

### 1. `ImportError` on `cv2` — redacted

`ultralytics` declares `opencv-python` (the GUI build, linking `libGL.so.1`) and
installs torch (~800 MB) even to run an ONNX graph. On a Debian-trixie container
that is a renamed apt package, a memory ceiling and a wheel-availability risk at
once. Patching `packages.txt` twice would have been fixing symptoms.

**Fix:** `fdd.inference.onnx_backend.OnnxYOLO` drives the graph with
numpy + onnxruntime. Dependency tree collapses to four packages, no system
libraries. Verified identical: mAP 0.6164 (ultralytics) vs 0.6165 (numpy).

### 2. `ModuleNotFoundError: No module named 'fdd.data'` — and this one was mine

`.gitignore` line 2 was **unanchored**:

```
data/
```

which matches a directory of that name at *any* depth. It excluded the intended
33 GB dataset **and the entire `src/fdd/data/` package**. The commit succeeded,
82 files looked plausible, and the repo was silently incomplete. It only
surfaced on a fresh clone in the deployment container.

**Fix:** anchor to `/data/`. **Verification changed too** — a fresh `git clone`
into a temp directory, importing exactly what the entry point imports. That is
the consumer's view; `git ls-files` is the producer's, and it is what let this
through.

### 3. "Oh no." — no traceback at all

The generic page means the **process was killed**. An OOM kill is not a Python
exception, so the error handler added for (2) could not catch it. Measured peak
RSS on the 4-view path at imgsz=1024:

| mode | peak RSS | time |
|---|---|---|
| default | **1,956 MB** | 1.9 s |
| `low_memory` | **163 MB** | 4.8 s |

Batch size barely mattered — onnxruntime's **CPU arena allocator** grows and
never releases. Against a ~2.7 GB ceiling with Streamlit and pandas also
resident, that is fatal. **Chunking alone would not have fixed it**, which is
why measuring first mattered.

**Fix:** `low_memory=True` (arena and mem-pattern off, threads capped) plus
`max_batch=1`. 12× the headroom for 2.5× the latency. Verified not to change
predictions: 18/18 boxes identical across 5 images.

### A wrong hypothesis, recorded

Between (1) and (2) I pinned `.python-version` to 3.11, believing onnxruntime
had no Python 3.14 wheels. The environment table disproved it — the container
ran 3.14.6 with numpy 2.5.1, cv2 5.0.0, onnxruntime 1.28.0, all present. The pin
was removed. What *did* pay off from that commit is the error surfacing: it is
the only reason (2) was diagnosable in minutes rather than by guesswork.

**Lesson.** Only one of these three left a usable traceback. The first needed
inference from a single visible path fragment, the third needed a measurement
because a killed process says nothing at all. **Build the observability before
the diagnosis** — and when the platform redacts your errors, print your own.

---

## O14 — The demo hid a correct detection behind its own threshold

**Report.** A user uploaded a training-set image with a clearly visible defect.
The app returned **0 detections**.

**It was not a miss.** The model found it:

```
three-silk   score 0.284   x=[2083,2109] y=[238,527]
```

Ground truth for that image: `three-silk @ x=2083, 21 × 203`. A near-exact match
— hidden by the app's **0.30** default threshold, missing by 0.016.

**Root cause — a structural property of the fusion I had not worked through.**
`conf_type="box_and_model"` scales a detection by `min(views_that_saw_it,
n_views) / n_views` with `n_views = 4`. But the three strips overlap in only two
narrow bands:

| region | views that can see it |
|---|---|
| x ∈ [723,1000) or [1446,1723) | 3 |
| **everything else (~77% of the width)** | **2** |

**No point in the image is visible to all four views.** The best achievable
multiplier is 0.75 and the typical one is 0.5, so every score is compressed —
and edge regions are penalised harder than overlap regions. The same defect
scores 0.284 under `box_and_model`, 0.569 under `avg`, 0.675 under `max`.

**What was fixed.** The demo default threshold drops to **0.10**, the slider
range narrows to 0.02–0.80, and both the explainer and the empty-result message
now state that scores are view-count weighted and that 0.10 is a strong
detection. The empty-result message became a `warning` that says to lower the
threshold, rather than a `success` that implies clean fabric.

**What was deliberately NOT changed.** The scoring itself. `box_and_model` is
worth a measured **+0.079 mAP** and is the configuration behind every number in
`RESULTS.md`. Silently altering it to make a demo look better would invalidate
the results table.

**Open item for future work.** `n_views` should arguably be *the number of views
that can actually see this location* (2 or 3) rather than the constant 4. That
would decompress the scores and remove the edge-region bias. It is a real
improvement, it changes every reported number, and so it needs a full
re-evaluation rather than a quick edit — recorded here rather than acted on.

**Lesson.** mAP is **rank**-based, so a monotone score distortion barely moves it
— `box_and_model` measured as a clear win and nothing flagged the compression.
But a human-facing threshold consumes score *values*, not ranks. **A metric that
is invariant to a defect will not warn you the defect exists.** The demo, not the
benchmark, is what exposed it.

---

_Further obstacles are appended below as they are measured._
