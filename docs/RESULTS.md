# Results

Every row is produced by `notebooks/01_master_pipeline.ipynb` and appended
automatically. Operating rule #4: **never a bare mAP** — per-class AP and S/M/L
bucket AP accompany every entry. Operating rule #8: nothing is written here
unless the run actually finished.

---

## Scoreboard — Jin et al. 2025, Table 4

Same dataset, same 20 classes, same 5,913 images. This is the only external
comparison this project makes.

| Model | P | R | mAP@0.5 | FPS |
|---|---|---|---|---|
| Faster R-CNN | 0.485 | 0.350 | 0.355 | 25.0 |
| Cascade R-CNN | 0.520 | 0.433 | 0.421 | 35.1 |
| YOLOv5 | 0.490 | 0.380 | 0.325 | 118.0 |
| YOLOv8 | 0.516 | 0.416 | 0.427 | 103.5 |
| **Improved YOLOv8 (Jin et al.)** | **0.534** | **0.459** | **0.442** | 110.2 |

> Kang & Yang 2025's 72.3% is **excluded on purpose** — 8 classes, 3,534 images,
> rare classes deleted. Different benchmark (risk R10).

---

## Our runs

All numbers below are **full-image COCO** (pycocotools, 101-point AP) on val
fold 0 — 1,191 held-out images, 1,912 boxes. Never on tiles (risk R4).

| ID | Milestone | Config | mAP@0.5 | mAP@.5:.95 | mAP@0.75 | AR@100 | AP_S | AP_M | AP_L | s/img | training |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e00 | M2 | yolo11m · 640² · 60 ep | 0.3905 | 0.1770 | 0.1344 | 0.3520 | 0.2129 | 0.3369 | 0.3483 | 0.02 | 2.48 h |
| e01 | M3 | 3×1000² strips + global · 30 ep · WBF | 0.4464 | 0.2050 | 0.1491 | 0.4397 | 0.4374 | 0.4409 | 0.3774 | 0.13 | 12.2 h |
| e01b | M3b | same weights, seam-truncated strips dropped | 0.4821 | 0.2239 | 0.1648 | 0.4403 | 0.4393 | 0.4455 | **0.4273** | 0.11 | +0 h |
| e01c | **M3c** | same weights, M3b **+ hflip TTA** | **0.4992** | **0.2345** | **0.1809** | **0.4599** | **0.4620** | **0.4750** | 0.4092 | 0.22 | **+0 h** |
| e02 | M4 | **drop_truncated labels** · 30 ep, no seam filter | 0.4775 | 0.2165 | — | — | 0.4241 | 0.4452 | 0.4178 | 0.11 | 12.1 h |
| e02b | M4b | drop_truncated **+ seam filter** | 0.4776 | 0.2166 | — | — | 0.4234 | 0.4454 | 0.4188 | 0.11 | +0 h |
| e02c | M4c | drop_truncated + seam filter **+ TTA** | 0.4935 | 0.2268 | — | — | 0.4256 | **0.4986** | **0.4318** | 0.22 | +0 h |
| | | **M3c − M2 (best)** | **+0.1087** | +0.0575 | +0.0465 | +0.1079 | **+0.2491** | +0.1381 | +0.0609 | | |

### M4 — the label-side fix: a negative result that proved the mechanism

**M4c scored 0.4935 against M3c's 0.4992 (−0.0057). The retrain did not win;
M3c stands as the best configuration.** Recorded as a negative result rather
than dropped.

The experiment was still worth its 12 GPU-hours, because the `m4` vs `m4b`
comparison answers a question the M3 work could not:

| training labels | without seam filter | with seam filter | gain from the filter |
|---|---|---|---|
| **`clip`** (M3) | 0.4464 | 0.4821 | **+0.0357** |
| **`drop_truncated`** (M4) | 0.4775 | 0.4776 | **+0.0001** |

**The seam filter is worth +0.036 with truncated labels and nothing at all with
clean ones.** That is a decisive confirmation of the mechanism: the filter works
by removing predictions the model *learned to make from truncated labels*. Train
on clean labels and it never emits stumps, so there is nothing left to filter.

**The two fixes are redundant, not complementary** — the same defect attacked at
two different points in the pipeline.

**And the cheaper fix is the better one.** Correcting at inference (0.4821) beats
correcting at training (0.4776) while costing 12 GPU-hours less. The likely
reason is visible in the build report: `drop_truncated` removes 2,792 real
labels and converts 2,180 crops to pure background, so the model loses positive
signal — which shows up directly as **AP_S falling 0.4620 → 0.4256**.

> **Conclusion:** the seam problem is a **fusion defect, not a training defect.**

**One honest qualification.** M4c beats M3c on **AP_large (0.4318 vs 0.4092)** and
**AP_medium (0.4986 vs 0.4750)**, losing only on small objects. If large-defect
recall were the operational priority rather than aggregate mAP, **M4c would be
the better model** despite the lower headline. Both checkpoints are retained.

*Note: `mAP@0.75` and `AR@100` are omitted for the M4 rows only because the
comparison of interest is the size buckets; the values are in
`artifacts/reports/eval_m4*.json`.*

**M3b and M3c reuse `e01_tiled1000/weights/best.pt` completely unchanged.** Only
the inference configuration differs — see `OBSTACLES.md` O7 and O9. The final
**+0.053 over M3 cost zero additional training.**

Ultralytics' own validator (different AP integration, and for M3 scored on
*tiles*) reported 0.4328 for M2 and 0.4381 for M3. Those are convergence
signals, not the scoreboard.

### Gates

- **M2** — expected 0.35–0.50, reproducing the published failure mode.
  **PASSED at 0.3905** (Jin et al. YOLOv8 = 0.427). No split leak.
- **M3** — required **≥ +0.08** over M2. **FAILED at +0.0560.**
- **M3b** — same gate, after the fusion fix. **PASSED at +0.0916.**
- **M3c** — same gate, after adding TTA. **PASSED at +0.1087.**

### Which configuration to use

**M3c maximises aggregate mAP. M3b is the better operational model.** TTA trades
large-object accuracy for small: AP_L falls 0.4273 → 0.4092 (−0.018) while AP_S
rises +0.023 and AP_M +0.030, and inference doubles (0.11 → 0.22 s/img). If
large-defect recall or throughput matters on the line, use M3b.

⚠️ **Post-processing was tuned on val fold 0 and is reported on val fold 0.** Even
with the disjoint-subsample check in O9, that is mildly optimistic; the clean
protocol is to tune on fold 1 and report fold 0. The **model weights** carry no
such caveat — M2 and M3 training never saw fold 0 — so the +117% AP_small result
and the M2 → M3 comparison are unaffected. Only the last ~0.05 from
post-processing is soft.

Also unexplained and recorded as such: TTA measured **+0.0074 / +0.0058** on two
400-image subsamples but **+0.0171** on the full fold. The full fold is
authoritative, but the 2.5× discrepancy has no explanation and one is not
invented here.

The M3 failure is retained above rather than overwritten: it was a real result
that localised a real defect, and the sequence M3 → diagnosis → M3b is the
evidence that the fix is causal rather than a lucky threshold.

### M3b — the fusion fix

A strip is 1000 px wide and the image is 2446 px, so a strip **cannot represent**
a box wider than 1000 px. Faced with a full-width defect it emits a ~1000 px
stump. WBF then averages three stumps against the global branch's one correct
box and drags the fused coordinates inward, converting a correct detection into
a miss.

`drop_strip_truncated()` suppresses strip predictions that touch an **interior
seam** (a crop boundary) while keeping those touching the real image border.
Nothing is lost: the 277 px overlap means a genuine defect near a seam is seen
whole by the neighbouring strip, and the global branch carries every ultra-wide
box at full extent by construction.

**The fix recovers exactly what the defect damaged** — the three biggest gains
are the three biggest regressions:

| class | M2 | M3 (damaged) | M3b (fixed) | recovery |
|---|---|---|---|---|
| hundred-feet | 0.4665 | 0.3026 | **0.4960** | +0.1934 |
| starch-spot | 0.7135 | 0.3865 | 0.5748 | +0.1882 |
| flower-board-skip | 0.7173 | 0.4029 | 0.5872 | +0.1843 |

Small-object classes are untouched (hairball +0.0007, broken-spandex −0.0071),
so it is surgical, not a precision/recall trade. Detections fall 62,838 →
53,404: it removes wrong boxes rather than inventing right ones.

### Post-processing sweep (400 val images, one knob per row)

| variant | mAP@0.5 | delta | AP_S | AP_L |
|---|---|---|---|---|
| **edge_policy=drop** | **0.4805** | **+0.0349** | 0.3688 | **0.4757** |
| edge downweight 0.25 | 0.4785 | +0.0329 | 0.3651 | 0.4658 |
| edge downweight 0.5 | 0.4732 | +0.0277 | 0.3670 | 0.4496 |
| fuse_iou=0.65 | 0.4606 | +0.0150 | 0.3493 | 0.4465 |
| baseline (M3) | 0.4455 | — | 0.3660 | 0.4112 |
| soft-NMS after WBF | 0.4439 | −0.0016 | 0.3677 | 0.4121 |
| global only | 0.4251 | −0.0204 | 0.2355 | 0.3984 |
| fuse_iou=0.45 | 0.4144 | −0.0311 | 0.3588 | 0.3838 |
| conf_type=avg | 0.3662 | **−0.0793** | 0.3035 | 0.3403 |
| strips only | 0.3324 | −0.1131 | 0.3736 | 0.2830 |

Two incidental findings: `conf_type="box_and_model"` is the largest single lever
in the system (**+0.0793** over plain averaging), and WBF at IoU 0.55 is
*over*-merging — 0.45 → 0.55 → 0.65 is monotonically increasing, because
same-class defects on this fabric genuinely cluster (a run of knots along one
weft line).

> The two TTA rows from this sweep are omitted: they ran before the `n_views`
> fix (`OBSTACLES.md` O8) and are invalid. Every other row is unaffected, since
> they all run with `tta_hflip=False`.

### What the M3 gate failure does and does not mean

It does **not** mean the tiling is wrong. The pre-registered prediction was that
`AP_small` must rise sharply, concentrated in the physically small classes:

* **AP_small 0.2129 → 0.4374 (+105%)** — more than doubled.
* Largest class gains: broken-spandex **+0.368**, knot +0.198, three-silk +0.195,
  stain +0.184, hairball **+0.181** (0.047 → 0.229, i.e. from "never finds it"
  to functional).
* Recall +0.088; 15 of 20 classes improved.

Native resolution is confirmed as the dominant variable. The aggregate fell
short because **five large/wide classes regressed** — starch-spot −0.327,
flower-board-skip −0.314, hundred-feet −0.164, misc-weave −0.108,
density-band −0.070 — which is the *truncation* defect predicted before training
(see `DECISIONS.md` D2/D3 and the README correction): 993 boxes (10.4%) are kept
by the strips only as clipped fragments, teaching a wrong extent.

The fusion ablation isolates it exactly. See below.

### Fusion ablation (250-image subsample — compares variants, not a headline)

| views | mAP@0.5 | AP_S | AP_M | AP_L | s/img |
|---|---|---|---|---|---|
| strips only | 0.3642 | **0.4570** | 0.4100 | 0.2684 | 0.08 |
| global only | 0.4508 | 0.3381 | 0.4261 | **0.4403** | 0.03 |
| **strips + global (WBF)** | **0.4568** | **0.4771** | **0.4608** | 0.4227 | 0.11 |

Every prediction in the design holds: strips beat global on small objects,
global beats strips on large ones, and fusing beats either alone. The
architecture is right; the strip **label policy** is what costs the points.

### Next experiment (highest expected gain ÷ cost)

`strip_policy="drop_truncated"` retraining — already implemented in
`dataset_builder.build_tiled`. **The M3b result sharpened this from a hunch into
a quantified hypothesis.** Inference-time filtering cannot undo the fact that the
model was *trained* on 993 truncated labels, and exactly four classes remain
below the M2 control:

| class | M2 | M3b | residual |
|---|---|---|---|
| starch-spot | 0.7135 | 0.5748 | −0.1387 |
| flower-board-skip | 0.7173 | 0.5872 | −0.1301 |
| misc-weave | 0.4122 | 0.3135 | −0.0988 |
| density-band | 0.1244 | 0.0723 | −0.0522 |

That is the retrain's measurable target. Cost ~12 GPU-hours.

### Versus the scoreboard

| model | mAP@0.5 |
|---|---|
| Jin et al. YOLOv8 | 0.427 |
| Jin et al. best published | 0.442 |
| ours — M3 | 0.4464 |
| ours — M3b | 0.4821 |
| **ours — M3c (stock YOLO11m, 30 ep, no architecture changes)** | **0.4992** |

⚠️ Not a controlled comparison: ours is COCO protocol on our fold-0 split,
theirs is their protocol on their split. The master prompt designates Table 4
as the scoreboard, so it is recorded here — but the honest claim is "above the
published band on our split", not "state of the art".

### Submission (M4)

**`artifacts/predictions/result_testB_m3c.json`** — 54,015 detections over 1,823
of 1,830 extractable testB images, **schema VALID**, 0 degenerate boxes. testB is
1,830/1,842 because 12 archive members are corrupt (see README → Data integrity).

| file | config | detections | images |
|---|---|---|---|
| `result_testB_m3.json` | M3 | 62,642 | 1,822 |
| `result_testB_m3b.json` | M3b | 52,847 | 1,821 |
| **`result_testB_m3c.json`** | **M3c (current)** | **54,015** | **1,823** |

Earlier files are retained rather than deleted: the progression is the evidence
that each fix did what it claimed.

---

## Detailed reports

_Appended automatically by `scripts/20_evaluate.py`._


## M2 baseline 640

### M2 baseline 640

images 1191 · GT boxes 1912 · detections 33169

| metric | value |
|---|---|
| **mAP@0.5** | **0.3905** |
| mAP@0.5:0.95 | 0.1770 |
| mAP@0.75 | 0.1344 |
| AR@100 | 0.3520 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.2129 |
| medium | 0.3369 |
| large | 0.3483 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.6192 | 0.2682 |
| 2 | stain | 0.2690 | 0.1171 |
| 3 | three-silk | 0.6089 | 0.2509 |
| 4 | knot | 0.4292 | 0.1462 |
| 5 | flower-board-skip | 0.7173 | 0.4865 |
| 6 | hundred-feet | 0.4665 | 0.2453 |
| 7 | hairball | 0.0474 | 0.0140 |
| 8 | coarse-warp | 0.6292 | 0.2742 |
| 9 | loose-warp | 0.3944 | 0.1433 |
| 10 | broken-warp | 0.1607 | 0.0693 |
| 11 | hanging-warp | 0.2575 | 0.0791 |
| 12 | coarse-weft | 0.4282 | 0.1555 |
| 13 | weft-shrink | 0.1442 | 0.0447 |
| 14 | starch-spot | 0.7135 | 0.4439 |
| 15 | warping-knot | 0.3626 | 0.1087 |
| 16 | star-skip | 0.4325 | 0.1785 |
| 17 | broken-spandex | 0.1902 | 0.0623 |
| 18 | density-band | 0.1244 | 0.0625 |
| 19 | abrasion-mark | 0.4021 | 0.1807 |
| 20 | misc-weave | 0.4122 | 0.2101 |


## M3 tiled 1000 + global

### M3 tiled 1000 + global

images 1191 · GT boxes 1912 · detections 62838

| metric | value |
|---|---|
| **mAP@0.5** | **0.4464** |
| mAP@0.5:0.95 | 0.2050 |
| mAP@0.75 | 0.1491 |
| AR@100 | 0.4397 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4374 |
| medium | 0.4409 |
| large | 0.3774 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.7802 | 0.3678 |
| 2 | stain | 0.4529 | 0.2246 |
| 3 | three-silk | 0.8037 | 0.3787 |
| 4 | knot | 0.6275 | 0.2592 |
| 5 | flower-board-skip | 0.4029 | 0.1964 |
| 6 | hundred-feet | 0.3026 | 0.1326 |
| 7 | hairball | 0.2285 | 0.0949 |
| 8 | coarse-warp | 0.7270 | 0.3641 |
| 9 | loose-warp | 0.5627 | 0.2364 |
| 10 | broken-warp | 0.2635 | 0.1573 |
| 11 | hanging-warp | 0.3223 | 0.0990 |
| 12 | coarse-weft | 0.5555 | 0.2443 |
| 13 | weft-shrink | 0.1641 | 0.0681 |
| 14 | starch-spot | 0.3865 | 0.1943 |
| 15 | warping-knot | 0.5213 | 0.2225 |
| 16 | star-skip | 0.4721 | 0.2299 |
| 17 | broken-spandex | 0.5577 | 0.2645 |
| 18 | density-band | 0.0544 | 0.0170 |
| 19 | abrasion-mark | 0.4384 | 0.2250 |
| 20 | misc-weave | 0.3045 | 0.1226 |


## M3b tiled + global, seam-truncated strips dropped

### M3b tiled + global, seam-truncated strips dropped

images 1191 · GT boxes 1912 · detections 53404

| metric | value |
|---|---|
| **mAP@0.5** | **0.4821** |
| mAP@0.5:0.95 | 0.2239 |
| mAP@0.75 | 0.1648 |
| AR@100 | 0.4403 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4393 |
| medium | 0.4455 |
| large | 0.4273 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.7796 | 0.3713 |
| 2 | stain | 0.4619 | 0.2285 |
| 3 | three-silk | 0.8088 | 0.3814 |
| 4 | knot | 0.6295 | 0.2593 |
| 5 | flower-board-skip | 0.5872 | 0.2959 |
| 6 | hundred-feet | 0.4960 | 0.2304 |
| 7 | hairball | 0.2292 | 0.0951 |
| 8 | coarse-warp | 0.7211 | 0.3616 |
| 9 | loose-warp | 0.5643 | 0.2372 |
| 10 | broken-warp | 0.2757 | 0.1656 |
| 11 | hanging-warp | 0.3226 | 0.0991 |
| 12 | coarse-weft | 0.5627 | 0.2470 |
| 13 | weft-shrink | 0.1772 | 0.0732 |
| 14 | starch-spot | 0.5748 | 0.3068 |
| 15 | warping-knot | 0.5219 | 0.2225 |
| 16 | star-skip | 0.4808 | 0.2342 |
| 17 | broken-spandex | 0.5506 | 0.2582 |
| 18 | density-band | 0.0723 | 0.0229 |
| 19 | abrasion-mark | 0.5121 | 0.2620 |
| 20 | misc-weave | 0.3135 | 0.1261 |


## M3c = M3b + hflip TTA

### M3c = M3b + hflip TTA

images 1191 · GT boxes 1912 · detections 73076

| metric | value |
|---|---|
| **mAP@0.5** | **0.4992** |
| mAP@0.5:0.95 | 0.2345 |
| mAP@0.75 | 0.1809 |
| AR@100 | 0.4599 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4620 |
| medium | 0.4750 |
| large | 0.4092 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.7927 | 0.3759 |
| 2 | stain | 0.4618 | 0.2326 |
| 3 | three-silk | 0.8162 | 0.3896 |
| 4 | knot | 0.6325 | 0.2595 |
| 5 | flower-board-skip | 0.6340 | 0.3355 |
| 6 | hundred-feet | 0.5012 | 0.2394 |
| 7 | hairball | 0.2544 | 0.1028 |
| 8 | coarse-warp | 0.7488 | 0.3771 |
| 9 | loose-warp | 0.5774 | 0.2346 |
| 10 | broken-warp | 0.2751 | 0.1712 |
| 11 | hanging-warp | 0.3090 | 0.0976 |
| 12 | coarse-weft | 0.5838 | 0.2621 |
| 13 | weft-shrink | 0.1954 | 0.0800 |
| 14 | starch-spot | 0.6237 | 0.3344 |
| 15 | warping-knot | 0.5427 | 0.2206 |
| 16 | star-skip | 0.4912 | 0.2377 |
| 17 | broken-spandex | 0.5429 | 0.2744 |
| 18 | density-band | 0.1066 | 0.0355 |
| 19 | abrasion-mark | 0.5667 | 0.2869 |
| 20 | misc-weave | 0.3279 | 0.1422 |


## M4b drop_truncated + seam filter

### M4b drop_truncated + seam filter

images 1191 · GT boxes 1912 · detections 44011

| metric | value |
|---|---|
| **mAP@0.5** | **0.4776** |
| mAP@0.5:0.95 | 0.2166 |
| mAP@0.75 | 0.1549 |
| AR@100 | 0.4284 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4234 |
| medium | 0.4454 |
| large | 0.4188 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.7960 | 0.3928 |
| 2 | stain | 0.4912 | 0.2218 |
| 3 | three-silk | 0.7915 | 0.3877 |
| 4 | knot | 0.6311 | 0.2549 |
| 5 | flower-board-skip | 0.4830 | 0.1945 |
| 6 | hundred-feet | 0.3711 | 0.1993 |
| 7 | hairball | 0.2839 | 0.1113 |
| 8 | coarse-warp | 0.6558 | 0.3115 |
| 9 | loose-warp | 0.5732 | 0.2310 |
| 10 | broken-warp | 0.2712 | 0.1485 |
| 11 | hanging-warp | 0.4004 | 0.1566 |
| 12 | coarse-weft | 0.5525 | 0.2526 |
| 13 | weft-shrink | 0.1614 | 0.0572 |
| 14 | starch-spot | 0.6730 | 0.3287 |
| 15 | warping-knot | 0.5131 | 0.2167 |
| 16 | star-skip | 0.4328 | 0.1969 |
| 17 | broken-spandex | 0.5227 | 0.2434 |
| 18 | density-band | 0.0830 | 0.0254 |
| 19 | abrasion-mark | 0.5256 | 0.2604 |
| 20 | misc-weave | 0.3388 | 0.1403 |


## M4 drop_truncated labels (no seam filter)

### M4 drop_truncated labels (no seam filter)

images 1191 · GT boxes 1912 · detections 45533

| metric | value |
|---|---|
| **mAP@0.5** | **0.4775** |
| mAP@0.5:0.95 | 0.2165 |
| mAP@0.75 | 0.1543 |
| AR@100 | 0.4287 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4241 |
| medium | 0.4452 |
| large | 0.4178 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.7953 | 0.3887 |
| 2 | stain | 0.4862 | 0.2198 |
| 3 | three-silk | 0.7911 | 0.3886 |
| 4 | knot | 0.6312 | 0.2543 |
| 5 | flower-board-skip | 0.4823 | 0.1941 |
| 6 | hundred-feet | 0.3723 | 0.1997 |
| 7 | hairball | 0.2835 | 0.1111 |
| 8 | coarse-warp | 0.6573 | 0.3125 |
| 9 | loose-warp | 0.5761 | 0.2311 |
| 10 | broken-warp | 0.2737 | 0.1481 |
| 11 | hanging-warp | 0.4002 | 0.1565 |
| 12 | coarse-weft | 0.5445 | 0.2462 |
| 13 | weft-shrink | 0.1569 | 0.0568 |
| 14 | starch-spot | 0.6737 | 0.3293 |
| 15 | warping-knot | 0.5159 | 0.2192 |
| 16 | star-skip | 0.4281 | 0.1958 |
| 17 | broken-spandex | 0.5334 | 0.2519 |
| 18 | density-band | 0.0829 | 0.0254 |
| 19 | abrasion-mark | 0.5232 | 0.2586 |
| 20 | misc-weave | 0.3414 | 0.1413 |


## M4b drop_truncated + seam filter

### M4b drop_truncated + seam filter

images 1191 · GT boxes 1912 · detections 44011

| metric | value |
|---|---|
| **mAP@0.5** | **0.4776** |
| mAP@0.5:0.95 | 0.2166 |
| mAP@0.75 | 0.1549 |
| AR@100 | 0.4284 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4234 |
| medium | 0.4454 |
| large | 0.4188 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.7960 | 0.3928 |
| 2 | stain | 0.4912 | 0.2218 |
| 3 | three-silk | 0.7915 | 0.3877 |
| 4 | knot | 0.6311 | 0.2549 |
| 5 | flower-board-skip | 0.4830 | 0.1945 |
| 6 | hundred-feet | 0.3711 | 0.1993 |
| 7 | hairball | 0.2839 | 0.1113 |
| 8 | coarse-warp | 0.6558 | 0.3115 |
| 9 | loose-warp | 0.5732 | 0.2310 |
| 10 | broken-warp | 0.2712 | 0.1485 |
| 11 | hanging-warp | 0.4004 | 0.1566 |
| 12 | coarse-weft | 0.5525 | 0.2526 |
| 13 | weft-shrink | 0.1614 | 0.0572 |
| 14 | starch-spot | 0.6730 | 0.3287 |
| 15 | warping-knot | 0.5131 | 0.2167 |
| 16 | star-skip | 0.4328 | 0.1969 |
| 17 | broken-spandex | 0.5227 | 0.2434 |
| 18 | density-band | 0.0830 | 0.0254 |
| 19 | abrasion-mark | 0.5256 | 0.2604 |
| 20 | misc-weave | 0.3388 | 0.1403 |


## M4c drop_truncated + seam filter + TTA

### M4c drop_truncated + seam filter + TTA

images 1191 · GT boxes 1912 · detections 59811

| metric | value |
|---|---|
| **mAP@0.5** | **0.4935** |
| mAP@0.5:0.95 | 0.2268 |
| mAP@0.75 | 0.1631 |
| AR@100 | 0.4465 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4256 |
| medium | 0.4986 |
| large | 0.4318 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.8112 | 0.4068 |
| 2 | stain | 0.4819 | 0.2292 |
| 3 | three-silk | 0.8022 | 0.3909 |
| 4 | knot | 0.6298 | 0.2582 |
| 5 | flower-board-skip | 0.5262 | 0.2223 |
| 6 | hundred-feet | 0.3832 | 0.2105 |
| 7 | hairball | 0.3001 | 0.1188 |
| 8 | coarse-warp | 0.6915 | 0.3614 |
| 9 | loose-warp | 0.6008 | 0.2444 |
| 10 | broken-warp | 0.3024 | 0.1757 |
| 11 | hanging-warp | 0.3761 | 0.1425 |
| 12 | coarse-weft | 0.5700 | 0.2673 |
| 13 | weft-shrink | 0.1661 | 0.0596 |
| 14 | starch-spot | 0.7256 | 0.3345 |
| 15 | warping-knot | 0.5278 | 0.2130 |
| 16 | star-skip | 0.4583 | 0.2108 |
| 17 | broken-spandex | 0.5311 | 0.2482 |
| 18 | density-band | 0.0964 | 0.0283 |
| 19 | abrasion-mark | 0.5337 | 0.2689 |
| 20 | misc-weave | 0.3564 | 0.1443 |


## M4c drop_truncated + seam filter + TTA

### M4c drop_truncated + seam filter + TTA

images 1191 · GT boxes 1912 · detections 59811

| metric | value |
|---|---|
| **mAP@0.5** | **0.4935** |
| mAP@0.5:0.95 | 0.2268 |
| mAP@0.75 | 0.1631 |
| AR@100 | 0.4465 |

| size bucket (AP@0.5) | value |
|---|---|
| small | 0.4256 |
| medium | 0.4986 |
| large | 0.4318 |

| # | class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| 1 | hole | 0.8112 | 0.4068 |
| 2 | stain | 0.4819 | 0.2292 |
| 3 | three-silk | 0.8022 | 0.3909 |
| 4 | knot | 0.6298 | 0.2582 |
| 5 | flower-board-skip | 0.5262 | 0.2223 |
| 6 | hundred-feet | 0.3832 | 0.2105 |
| 7 | hairball | 0.3001 | 0.1188 |
| 8 | coarse-warp | 0.6915 | 0.3614 |
| 9 | loose-warp | 0.6008 | 0.2444 |
| 10 | broken-warp | 0.3024 | 0.1757 |
| 11 | hanging-warp | 0.3761 | 0.1425 |
| 12 | coarse-weft | 0.5700 | 0.2673 |
| 13 | weft-shrink | 0.1661 | 0.0596 |
| 14 | starch-spot | 0.7256 | 0.3345 |
| 15 | warping-knot | 0.5278 | 0.2130 |
| 16 | star-skip | 0.4583 | 0.2108 |
| 17 | broken-spandex | 0.5311 | 0.2482 |
| 18 | density-band | 0.0964 | 0.0283 |
| 19 | abrasion-mark | 0.5337 | 0.2689 |
| 20 | misc-weave | 0.3564 | 0.1443 |
