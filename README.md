# Fabric Defect Detection — Tianchi Guangdong Round 1

Detection of 20 fabric defect classes on 2446×1000 industrial loom images.

**Graduation project** · supervised by **Dr. Tarek Ghonim**
Khaled Awad · Hazem Shokr · Hazem Mohamed · Bassem Salah · Hossam Elnagar

| | |
|---|---|
| 📄 Academic report | [`deliverables/REPORT.pdf`](deliverables/REPORT.pdf) |
| 🎤 Presentation | [`deliverables/PRESENTATION.pptx`](deliverables/PRESENTATION.pptx) |
| 🗣️ Defence doc (Arabic, 50 Q&A) | [`deliverables/DEFENSE_AR.pdf`](deliverables/DEFENSE_AR.pdf) |
| 🤗 Model & demo | https://huggingface.co/hazemaaa/fabric-defect-detection |
| 🌐 Project page | https://huggingface.co/spaces/hazemaaa/fabric-defect-detection-info |
| 📓 Full pipeline | [`notebooks/01_master_pipeline.ipynb`](notebooks/01_master_pipeline.ipynb) |

Everything in [`deliverables/`](deliverables/) is submission-ready.

**Status: M1–M4 complete. Trained, evaluated, submission shipped.**
37 tests pass. The end-to-end pipeline — reasoning, gates, training, evaluation,
submission — is [`notebooks/01_master_pipeline.ipynb`](notebooks/01_master_pipeline.ipynb).

## Headline result

Full-image COCO evaluation on held-out fold 0 (1,191 images, 1,912 boxes):

| | M2 control (640²) | M3 tiled | M3b (+fusion fix) | **M3c** (+TTA) | M3c − M2 |
|---|---|---|---|---|---|
| **mAP@0.5** | 0.3905 | 0.4464 | 0.4821 | **0.4992** | **+0.1087** |
| mAP@0.5:0.95 | 0.1770 | 0.2050 | 0.2239 | **0.2345** | +0.0575 |
| **AP small** | 0.2129 | 0.4374 | 0.4393 | **0.4620** | **+0.2491 (+117%)** |
| AP medium | 0.3369 | 0.4409 | 0.4455 | **0.4750** | +0.1381 |
| AP large | 0.3483 | 0.3774 | **0.4273** | 0.4092 | +0.0609 |
| inference | 0.02 s/img | 0.13 | 0.11 | 0.22 | |
| training cost | 2.5 h (60 ep) | 12.2 h (30 ep) | **+0 h** | **+0 h** | |

**M3b and M3c reuse M3's weights completely unchanged** — only inference differs.
The final **+0.053 cost zero additional training**.

> **Which to use:** M3c maximises mAP; **M3b is the better operational model** —
> TTA trades large-object accuracy (AP_L 0.4273 → 0.4092) for small, and doubles
> inference time.

Two findings, in the order they were established:

**1. The resolution thesis is confirmed.** Small-object AP more than doubled, and
the gains land exactly on the physically small defects: broken-spandex +0.361,
three-silk +0.200, knot +0.200, hairball +0.182 (0.047 → 0.229, from "never finds
it" to functional). 16 of 20 classes beat the control.

**2. A strip cannot represent a box wider than itself.** M3 missed its +0.08 gate
(+0.0560) because strips emit ~1000 px *stumps* for full-width defects, and WBF
averaged three stumps against the global branch's one correct box. Suppressing
strip predictions that touch an interior seam — 40 lines, no retraining — clears
the gate at **+0.0916**; hflip TTA adds a further +0.017.

> ⚠️ Post-processing was tuned on val fold 0 and is reported on val fold 0 —
> mildly optimistic even after the disjoint-subsample check in
> [`docs/OBSTACLES.md`](docs/OBSTACLES.md) O9. The **weights** carry no such
> caveat (training never saw fold 0), so the AP_small result and the M2 → M3
> comparison are unaffected; only the last ~0.05 is soft.

The fix recovers precisely what the defect damaged:

| class | M2 | M3 (damaged) | M3b (fixed) | recovery |
|---|---|---|---|---|
| hundred-feet | 0.4665 | 0.3026 | **0.4960** | +0.1934 |
| starch-spot | 0.7135 | 0.3865 | 0.5748 | +0.1882 |
| flower-board-skip | 0.7173 | 0.4029 | 0.5872 | +0.1843 |

…while leaving small-object classes untouched (hairball +0.0007). See
[`docs/OBSTACLES.md`](docs/OBSTACLES.md) O7 and [`docs/DECISIONS.md`](docs/DECISIONS.md) D13.

**Submission:** [`deliverables/result_testB_m3c.json`](deliverables/result_testB_m3c.json) — 54,015 detections
over 1,823 images, schema validated, 0 degenerate boxes.

> Versus Jin et al. 2025's best published **0.442** on the same 20-class
> benchmark, our **0.4992** sits above the published band — from a stock YOLO11m
> with no architectural modifications, at 30 epochs. Not a controlled comparison:
> different split, different evaluation protocol, so the defensible claim is
> "above the published band on our split", not "state of the art".

### Running it

Use the interpreter that has torch + CUDA — registered as the Jupyter kernel
**"Python 3.10 (fdd)"**:

```
C:\Users\student\AppData\Local\Programs\Python\Python310\python.exe
```

Every expensive step is behind a `RUN` flag and off by default, so *Run All*
executes the analysis and all gates in ~2 minutes without touching the GPU.

---

## Verified dataset facts

| | |
|---|---|
| Defect images | **5,913** (train1 4,774 + train2 1,139) |
| Normal images | **3,663** (train1 2,538 + train2 1,125) |
| Bounding boxes | **9,523** |
| Classes | **20** (34 Chinese defect names collapsed) |
| Image size | **2446 × 1000**, every image |
| Test sets | testA 1,000 · testB 1,842 (unlabeled) |
| Class imbalance | 15:1 (knot 1,996 boxes vs flower-board-skip 134) |
| Small objects (<32²) | **25.0%** — median small box is 20×27 px |
| Aspect ratio range | 0.03 → 10.8 (p5 → p95) |

### Data integrity — measured on this copy of the release

Extraction verified on 2026-07-27:

| split | extracted | expected | note |
|---|---|---|---|
| defect | **5,913** | 5,913 | ✅ complete |
| normal | **3,663** | 3,663 | ✅ complete |
| testA | **1,000** | 1,000 | ✅ complete |
| testB | **1,830** | 1,842 | ⚠️ **12 members corrupt** |

`smartdiagnosisofclothflaw_round1testB_datasets.zip` contains **12 unreadable
JPEGs** — a mix of bad CRC-32 and broken deflate streams (`zlib.error: invalid
code lengths set`). They are not recoverable from this archive. `extract()`
records and skips them rather than aborting; aborting on the first one loses the
other 1,841.

**Impact:** none on training or on any reported metric — every number comes from
held-out folds of the fully intact training set. A testB submission covers
1,830/1,842 images (99.35%). testA is intact if full test coverage matters.

Names are listed in `artifacts/reports/extraction.json`. `extract.scan_integrity()`
will enumerate them for any archive.

### The two traps this pipeline defuses

1. **`双纬` vs `双维`.** The README prints `双维`; the data contains `双纬`. Different
   characters. A dict transcribed from the README raises `KeyError` or drops 19 boxes.
   Both spellings are in `labels.DEFECT_NAME_TO_LABEL`, and
   `test_the_shuangwei_trap` guards it.
2. **partA/partB double-load.** Their `anno_train.json` files are byte-identical
   (`8ca9efa4…`) and each covers *all* of train1, but their image sets are disjoint.
   Load the JSON once. `test_partA_partB_double_load_is_detected` guards it.

### Why 640×640 fails on this dataset

The median small box is 20×27 px. At a 640×640 letterbox (scale 0.262) it becomes
**5.3 × 7.2 px** — below one stride-8 P3 grid cell, i.e. mathematically undetectable.
This is why every published model collapses here (best reported mAP@0.5 on the full
20-class set is **0.442**, Jin et al. 2025 Table 4) while the same models score
0.71–0.82 on TILDA's 416×416 images.

**Resolution strategy is the dominant variable — not backbone, attention, or loss.**

---

## Tiling scheme (empirically validated)

Three **full-height** strips of 1000×1000 at x = 0, 723, 1446 (277 px overlap), plus
one global view at 1632×667.

Measured on all 9,523 real boxes:

```
boxes kept per strip     : [3927, 4720, 4325]
orphan boxes (no strip)  : 0     (0.00%)   ← gate: < 3%
intact in ≥1 strip       : 8530  (89.57%)
truncated in EVERY strip : 993   (10.43%)  ← only the global view has their true extent
boxes in >1 strip        : 2999  (31.49%)  ← resolved by WBF at inference
```

Full height is required because 11.8% of boxes are taller than 900 px.

### Correction: 0% orphaned ≠ tiling is free

An earlier version of this README reported only the 0.00% orphan rate. That is
accurate but incomplete, and reading it as "the strips lose nothing" is wrong.

`clip_box` keeps a box when **≥40% of its area** survives the crop. A 2446 px-wide
box clipped to a 1000 px strip retains 1000/2446 = **40.9%** — just over the
threshold — so it is kept *as a fragment*, and that strip's label claims a 1000 px
defect where the truth is 2446 px. Nothing is discarded; **993 boxes (10.4%) are
mislabelled instead**, and they are almost exactly the ultra-wide group (median
width of a truncated box: 2307 px; of an intact box: 29 px).

This is what makes the global branch load-bearing rather than a nice-to-have, and
`dataset_builder.build_tiled(strip_policy="drop_truncated")` exists to test the
alternative. Guarded by
`tests/test_pipeline.py::test_strips_alone_lose_nothing_but_truncate_the_ultra_wide_boxes`.

---

## Quickstart

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[dev]"

# 1. extract the archives (filters __MACOSX automatically)
python -m fdd.data.extract --zips "D:\data-19-7\F" --dest data/raw

# 2. run the M1 gate -> COCO + folds + YOLO labels
python scripts/00_setup_data.py --write-yolo

# 3. tests
python tests/test_data.py        # 14 — taxonomy, gate, traps, tiling, split
python tests/test_pipeline.py    # 23 — geometry, coord round-trips, WBF, degenerate boxes
# or: pytest -q
```

### Full pipeline, unattended

```bash
python scripts/01_extract.py                    # ~4 min/archive, tolerates corrupt members
python scripts/02_verify_images.py              # M1 gate + visual checks
python scripts/10_train.py    --exp m2          # build + train the 640 control   (2.5 h)
python scripts/20_evaluate.py --exp m2          # full-image COCO
python scripts/10_train.py    --exp m3 --epochs 30   # tiled            (12.2 h)
python scripts/20_evaluate.py --exp m3 --ablation
python scripts/40_make_submission.py --exp m3 --split testB

# or chain everything, with the M2 leak gate enforced between stages:
python scripts/run_pipeline.py --m3-epochs 30
```

---

## Serving

```bash
pip install -e ".[serve]"

# 1. export the graph (verified: mAP parity with PyTorch to within 0.0008)
python -m fdd.serve.onnx_export

# 2. REST API
uvicorn fdd.serve.api:app --host 0.0.0.0 --port 8000
#    GET  /health   GET /classes
#    POST /predict?conf=0.25&tta=false   (multipart file upload)

# 3. interactive demo
streamlit run src/fdd/serve/app_streamlit.py

# 4. containers
docker build -t fdd-api .                    # FastAPI, port 8000
docker build --target demo -t fdd-demo .     # Streamlit, port 8501
```

### Serving decisions worth knowing

| decision | why |
|---|---|
| **ONNX, not `.pt`** | The training stack is ~2.5 GB and pins a CUDA build. Measured parity on 150 val images: PyTorch **0.5313** vs ONNX **0.5305** — delta 0.0008, i.e. FP16 noise. ONNX is *not* faster here (0.141 vs 0.114 s/img); the win is image size and dependency isolation. |
| **Default is m3b, not m3c** | m3c scores higher on aggregate mAP, but TTA doubles latency **and lowers** large-object AP (0.4273 → 0.4092). A production line cares about throughput and about the large defects that ruin a whole bolt. Opt in per request with `?tta=true`. |
| **Model conf floor 0.05, caller threshold applied after fusion** | WBF needs weak candidates to form clusters, and `conf_type="box_and_model"` scales the result by how many views agreed. Thresholding at the model would delete the evidence that sets the final score — and `?conf=0.25` would return detections scoring 0.076. |
| **Wrong-size uploads rejected (422)** | The strip offsets are calibrated for 2446×1000. Any other size would place them on meaningless coordinates and return confident nonsense. |
| **One uvicorn worker** | The model is loaded per process and holds GPU memory. Scale with replicas, not workers. |

`scripts/00_setup_data.py` **refuses to emit anything** unless every count matches
the expected values in `convert.EXPECTED_*`. If it fails, the pipeline is wrong —
not the expected values.

## Current M1 output

```
GATE: PASSED
  defect_images 5913 · boxes 9523 · distinct_defect_names 34
  max_boxes_per_image 37 · multi_class_images 898 (15.2%)

5-fold iterative-stratified split (numpy-only, no sklearn dependency):
  fold sizes 1191 / 1171 / 1178 / 1195 / 1178
  every class present in every fold: True (rarest class-fold cell = 24 images)

14/14 tests passed
```

## Layout

```
notebooks/01_master_pipeline.ipynb   reasoning → gates → M2 → M3 → submission
src/fdd/
  project.py            path resolution + one-call reload of the whole M1 state
  data/
    labels.py           34→20 taxonomy, the 双纬 fix, image constants
    extract.py          zip extraction with __MACOSX filtering
    convert.py          flat JSON → COCO/YOLO/submission + the assertion gate
    split.py            iterative multi-label stratification (Sechidis et al. 2011)
    tiling.py           strip layout, box clipping, inverse coordinate mapping
    stats.py            regenerates every §1.5/§1.6 number and asserts agreement
    images.py           on-disk image index + 2446×1000 verification
    dataset_builder.py  Ultralytics dataset trees (hard-linked baseline / written tiles)
  train/trainer.py      TrainConfig + hardware-aware defaults for the RTX 2000 Ada
  inference/
    fusion.py           Weighted Box Fusion + soft-NMS (numpy, no ensemble-boxes)
    predictor.py        strips + global → full-image coords → fuse
  eval/coco_eval.py     full-image COCO mAP, per-class AP, S/M/L buckets
  utils/viz.py          overlay grid, tiling diagram, 640-vs-native comparison
configs/                base.yaml, experiment/*.yaml, model/yolo11-p2.yaml
docs/                   DECISIONS.md (every choice + its source), RESULTS.md
scripts/00_setup_data.py
tests/                  test_data.py (14) + test_pipeline.py (23)
```

Real logic lives in `src/` and is unit-tested; the notebook orchestrates and
visualises. That split is deliberate — notebook-only logic is the documented
failure mode of both reference repos surveyed for this project.

## Scoreboard

Target to beat, from Jin et al. 2025 Table 4 (same 20 classes, same 5,913 images):

| Model | P | R | mAP@0.5 | FPS |
|---|---|---|---|---|
| Faster R-CNN | 0.485 | 0.350 | 0.355 | 25.0 |
| Cascade R-CNN | 0.520 | 0.433 | 0.421 | 35.1 |
| YOLOv5 | 0.490 | 0.380 | 0.325 | 118.0 |
| YOLOv8 | 0.516 | 0.416 | 0.427 | 103.5 |
| **Improved YOLOv8 (theirs)** | **0.534** | **0.459** | **0.442** | 110.2 |

> ⚠️ Do **not** compare against FD-YOLO's 72.3% (Kang & Yang 2025). That number is on
> a curated **8-class / 3,534-image** subset with rare classes deleted — a different
> benchmark. Its *architectural* ideas (P2 head, GroupNorm head) are still worth adopting.

Always report **per-class AP and S/M/L bucket AP**, never a bare mAP: with 15:1
imbalance across 20 classes, a single number hides everything.
