#!/usr/bin/env python3
"""M4 -- predict on a test split and emit `result.json` in the competition schema.

    python scripts/40_make_submission.py --exp m3 --split testB

Schema, exactly:

    [{"name": "1560926838524.jpg", "category": 1,
      "bbox": [339.66, 15.65, 356.00, 61.33], "score": 0.0087397042}]

`bbox` is xyxy at 2 decimals.  Defect-free images must be **absent** from the
list, not present with an empty prediction.  Only test-set file names are
allowed.  All four rules are validated before the file is accepted -- a
malformed submission is rejected silently by the scorer, which is the worst
possible failure mode.

The 0.001 score floor is deliberate: mAP integrates precision over all recall
levels, so dropping low-confidence detections discards area under the curve.
This is a submission artefact, not a production threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdd.data.labels import CATEGORY_NAMES_EN, IMAGE_HEIGHT, IMAGE_WIDTH  # noqa: E402
from fdd.inference.predictor import (  # noqa: E402
    PredictorConfig, TiledPredictor, to_submission_records,
)
from fdd.project import Project  # noqa: E402
from fdd.train.trainer import best_weights  # noqa: E402

PRED = {
    "m2": dict(imgsz=640,  use_whole=True,  use_strips=False, use_global=False),
    "m3": dict(imgsz=1024, use_whole=False, use_strips=True,  use_global=True),
    # m3b reuses m3's weights; only the fusion rule differs. Strip predictions
    # touching an interior seam were truncated by the crop, so they are dropped
    # instead of being averaged into the global branch's correct box.
    # See docs/OBSTACLES.md O7.
    "m3b": dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
                edge_policy="drop"),
    # m3c = m3b + hflip TTA. fuse_iou stays at its 0.55 default: an apparent
    # peak at 0.60 did not survive a disjoint subsample (OBSTACLES.md O9).
    "m3c": dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
                edge_policy="drop", tta_hflip=True),
}
WEIGHTS_OF = {"m2": "m2", "m3": "m3", "m3b": "m3", "m3c": "m3"}


def validate(rows: list[dict], allowed: set[str]) -> list[str]:
    problems: list[str] = []
    if not isinstance(rows, list):
        return ["top level is not a list"]
    for r in rows:
        if set(r) != {"name", "category", "bbox", "score"}:
            problems.append(f"bad keys: {sorted(r)}")
            break
    for r in rows:
        if r["name"] not in allowed:
            problems.append(f"file name not in the test split: {r['name']}")
            break
    for r in rows:
        if not (1 <= int(r["category"]) <= 20):
            problems.append(f"category out of range 1..20: {r['category']}")
            break
    for r in rows:
        x1, y1, x2, y2 = r["bbox"]
        if not (0 <= x1 < x2 <= IMAGE_WIDTH and 0 <= y1 < y2 <= IMAGE_HEIGHT):
            problems.append(f"bbox out of bounds/degenerate: {r['bbox']}")
            break
    for r in rows:
        if not (0.0 <= float(r["score"]) <= 1.0):
            problems.append(f"score out of range: {r['score']}")
            break
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="m3c", choices=("m2", "m3", "m3b", "m3c"))
    ap.add_argument("--split", default="testB", choices=("testA", "testB"))
    ap.add_argument("--min-score", type=float, default=0.001)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "train10", ROOT / "scripts" / "10_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    proj = Project(ROOT, ROOT.parent)
    proj.mkdirs()
    cfg = mod.experiments(proj)[WEIGHTS_OF[args.exp]]["cfg"]
    w = best_weights(cfg)
    if not w.exists():
        print(f"FATAL: no weights at {w}", file=sys.stderr)
        return 2

    state = proj.load()
    test_idx = state.index[args.split]
    if not test_idx:
        print(f"FATAL: {args.split} images not extracted", file=sys.stderr)
        return 2

    print("=" * 72, flush=True)
    print(f"SUBMISSION  {args.exp.upper()} -> {args.split}", flush=True)
    print("=" * 72, flush=True)
    print(f"  weights : {w}", flush=True)
    print(f"  images  : {len(test_idx):,}", flush=True)

    from tqdm import tqdm
    from ultralytics import YOLO

    pred_cfg = PredictorConfig(conf=0.001, iou=0.65, max_det=300, device="0",
                               half=True, fuse_iou=0.55,
                               conf_type="box_and_model", **PRED[args.exp])
    predictor = TiledPredictor(YOLO(str(w)), pred_cfg)

    t0 = time.time()
    preds = predictor.predict_many(
        sorted(test_idx.values()),
        progress=lambda x: tqdm(x, desc=f"predict {args.split}", mininterval=5.0))
    secs = time.time() - t0

    rows = to_submission_records(preds, min_score=args.min_score)
    out = args.out or (proj.predictions / f"result_{args.split}_{args.exp}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows), encoding="utf-8")

    named = len({r["name"] for r in rows})
    print(f"\n  {out}", flush=True)
    print(f"    detections   : {len(rows):,}", flush=True)
    print(f"    images w/ det: {named:,} / {len(test_idx):,} "
          f"({len(test_idx) - named:,} predicted defect-free)", flush=True)
    print(f"    size         : {out.stat().st_size / 1024**2:.1f} MB", flush=True)
    print(f"    inference    : {secs / 60:.1f} min "
          f"({secs / len(test_idx):.2f} s/image)", flush=True)

    problems = validate(rows, set(test_idx))
    print(f"\n  SCHEMA: {'VALID' if not problems else 'INVALID'}", flush=True)
    for p in problems:
        print(f"    - {p}", flush=True)

    per_cat = Counter(r["category"] for r in rows)
    print("\n  detections per category:", flush=True)
    for c in range(1, 21):
        print(f"    {c:2d} {CATEGORY_NAMES_EN[c-1]:<20s} {per_cat.get(c, 0):7,}",
              flush=True)
    missing = [c for c in range(1, 21) if not per_cat.get(c)]
    if missing:
        print(f"\n  NOTE: no detections at all for classes {missing} "
              f"-- check their per-class AP before assuming the model is broken; "
              f"the tail classes have 122-160 training images each.", flush=True)

    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
