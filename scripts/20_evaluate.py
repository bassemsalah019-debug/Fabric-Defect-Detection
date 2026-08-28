#!/usr/bin/env python3
"""Full-image COCO evaluation of a trained run, and the milestone gates.

    python scripts/20_evaluate.py --exp m2
    python scripts/20_evaluate.py --exp m3 --ablation

Risk R4: **never evaluate on tiles.**  A tiled val set turns one 2446x1000
haystack into four smaller ones and inflates mAP with no real gain.  The
predictor fuses every view back to full-image coordinates first, and
``build_gt_subset`` accepts only full-image ground truth.

Operating rule #4: never a bare mAP.  Per-class AP and S/M/L bucket AP are
written to ``docs/RESULTS.md`` with every run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdd.eval import coco_eval  # noqa: E402
from fdd.inference.predictor import (  # noqa: E402
    PredictorConfig, TiledPredictor, to_coco_detections,
)
from fdd.project import Project  # noqa: E402
from fdd.train.trainer import best_weights  # noqa: E402

VAL_FOLD = 0

# M2 and M3 differ ONLY in the view decomposition -- same weights format, same
# fusion, same scoring.  That is what makes the +0.08 gate a real comparison.
PRED = {
    "m2": dict(imgsz=640,  use_whole=True,  use_strips=False, use_global=False),
    "m3": dict(imgsz=1024, use_whole=False, use_strips=True,  use_global=True),
    # m3b reuses m3's weights and changes only the fusion rule: strip
    # predictions touching an interior seam were truncated by the crop, so they
    # are suppressed rather than averaged into the global branch's correct box.
    # See docs/OBSTACLES.md O7.
    "m3b": dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
                edge_policy="drop"),
    # m3c adds hflip TTA on top of m3b. fuse_iou deliberately stays at the 0.55
    # default: a sweep found an apparent peak at 0.60 (+0.021) that vanished on
    # a disjoint subsample -- it was selection bias, not signal. TTA itself
    # reproduced on both samples (+0.0074 / +0.0058), so only TTA is kept.
    # See docs/OBSTACLES.md O9.
    "m3c": dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
                edge_policy="drop", tta_hflip=True),
    # --- m4 family: trained with strip_policy="drop_truncated" --------------
    # Three configs on the SAME new weights, to answer a specific question:
    # does fixing the LABELS make the inference-time seam filter redundant, or
    # are the two complementary?
    #   m4  = no seam filter   -> the pure label-policy effect
    #   m4b = + seam filter    -> directly comparable to m3b
    #   m4c = + seam filter + TTA -> directly comparable to m3c (the incumbent)
    "m4": dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
               edge_policy="keep"),
    "m4b": dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
                edge_policy="drop"),
    "m4c": dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
                edge_policy="drop", tta_hflip=True),
}
# Which trained run each evaluation config draws its weights from.
WEIGHTS_OF = {"m2": "m2", "m3": "m3", "m3b": "m3", "m3c": "m3",
              "m4": "m4", "m4b": "m4", "m4c": "m4"}


def load_cfg(exp: str):
    """Reuse 10_train's experiment table so the two scripts cannot drift apart.

    Loaded by path because ``10_train`` is not a legal module name.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "train10", ROOT / "scripts" / "10_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    proj = Project(ROOT, ROOT.parent)
    return proj, mod.experiments(proj)[exp]["cfg"]


def run_eval(proj, state, weights, pred_kwargs, label, files=None, subsample=None):
    from tqdm import tqdm
    from ultralytics import YOLO

    files = files or state.val_files(VAL_FOLD)
    if subsample:
        files = files[:subsample]

    gt = coco_eval.build_gt_subset(state.coco(), files)
    id_of = coco_eval.image_id_map(gt)

    cfg = PredictorConfig(conf=0.001, iou=0.65, max_det=300, device="0",
                          half=True, fuse_iou=0.55, conf_type="box_and_model",
                          **pred_kwargs)
    predictor = TiledPredictor(YOLO(str(weights)), cfg)

    t0 = time.time()
    preds = predictor.predict_many(
        [state.flat_index[f] for f in files],
        progress=lambda x: tqdm(x, desc=label, mininterval=5.0))
    secs = time.time() - t0

    dets = to_coco_detections(preds, id_of)
    res = coco_eval.evaluate(gt, dets, label=label, tmp_dir=proj.reports)
    buckets = coco_eval.size_bucket_ap(gt, dets, label=label, tmp_dir=proj.reports)
    res["seconds_per_image"] = secs / max(len(files), 1)
    return res, buckets, preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=("m2", "m3", "m3b", "m3c", "m4", "m4b", "m4c"))
    ap.add_argument("--subsample", type=int, default=None,
                    help="evaluate on the first N val images (quick check only)")
    ap.add_argument("--ablation", action="store_true",
                    help="also compare strips-only / global-only / both")
    args = ap.parse_args()

    proj, cfg = load_cfg(WEIGHTS_OF[args.exp])
    proj.mkdirs()
    state = proj.load()

    w = best_weights(cfg)
    if not w.exists():
        print(f"FATAL: no weights at {w} -- run scripts/10_train.py --exp {args.exp}",
              file=sys.stderr)
        return 2

    label = {"m2": "M2 baseline 640",
             "m3": "M3 tiled 1000 + global",
             "m3b": "M3b tiled + global, seam-truncated strips dropped",
             "m3c": "M3c = M3b + hflip TTA",
             "m4": "M4 drop_truncated labels (no seam filter)",
             "m4b": "M4b drop_truncated + seam filter",
             "m4c": "M4c drop_truncated + seam filter + TTA"}[args.exp]
    print("=" * 72, flush=True)
    print(f"EVALUATE {label}", flush=True)
    print("=" * 72, flush=True)
    print(f"  weights  : {w}", flush=True)
    print(f"  val fold : {VAL_FOLD} ({len(state.val_files(VAL_FOLD)):,} full images)",
          flush=True)

    res, buckets, preds = run_eval(proj, state, w, PRED[args.exp], label,
                                   subsample=args.subsample)

    print(f"\n  mAP@0.5      {res['mAP_50']:.4f}", flush=True)
    print(f"  mAP@.5:.95   {res['mAP_50_95']:.4f}", flush=True)
    print(f"  AP_S/M/L     {buckets['small']:.4f} / {buckets['medium']:.4f} / "
          f"{buckets['large']:.4f}", flush=True)
    print(f"  {res['seconds_per_image']:.2f} s/image", flush=True)

    out = {"experiment": args.exp, "result": res, "buckets": buckets,
           "subsample": args.subsample}
    (proj.reports / f"eval_{args.exp}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    if not args.subsample:
        coco_eval.append_to_results_md(
            proj.results_md,
            f"\n## {label}\n\n" + coco_eval.format_report(res, buckets))
        print(f"\n  appended to {proj.results_md}", flush=True)

    # ---- gates -------------------------------------------------------------
    if args.exp == "m2":
        ok = 0.35 <= res["mAP_50"] <= 0.50
        print(f"\n  GATE M2 (0.35 <= mAP@0.5 <= 0.50, Jin et al. YOLOv8 = 0.427): "
              f"{'PASSED' if ok else 'CHECK'}", flush=True)
        if res["mAP_50"] > 0.50:
            print("    ABOVE 0.50 -- suspect a split leak. Re-check the fold "
                  "assignment before trusting M3.", flush=True)
    else:
        m2_path = proj.reports / "eval_m2.json"
        if m2_path.exists():  # noqa: SIM102 - kept flat for the gate message below
            m2 = json.loads(m2_path.read_text(encoding="utf-8"))["result"]["mAP_50"]
            d = res["mAP_50"] - m2
            print(f"\n  GATE M3 (>= +0.08 over M2 {m2:.4f}): delta {d:+.4f} "
                  f"{'PASSED' if d >= 0.08 else 'FAILED'}", flush=True)
            if d < 0.08:
                print("    Debug order: (1) is eval on FULL images? (2) is the "
                      "tile->full inverse map right (tests/test_pipeline.py)? "
                      "(3) is WBF merging duplicates (--ablation)?", flush=True)
        else:
            print("\n  GATE M3: no M2 result to compare against yet.", flush=True)

    # ---- fusion ablation ---------------------------------------------------
    if args.ablation and args.exp == "m3":
        print("\n--- fusion ablation (subsample) ---", flush=True)
        files = state.val_files(VAL_FOLD)[:250]
        for name, kw in (("strips only", dict(imgsz=1024, use_strips=True, use_global=False)),
                         ("global only", dict(imgsz=1024, use_strips=False, use_global=True)),
                         ("strips + global", dict(imgsz=1024, use_strips=True, use_global=True))):
            r, b, _ = run_eval(proj, state, w, kw, f"abl: {name}", files=files)
            print(f"  {name:16s} mAP@0.5 {r['mAP_50']:.4f}  "
                  f"S {b['small']:.4f}  M {b['medium']:.4f}  L {b['large']:.4f}  "
                  f"{r['seconds_per_image']:.2f}s/img", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
