#!/usr/bin/env python3
"""M5 phase 1 -- squeeze the trained M3 model without retraining.

    python scripts/25_postprocess_sweep.py --n 400

Rationale.  The M3 fusion ablation showed strips+global scoring AP_large
**0.4227**, *worse* than the global branch alone (**0.4403**).  Strips cannot
represent a box wider than 1000 px, so they emit a stump that WBF then averages
into the global branch's correct box.  That is a fusion defect, not a weights
defect -- so it is fixable in minutes rather than in a 12-hour retrain.

Every variant below reuses the same `best.pt`.  Each costs minutes.  The
principled retrain (`strip_policy="drop_truncated"`) is the follow-up, and this
sweep tells us whether it is worth 12 GPU-hours before we spend them.

Operating rule #3 still applies: one change per row, all rows on the same
subsample, so the table is an ablation and not a pile of anecdotes.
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

VAL_FOLD = 0
BASE = dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
            conf=0.001, iou=0.65, max_det=300, device="0", half=True,
            fuse_iou=0.55, conf_type="box_and_model")

# name -> overrides on BASE.  One knob per row.
VARIANTS: dict[str, dict] = {
    "baseline (as evaluated in M3)":  {},
    "edge_policy=drop":               dict(edge_policy="drop"),
    "edge_policy=downweight 0.5":     dict(edge_policy="downweight", edge_weight=0.5),
    "edge_policy=downweight 0.25":    dict(edge_policy="downweight", edge_weight=0.25),
    "global only (reference)":        dict(use_strips=False),
    "strips only (reference)":        dict(use_global=False),
    "conf_type=avg":                  dict(conf_type="avg"),
    "fuse_iou=0.45":                  dict(fuse_iou=0.45),
    "fuse_iou=0.65":                  dict(fuse_iou=0.65),
    "soft-NMS after WBF":             dict(final_soft_nms=True),
    "TTA hflip":                      dict(tta_hflip=True),
    "edge=drop + TTA hflip":          dict(edge_policy="drop", tta_hflip=True),
}

# Round 2. The single-knob sweep showed two independent gains -- edge=drop
# (+0.035, via AP_large) and a HIGHER fuse_iou (0.65 > 0.55 > 0.45, i.e. WBF at
# 0.55 was over-merging genuinely distinct same-class defects). Neither was
# tested with the other, and they act on different failure modes, so the
# combination is the obvious candidate. edge_tol is included because the seam
# test's tolerance was picked, not measured.
COMBOS: dict[str, dict] = {
    "baseline (as evaluated in M3)":  {},
    "edge=drop":                      dict(edge_policy="drop"),
    "edge=drop + iou 0.65":           dict(edge_policy="drop", fuse_iou=0.65),
    "edge=drop + iou 0.75":           dict(edge_policy="drop", fuse_iou=0.75),
    "edge=drop + iou 0.65 + tol 1":   dict(edge_policy="drop", fuse_iou=0.65, edge_tol=1.0),
    "edge=drop + iou 0.65 + tol 8":   dict(edge_policy="drop", fuse_iou=0.65, edge_tol=8.0),
    "edge=drop + iou 0.65 + TTA":     dict(edge_policy="drop", fuse_iou=0.65, tta_hflip=True),
    "edge=drop + iou 0.65 + softnms": dict(edge_policy="drop", fuse_iou=0.65,
                                           final_soft_nms=True),
}

# Round 3. Round 2's winner was edge=drop + iou 0.65 + TTA (0.4917), but it
# bundles two changes at once and round 1's TTA rows are void -- they ran before
# the n_views fix (OBSTACLES.md O8). Without an "edge=drop + TTA" row at the
# corrected n_views there is no way to tell whether iou 0.65 contributes or is
# merely along for the ride. Operating rule #3: one change per row.
ISOLATE: dict[str, dict] = {
    "edge=drop":                    dict(edge_policy="drop"),
    "edge=drop + TTA":              dict(edge_policy="drop", tta_hflip=True),
    "edge=drop + iou 0.65":         dict(edge_policy="drop", fuse_iou=0.65),
    "edge=drop + iou 0.65 + TTA":   dict(edge_policy="drop", fuse_iou=0.65,
                                         tta_hflip=True),
    "edge=drop + iou 0.60 + TTA":   dict(edge_policy="drop", fuse_iou=0.60,
                                         tta_hflip=True),
}

# Round 4. Round 3 found a sharp peak at fuse_iou 0.60 with TTA
# (0.55 -> 0.4879, 0.60 -> 0.5011, 0.65 -> 0.4917). A 0.013 spike between
# neighbouring settings on 400 images is the shape of noise as much as signal,
# and every round so far selected on the SAME images it scored -- which is
# optimistic by construction. Run this with --offset 400 to score a DISJOINT
# subsample: if the peak survives images it was not chosen on, it is real.
FINE: dict[str, dict] = {
    "edge=drop (reference)":        dict(edge_policy="drop"),
    "edge=drop + iou 0.55 + TTA":   dict(edge_policy="drop", fuse_iou=0.55,
                                         tta_hflip=True),
    "edge=drop + iou 0.575 + TTA":  dict(edge_policy="drop", fuse_iou=0.575,
                                         tta_hflip=True),
    "edge=drop + iou 0.60 + TTA":   dict(edge_policy="drop", fuse_iou=0.60,
                                         tta_hflip=True),
    "edge=drop + iou 0.625 + TTA":  dict(edge_policy="drop", fuse_iou=0.625,
                                         tta_hflip=True),
    "edge=drop + iou 0.65 + TTA":   dict(edge_policy="drop", fuse_iou=0.65,
                                         tta_hflip=True),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400,
                    help="val images per variant (all variants share the set)")
    ap.add_argument("--weights", type=Path,
                    default=ROOT / "artifacts/runs/e01_tiled1000/weights/best.pt")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--grid", choices=("single", "combos", "isolate", "fine"),
                    default="single",
                    help="single: one knob per row · combos: round-2 pairings · "
                         "isolate: round-3 attribution · fine: round-4 peak check")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N val images -- use a DISJOINT set from "
                         "the one a config was selected on")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    grid = {"single": VARIANTS, "combos": COMBOS,
            "isolate": ISOLATE, "fine": FINE}[args.grid]
    out_name = args.out or (f"postprocess_{args.grid}"
                            f"{'_off' + str(args.offset) if args.offset else ''}.json")

    if not args.weights.exists():
        print(f"FATAL: no weights at {args.weights}", file=sys.stderr)
        return 2

    from tqdm import tqdm
    from ultralytics import YOLO

    proj = Project(ROOT, ROOT.parent)
    proj.mkdirs()
    state = proj.load()
    files = state.val_files(VAL_FOLD)[args.offset:args.offset + args.n]
    if not files:
        print("FATAL: offset/n select no images", file=sys.stderr)
        return 2
    paths = [state.flat_index[f] for f in files]

    gt = coco_eval.build_gt_subset(state.coco(), files)
    id_of = coco_eval.image_id_map(gt)
    print(f"sweep set: {len(files)} full val images, "
          f"{len(gt['annotations'])} GT boxes")
    print(f"weights  : {args.weights}\n")

    model = YOLO(str(args.weights))          # loaded once, reused by every variant
    rows, results = [], {}

    for name, over in grid.items():
        if args.only and name not in args.only:
            continue
        cfg = PredictorConfig(**{**BASE, **over})
        t0 = time.time()
        preds = TiledPredictor(model, cfg).predict_many(
            paths, progress=lambda x: tqdm(x, desc=name[:28], mininterval=5.0,
                                           leave=False))
        secs = time.time() - t0
        dets = to_coco_detections(preds, id_of)
        r = coco_eval.evaluate(gt, dets, label="sweep", tmp_dir=proj.reports)
        b = coco_eval.size_bucket_ap(gt, dets, label="sweep", tmp_dir=proj.reports)
        rows.append((name, r["mAP_50"], r["mAP_50_95"], b["small"], b["medium"],
                     b["large"], len(dets), secs / len(files)))
        results[name] = {"result": r, "buckets": b}
        print(f"  {name:<30s} mAP50={r['mAP_50']:.4f}  "
              f"S={b['small']:.4f} M={b['medium']:.4f} L={b['large']:.4f}  "
              f"det={len(dets):,}  {secs/len(files):.2f}s/img", flush=True)

    base = next((r for r in rows if r[0].startswith("baseline")), None)
    print("\n" + "=" * 104)
    print(f"{'variant':<30} {'mAP@0.5':>9} {'delta':>8} {'mAP.5:.95':>10} "
          f"{'AP_S':>8} {'AP_M':>8} {'AP_L':>8} {'s/img':>7}")
    print("-" * 104)
    for n, m50, m95, s, m, l, nd, spi in sorted(rows, key=lambda r: -r[1]):
        d = f"{m50 - base[1]:+.4f}" if base else "   --  "
        print(f"{n:<30} {m50:9.4f} {d:>8} {m95:10.4f} "
              f"{s:8.4f} {m:8.4f} {l:8.4f} {spi:7.2f}")
    print("=" * 104)

    out = proj.reports / out_name
    out.write_text(json.dumps({
        "n_images": len(files), "weights": str(args.weights),
        "variants": {k: {"mAP_50": v["result"]["mAP_50"],
                         "mAP_50_95": v["result"]["mAP_50_95"],
                         "buckets": v["buckets"],
                         "per_class_AP50": v["result"]["per_class_AP50"]}
                     for k, v in results.items()},
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    print("\nNOTE: subsample -- use these to CHOOSE a config, then re-run "
          "scripts/20_evaluate.py on the full fold for the headline number.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
