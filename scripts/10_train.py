#!/usr/bin/env python3
"""Build a dataset and train one experiment, unattended.

    python scripts/10_train.py --exp m2        # 640 control
    python scripts/10_train.py --exp m3        # tiled 1000 + global

Runs are long (M2 ~3 h, M3 ~6-9 h on the RTX 2000 Ada), so this is a script
rather than a notebook cell: a dropped kernel should not cost a night of GPU
time.  The notebook reads the results back afterwards.

Operating rule #3 -- one change per experiment.  Add a new EXPERIMENTS entry
rather than editing an existing one, so ``docs/RESULTS.md`` stays a real
ablation table instead of a moving target.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdd.data import dataset_builder as db  # noqa: E402
from fdd.project import Project  # noqa: E402
from fdd.train.trainer import TrainConfig, best_weights, describe, train  # noqa: E402

VAL_FOLD = 0
SEED = 42


def experiments(proj: Project) -> dict[str, dict]:
    ds_baseline = proj.processed / "baseline640"
    ds_tiled = proj.processed / "tiled1000"
    ds_trunc = proj.processed / "tiled1000_droptrunc"
    return {
        # M5 -- the label-side counterpart of the m3b inference fix.
        #
        # m3b suppresses truncated strip predictions at INFERENCE. It cannot undo
        # the fact that the model was TRAINED on 993 truncated labels (10.4% of
        # boxes), which is why four classes remain below the M2 control:
        #   starch-spot -0.139 · flower-board-skip -0.130
        #   misc-weave  -0.099 · density-band      -0.052
        # Those four are this run's quantified target.
        #
        # strip_policy="drop_truncated" omits a box from a strip unless it is
        # WHOLE there; the global branch still carries every ultra-wide box at
        # full extent, so nothing is orphaned. Identical in every other respect
        # to m3, so the comparison isolates the label policy.
        "m4": {
            "kind": "tiled",
            "out": ds_trunc,
            "build": dict(negative_ratio=0.0, with_global=True,
                          strip_policy="drop_truncated", jpeg_quality=92,
                          workers=8),
            "cfg": TrainConfig(
                data=str(ds_trunc / "data.yaml"), model="yolo11m.pt",
                name="e02_tiled_droptrunc", project=str(proj.runs),
                imgsz=1024, epochs=30, batch=8, seed=SEED,
            ),
        },
        # M2 -- the control. Expected mAP@0.5 ~ 0.40-0.45 (Jin et al. Table 4).
        # Above 0.50 means the split leaks; stop and investigate.
        "m2": {
            "kind": "baseline",
            "out": ds_baseline,
            "build": dict(negative_ratio=0.0),
            "cfg": TrainConfig(
                data=str(ds_baseline / "data.yaml"), model="yolo11m.pt",
                name="e00_baseline640", project=str(proj.runs),
                imgsz=640, epochs=60, batch=16, seed=SEED,
            ),
        },
        # M3 -- the main event. Gate: >= +0.08 mAP@0.5 over M2, on FULL images.
        "m3": {
            "kind": "tiled",
            "out": ds_tiled,
            "build": dict(negative_ratio=0.0, with_global=True,
                          strip_policy="clip", jpeg_quality=92, workers=8),
            "cfg": TrainConfig(
                data=str(ds_tiled / "data.yaml"), model="yolo11m.pt",
                name="e01_tiled1000", project=str(proj.runs),
                # 30, not 60: the tiled set has 4x the samples, so 30 epochs is
                # already 4x M2's gradient budget, and 60 measured at 24.6 h.
                # This is what was actually run -- see artifacts/runs/
                # e01_tiled1000/args.yaml.
                imgsz=1024, epochs=30, batch=8, seed=SEED,
            ),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=("m2", "m3", "m4"))
    ap.add_argument("--skip-build", action="store_true",
                    help="reuse an existing dataset tree")
    ap.add_argument("--skip-train", action="store_true",
                    help="build the dataset only")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    proj = Project(ROOT, ROOT.parent)
    proj.mkdirs()
    state = proj.load()
    spec = experiments(proj)[args.exp]
    cfg: TrainConfig = spec["cfg"]
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch:
        cfg.batch = args.batch

    print("=" * 72, flush=True)
    print(f"EXPERIMENT {args.exp.upper()}  --  {cfg.name}", flush=True)
    print("=" * 72, flush=True)
    print(f"  defect images {len(state.defect):,} · normal {len(state.normal):,} "
          f"· boxes {len(state.boxes):,}", flush=True)
    print(f"  val fold {VAL_FOLD}: {len(state.val_files(VAL_FOLD)):,} images", flush=True)

    # ---- build -------------------------------------------------------------
    if not args.skip_build:
        print(f"\n-> building {spec['kind']} dataset at {spec['out']}", flush=True)
        t0 = time.time()
        if spec["kind"] == "baseline":
            rep = db.build_baseline(state.records, state.flat_index, state.fold_of,
                                    out_dir=spec["out"], val_fold=VAL_FOLD,
                                    **spec["build"])
        else:
            from tqdm import tqdm
            rep = db.build_tiled(state.records, state.flat_index, state.fold_of,
                                 out_dir=spec["out"], val_fold=VAL_FOLD,
                                 progress=lambda x: tqdm(x, desc="tiling",
                                                         mininterval=5.0),
                                 **spec["build"])
        print(f"\n   built in {(time.time() - t0) / 60:.1f} min", flush=True)
        for k, v in rep.as_dict().items():
            print(f"     {k:20s} {v}", flush=True)
        if rep.n_boxes_dropped:
            print(f"   WARNING: {rep.n_boxes_dropped} boxes orphaned "
                  f"({rep.drop_rate:.2%}) -- M3 gate is < 3%", flush=True)
        (proj.reports / f"build_{args.exp}.json").write_text(
            json.dumps(rep.as_dict(), indent=2), encoding="utf-8")
    else:
        print("\n-> skipping build (--skip-build)", flush=True)

    if args.skip_train:
        print("\n-> skipping train (--skip-train)", flush=True)
        return 0

    # ---- train -------------------------------------------------------------
    print(f"\n-> training\n{describe(cfg)}", flush=True)
    results, secs = train(cfg, resume=args.resume)
    print(f"\n   trained in {secs / 3600:.2f} h "
          f"({secs / cfg.epochs:.0f} s/epoch)", flush=True)

    w = best_weights(cfg)
    print(f"   weights: {w}  ({'present' if w.exists() else 'MISSING'})", flush=True)
    (proj.reports / f"train_{args.exp}.json").write_text(json.dumps({
        "experiment": args.exp, "name": cfg.name,
        "seconds": secs, "seconds_per_epoch": secs / cfg.epochs,
        "weights": str(w),
    }, indent=2), encoding="utf-8")

    print(f"\nNEXT: python scripts/20_evaluate.py --exp {args.exp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
