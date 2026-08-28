#!/usr/bin/env python3
"""M1 -- data pipeline + verification gate.

Runs the full conversion and refuses to continue unless every assertion in
``convert.EXPECTED_*`` passes.  Emits:

    artifacts/reports/m1_verification.json   the gate result
    data/interim/annotations_coco.json       COCO detection format
    data/interim/folds.json                  5-fold iterative-stratified split
    data/interim/labels/<img>.txt            YOLO labels (one per image)

Usage
-----
    python scripts/00_setup_data.py --data-root data/raw --out data/interim
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fdd.data import convert, split, tiling  # noqa: E402
from fdd.data.labels import CATEGORY_NAMES_EN  # noqa: E402


def discover_normal(data_root: Path, source: str) -> list[str]:
    """List defect-free image filenames if the folders have been extracted."""
    hits: list[str] = []
    for pattern in (f"{source}/normal_Images", f"{source}/*/normal_Images"):
        for d in data_root.glob(pattern):
            hits += [p.name for p in d.glob("*.jpg")]
    return sorted(set(hits))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/interim"))
    ap.add_argument("--reports", type=Path, default=Path("artifacts/reports"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write-yolo", action="store_true",
                    help="emit per-image YOLO .txt label files")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)

    t1 = args.data_root / "train1" / "Annotations" / "anno_train.json"
    t2 = args.data_root / "train2" / "Annotations" / "anno_train.json"
    for p in (t1, t2):
        if not p.exists():
            print(f"FATAL: missing {p}", file=sys.stderr)
            return 2

    normal1 = discover_normal(args.data_root, "train1")
    normal2 = discover_normal(args.data_root, "train2")
    strict_normal = bool(normal1 or normal2)

    print("=" * 72)
    print("M1 DATA PIPELINE")
    print("=" * 72)
    print(f"train1 annotations : {t1}")
    print(f"train2 annotations : {t2}")
    print(f"normal images found: train1={len(normal1)}  train2={len(normal2)}"
          f"{'' if strict_normal else '  (images not extracted -- gate relaxed)'}")

    records = convert.build_dataset(t1, t2, normal1, normal2)

    try:
        stats = convert.verify(records, strict_normal=strict_normal)
    except convert.ConversionError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1

    print("\n--- GATE: PASSED ---")
    for k in ("defect_images", "normal_images", "boxes",
              "distinct_defect_names", "max_boxes_per_image",
              "multi_class_images"):
        print(f"  {k:24s} {stats[k]}")

    print("\n  per-category box counts:")
    for cid, n in stats["per_category"].items():
        print(f"    {cid:2d} {CATEGORY_NAMES_EN[cid-1]:<20s} {n:5d}")

    # ---- COCO -------------------------------------------------------------
    coco = convert.to_coco(records, include_normal=True)
    (args.out / "annotations_coco.json").write_text(
        json.dumps(coco), encoding="utf-8")
    print(f"\n  wrote {args.out/'annotations_coco.json'} "
          f"({len(coco['images'])} images, {len(coco['annotations'])} anns)")

    # ---- folds ------------------------------------------------------------
    labels = [r.labels for r in records]
    folds = split.iterative_stratification(labels, args.folds, args.seed)
    rep = split.fold_report(labels, folds, args.folds)
    (args.out / "folds.json").write_text(json.dumps({
        "seed": args.seed,
        "n_splits": args.folds,
        "assignment": {r.file_name: int(f) for r, f in zip(records, folds)},
        "report": rep,
    }), encoding="utf-8")

    print(f"\n  {args.folds}-fold iterative-stratified split:")
    for k, f in rep["folds"].items():
        print(f"    fold {k}: {f['n_samples']:5d} images "
              f"({f['n_positive']} defect / {f['n_background']} normal)")
    print(f"    every class present in every fold: {rep['all_classes_in_all_folds']} "
          f"(rarest class-fold cell = {rep['min_class_images_any_fold']} images)")

    # ---- tiling diagnostics ----------------------------------------------
    boxes = [(b.x1, b.y1, b.x2, b.y2)
             for r in records if r.is_defect for b in r.boxes]
    tstats = tiling.tile_assignment_stats(boxes)
    print("\n  tiling diagnostics (3 full-height strips, 277px overlap):")
    print(f"    boxes kept per strip     : {tstats['kept_by_tile']}")
    print(f"    orphan boxes (no strip)  : {tstats['orphan_boxes']} "
          f"({tstats['discard_rate']*100:.2f}%)  [M3 gate: < 3.00%]")
    print(f"    intact in >=1 strip      : {tstats['intact_boxes']} "
          f"({tstats['intact_boxes']/max(tstats['n_boxes'],1)*100:.2f}%)")
    print(f"    truncated in EVERY strip : {tstats['truncated_boxes']} "
          f"({tstats['truncation_rate']*100:.2f}%)  [only the global view has "
          f"their true extent]")
    print(f"    boxes in >1 strip        : {tstats['duplicated_across_tiles']} "
          f"({tstats['duplication_rate']*100:.2f}%)  [WBF resolves these]")

    # ---- YOLO labels ------------------------------------------------------
    if args.write_yolo:
        lab_dir = args.out / "labels"
        lab_dir.mkdir(parents=True, exist_ok=True)
        for r in records:
            (lab_dir / f"{Path(r.file_name).stem}.txt").write_text(
                "\n".join(convert.to_yolo_lines(r)), encoding="utf-8")
        print(f"\n  wrote {len(records)} YOLO label files to {lab_dir}")

    # ---- report -----------------------------------------------------------
    out = {
        "gate": "PASSED",
        "strict_normal": strict_normal,
        "stats": stats,
        "folds": rep,
        "tiling": tstats,
    }
    (args.reports / "m1_verification.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n  wrote {args.reports/'m1_verification.json'}")
    print("\nM1 COMPLETE -- proceed to M2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
