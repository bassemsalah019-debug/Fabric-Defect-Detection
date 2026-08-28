#!/usr/bin/env python3
"""M1 completion -- the checks that need real pixels.

The annotation gate can pass on a machine with no images at all, so these are
the assertions it structurally cannot make:

1. every annotated file name actually exists on disk
2. every image is exactly 2446x1000 (the YOLO normalisation maths hardcodes it,
   so one odd-sized image produces silently wrong labels rather than an error)
3. the boxes, drawn back onto the pixels, land on visible defects

(3) is not a metric and cannot be automated, which is exactly why it matters: a
coordinate or taxonomy bug still produces a plausible-looking number.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdd.data import images  # noqa: E402
from fdd.data.labels import IMAGE_HEIGHT, IMAGE_WIDTH  # noqa: E402
from fdd.project import Project  # noqa: E402
from fdd.utils import viz  # noqa: E402


def main() -> int:
    proj = Project(ROOT, ROOT.parent)
    proj.mkdirs()
    state = proj.load()
    idx = state.index

    print("=" * 72)
    print("M1 IMAGE VERIFICATION")
    print("=" * 72)

    failures: list[str] = []

    # -- counts --------------------------------------------------------------
    # A short TRAIN split invalidates every number this project will ever
    # report, so it blocks.  A short TEST split costs a few submission rows and
    # is recorded instead -- the released testB archive has 12 corrupt members
    # (bad CRC / broken deflate stream) that no amount of retrying recovers.
    ver = images.verify_index(idx)
    blocking = {"defect", "normal"}
    for k, v in ver["expected"].items():
        got = ver["counts"].get(k, 0)
        status = "OK" if got == v else ("MISMATCH" if k in blocking else
                                        f"SHORT by {v - got} (archive corruption)")
        print(f"  {k:8s} {got:6,} / {v:,}  {status}")
        if got != v and k in blocking:
            failures.append(f"{k}: {got} != {v}")

    # -- every annotated image present ---------------------------------------
    missing = [r.file_name for r in state.defect if r.file_name not in idx["defect"]]
    print(f"\n  annotated images present : {len(state.defect) - len(missing):,}/"
          f"{len(state.defect):,}")
    if missing:
        failures.append(f"{len(missing)} annotated images missing (e.g. {missing[:3]})")

    # -- dimensions ----------------------------------------------------------
    paths = list(idx["defect"].values()) + list(idx["normal"].values())
    t0 = time.time()
    dim = images.verify_dimensions(paths)
    print(f"  dimension check          : {dim['checked']:,} JPEG headers in "
          f"{time.time() - t0:.1f}s")
    print(f"    wrong size             : {dim['n_wrong_size']}")
    print(f"    unreadable             : {dim['n_unreadable']}")
    if not dim["ok"]:
        failures.append(f"{dim['n_wrong_size']} wrong-size, "
                        f"{dim['n_unreadable']} unreadable "
                        f"(expected {IMAGE_WIDTH}x{IMAGE_HEIGHT}); "
                        f"examples {dim['wrong_size'][:3]} {dim['unreadable'][:3]}")

    # -- test sets are also 2446x1000 ---------------------------------------
    # Full sweep, not a sample: a truncated JPEG that survived extraction would
    # crash inference 20 minutes into a submission run.
    test_dims = {}
    for split in ("testA", "testB"):
        d = images.verify_dimensions(list(idx[split].values()))
        test_dims[split] = {k: v for k, v in d.items() if k != "wrong_size"}
        detail = ("OK" if d["ok"] else
                  f"{d['n_wrong_size']} wrong size, {d['n_unreadable']} unreadable")
        print(f"  {split} ({d['checked']:,} images) : {detail}")
        if not d["ok"]:
            failures.append(f"{split}: {detail}")

    # -- visual artefacts ----------------------------------------------------
    flat = state.flat_index
    print("\n  writing visual checks:")
    grid = viz.overlay_grid(state.records, flat, proj.reports / "overlay_grid.jpg",
                            n=20, cols=2, width=900, seed=42)
    print(f"    {grid.name}  ({grid.stat().st_size / 1024**2:.1f} MB)")

    wide = max(state.defect, key=lambda r: max((b.w for b in r.boxes), default=0))
    diag = viz.tiling_diagram(wide, flat, proj.reports / "tiling_diagram.jpg")
    print(f"    {diag.name}  (widest box {max(b.w for b in wide.boxes):.0f} px)")

    smallest = min((r for r in state.defect if r.boxes),
                   key=lambda r: min(b.area for b in r.boxes))
    cmp = viz.resolution_comparison(smallest, flat,
                                    proj.reports / "resolution_comparison.png")
    print(f"    {cmp.name}")

    report = {
        "counts": ver["counts"],
        "dimensions_ok": dim["ok"],
        "n_wrong_size": dim["n_wrong_size"],
        "n_unreadable": dim["n_unreadable"],
        "missing_annotated_images": len(missing),
        "test_dimensions": test_dims,
        "test_shortfall": {k: ver["expected"][k] - ver["counts"].get(k, 0)
                           for k in ("testA", "testB")},
        "failures": failures,
        "ok": not failures,
    }
    (proj.reports / "m1_images.json").write_text(json.dumps(report, indent=2),
                                                 encoding="utf-8")

    print("\n" + "=" * 72)
    if failures:
        print("GATE: FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("GATE: PASSED -- M1 complete, proceed to M2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
