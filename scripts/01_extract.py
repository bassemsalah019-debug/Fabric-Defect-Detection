#!/usr/bin/env python3
"""Extract the five release archives and verify what landed on disk.

Separate from ``fdd.data.extract``'s own ``__main__`` so it can run unattended
and leave a machine-readable report behind for the notebook to pick up.

Filters ``__MACOSX/`` AppleDouble resource forks -- roughly half of every
archive's entries are macOS junk and would otherwise appear as ~2x phantom
".jpg" files that fail to open (risk R3).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdd.data.extract import ARCHIVES, extract, verify_extraction  # noqa: E402

LAYOUT = {
    "train1_partA": "train1", "train1_partB": "train1",
    "train2": "train2", "testA": "testA", "testB": "testB",
}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", type=Path, default=ROOT.parent)
    ap.add_argument("--dest", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--reports", type=Path, default=ROOT / "artifacts" / "reports")
    ap.add_argument("--only", nargs="*", default=None,
                    help=f"subset of {sorted(ARCHIVES)} to (re)extract")
    args = ap.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)

    print("=" * 72, flush=True)
    print("EXTRACTION", flush=True)
    print("=" * 72, flush=True)

    t_all = time.time()
    corrupt: dict[str, list[str]] = {}
    for key, fname in ARCHIVES.items():
        if args.only and key not in args.only:
            continue
        src = args.zips / fname
        if not src.exists():
            print(f"SKIP (missing): {src}", flush=True)
            continue
        t0 = time.time()
        print(f"\n-> {fname}  ({src.stat().st_size / 1024**3:.2f} GB)", flush=True)
        counts = extract(src, args.dest / LAYOUT[key])
        if counts.get("_failed"):
            corrupt[key] = counts["_failed_names"]
        print(f"   done in {(time.time() - t0) / 60:.1f} min", flush=True)

    print(f"\ntotal {(time.time() - t_all) / 60:.1f} min", flush=True)

    if corrupt:
        print("\n--- CORRUPT ARCHIVE MEMBERS (skipped, not recoverable) ---",
              flush=True)
        for key, names in corrupt.items():
            print(f"  {key}: {len(names)} unreadable", flush=True)
            for n in names[:10]:
                print(f"    {n}", flush=True)

    print("\n--- verification ---", flush=True)
    got = verify_extraction(args.dest)
    for k, v in got.items():
        print(f"  {k:22s} {v:,}", flush=True)

    # The training gate is the one that blocks the pipeline. A short test split
    # costs a few submission rows; a short TRAIN split invalidates every number.
    train_ok = got["defect_total"] == 5913 and got["normal_total"] == 3663
    test_ok = got["testA"] == 1000 and got["testB"] == 1842
    print(f"\n  GATE train (5913 defect / 3663 normal): "
          f"{'PASSED' if train_ok else 'FAILED'}", flush=True)
    print(f"  test  (testA 1000 / testB 1842)       : "
          f"{'complete' if test_ok else 'SHORT — see corrupt members above'}",
          flush=True)

    (args.reports / "extraction.json").write_text(
        json.dumps({"counts": got, "train_ok": train_ok, "test_ok": test_ok,
                    "corrupt": corrupt,
                    "minutes": round((time.time() - t_all) / 60, 2)}, indent=2),
        encoding="utf-8")
    return 0 if train_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
