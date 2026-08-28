"""Zip extraction with __MACOSX filtering.

The released archives were built on macOS and every real file is shadowed by a
``__MACOSX/..._<name>`` AppleDouble resource fork.  Roughly half of all zip
entries are junk.  Globbing ``*.jpg`` without filtering yields ~2x phantom
files that fail to open.

partA / partB
-------------
Both archives contain a byte-identical ``Annotations/anno_train.json`` covering
ALL 4,774 train1 defect images, but their image sets are disjoint (verified:
zero filename overlap).  Extract both image folders; take the JSON once.
"""

from __future__ import annotations

import zipfile
import zlib
from pathlib import Path

# Corruption surfaces as at least three unrelated exception types depending on
# where in the deflate stream the damage sits: a CRC mismatch after a clean
# decompress (BadZipFile), a broken huffman table mid-stream (zlib.error), or a
# truncated member (EOFError). Catching only the first one aborts the run on the
# second, which is exactly what happened on the testB archive.
CORRUPT_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, OSError)

ARCHIVES = {
    "train1_partA": "smartdiagnosisofclothflaw_round1train1_datasets_partA.zip",
    "train1_partB": "smartdiagnosisofclothflaw_round1train1_datasets_partB.zip",
    "train2": "smartdiagnosisofclothflaw_round1train2_datasets.zip",
    "testA": "smartdiagnosisofclothflaw_round1testA_datasets.zip",
    "testB": "smartdiagnosisofclothflaw_round1testB_datasets.zip",
}

EXPECTED_COUNTS = {
    "train1_partA": {"defect": 2387, "normal": 1269},
    "train1_partB": {"defect": 2387, "normal": 1269},
    "train2": {"defect": 1139, "normal": 1125},
    "testA": {"images": 1000},
    "testB": {"images": 1842},
}


def is_junk(name: str) -> bool:
    """True for macOS resource forks and directory entries."""
    return (
        name.startswith("__MACOSX/")
        or "/._" in name
        or Path(name).name.startswith("._")
        or name.endswith("/")
    )


def extract(
    zip_path: str | Path,
    dest: str | Path,
    *,
    verbose: bool = True,
    tolerate_corrupt: bool = True,
) -> dict:
    """Extract one archive, skipping junk.  Returns per-suffix counts + failures.

    ``tolerate_corrupt`` -- the released ``testB`` archive contains at least one
    member with a bad CRC-32.  Aborting the whole extraction over one unreadable
    JPEG loses 1,841 good ones, so by default a failed member is recorded and
    skipped.  The names are returned so the caller can report exactly what is
    missing rather than silently shipping a short dataset.
    """
    zip_path, dest = Path(zip_path), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    failed: list[tuple[str, str]] = []

    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if not is_junk(n)]
        for n in members:
            try:
                zf.extract(n, dest)
            except CORRUPT_ERRORS as exc:
                if not tolerate_corrupt:
                    raise
                failed.append((n, f"{type(exc).__name__}: {exc}"))
                # A partially written file is worse than none: it would pass a
                # glob and then fail to decode deep inside the dataloader.
                partial = dest / n
                if partial.exists():
                    try:
                        partial.unlink()
                    except OSError:
                        pass
                continue
            counts[Path(n).suffix.lower()] = counts.get(Path(n).suffix.lower(), 0) + 1

    if verbose:
        ok = sum(counts.values())
        print(f"{zip_path.name}: extracted {ok}/{len(members)} files -> {dest}")
        for suf, c in sorted(counts.items()):
            print(f"    {suf or '<none>'}: {c}")
        if failed:
            print(f"    CORRUPT (skipped): {len(failed)}")
            for name, why in failed[:5]:
                print(f"      {name}  --  {why}")
            if len(failed) > 5:
                print(f"      ... and {len(failed) - 5} more")

    counts["_failed"] = len(failed)
    counts["_failed_names"] = [n for n, _ in failed]  # type: ignore[assignment]
    return counts


def scan_integrity(zip_path: str | Path, *, verbose: bool = True) -> dict:
    """Read every member and report which ones are unreadable.

    ``ZipFile.testzip()`` stops at the first bad member, which tells you nothing
    about the scale of the damage.  This keeps going, so "one bad JPEG" and
    "the second half of the archive is shredded" are distinguishable -- and they
    imply very different responses.
    """
    zip_path = Path(zip_path)
    bad: list[tuple[str, str]] = []
    n_ok = 0

    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if not is_junk(n)]
        for n in members:
            try:
                with zf.open(n) as fh:
                    while fh.read(1 << 20):
                        pass
                n_ok += 1
            except CORRUPT_ERRORS as exc:
                bad.append((n, f"{type(exc).__name__}: {exc}"))

    out = {
        "archive": zip_path.name,
        "members": len(members),
        "readable": n_ok,
        "corrupt": len(bad),
        "corrupt_names": [n for n, _ in bad],
        "first_corrupt_index": (members.index(bad[0][0]) if bad else None),
        "ok": not bad,
    }
    if verbose:
        print(f"{zip_path.name}: {n_ok}/{len(members)} readable, "
              f"{len(bad)} corrupt")
        for n, why in bad[:5]:
            print(f"    {n}  --  {why}")
        if len(bad) > 5:
            print(f"    ... and {len(bad) - 5} more")
    return out


def verify_extraction(root: str | Path) -> dict:
    """Count what actually landed on disk, for the M1 gate."""
    root = Path(root)
    out: dict[str, int] = {}
    for key, sub in (
        ("train1_defect", "**/partA/defect_Images"),
        ("train1_defect_b", "**/partB/defect_Images"),
        ("train1_normal", "**/partA/normal_Images"),
        ("train1_normal_b", "**/partB/normal_Images"),
        ("train2_defect", "**/guangdong1_round1_train2_*/defect_Images"),
        ("train2_normal", "**/guangdong1_round1_train2_*/normal_Images"),
        ("testA", "**/guangdong1_round1_testA_*"),
        ("testB", "**/guangdong1_round1_testB_*"),
    ):
        n = 0
        for d in root.glob(sub):
            if d.is_dir():
                n += sum(1 for p in d.glob("*.jpg") if not p.name.startswith("._"))
        out[key] = n

    out["train1_defect_total"] = out["train1_defect"] + out["train1_defect_b"]
    out["train1_normal_total"] = out["train1_normal"] + out["train1_normal_b"]
    out["defect_total"] = out["train1_defect_total"] + out["train2_defect"]
    out["normal_total"] = out["train1_normal_total"] + out["train2_normal"]
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zips", type=Path, required=True,
                    help="folder containing the 5 .zip archives")
    ap.add_argument("--dest", type=Path, default=Path("data/raw"))
    args = ap.parse_args()

    layout = {
        "train1_partA": "train1", "train1_partB": "train1",
        "train2": "train2", "testA": "testA", "testB": "testB",
    }
    for key, fname in ARCHIVES.items():
        src = args.zips / fname
        if not src.exists():
            print(f"SKIP (missing): {src}")
            continue
        extract(src, args.dest / layout[key])

    print("\n--- extraction verification ---")
    got = verify_extraction(args.dest)
    for k, v in got.items():
        print(f"  {k:22s} {v}")
    ok = got["defect_total"] == 5913 and got["normal_total"] == 3663
    print(f"\n  defect_total == 5913 and normal_total == 3663: {ok}")
    raise SystemExit(0 if ok else 1)
