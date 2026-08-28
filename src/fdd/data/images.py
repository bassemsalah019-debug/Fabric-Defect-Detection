"""Locate extracted JPEGs on disk and verify their geometry.

The annotation JSON references bare file names.  After extraction those names
live under four different folders (``partA``/``partB`` x ``defect``/``normal``
plus train2), so every downstream step needs one authoritative
``{file_name: absolute path}`` index.

Verified in this dataset: partA and partB share ZERO file names, and train1
shares zero names with train2 -- so a flat index is unambiguous.  The builder
asserts that rather than assuming it.
"""

from __future__ import annotations

from pathlib import Path

from .labels import IMAGE_HEIGHT, IMAGE_WIDTH

# Globs relative to data/raw.  Order matters only for the duplicate report.
DEFECT_GLOBS = (
    "train1/**/partA/defect_Images",
    "train1/**/partB/defect_Images",
    "train2/**/defect_Images",
)
NORMAL_GLOBS = (
    "train1/**/partA/normal_Images",
    "train1/**/partB/normal_Images",
    "train2/**/normal_Images",
)
TEST_GLOBS = {
    "testA": "testA/**/guangdong1_round1_testA_*",
    "testB": "testB/**/guangdong1_round1_testB_*",
}


class ImageIndexError(RuntimeError):
    """Raised when the on-disk images contradict the expected layout."""


def _jpgs(d: Path) -> list[Path]:
    """Real JPEGs only -- ``._*`` AppleDouble stubs are macOS resource forks."""
    return [p for p in d.glob("*.jpg") if not p.name.startswith("._")]


def _index(root: Path, globs) -> dict[str, Path]:
    out: dict[str, Path] = {}
    clashes: list[str] = []
    for g in globs:
        for d in root.glob(g):
            if not d.is_dir():
                continue
            for p in _jpgs(d):
                if p.name in out:
                    clashes.append(p.name)
                out[p.name] = p
    if clashes:
        raise ImageIndexError(
            f"{len(clashes)} duplicate file names across source folders "
            f"(e.g. {clashes[:5]}). The flat-name assumption is broken -- "
            "namespace the files by source before continuing."
        )
    return out


def build_index(data_root: str | Path) -> dict[str, dict[str, Path]]:
    """Index every extracted image.  Keys: ``defect``, ``normal``, ``testA``, ``testB``."""
    root = Path(data_root)
    idx = {"defect": _index(root, DEFECT_GLOBS), "normal": _index(root, NORMAL_GLOBS)}
    for key, g in TEST_GLOBS.items():
        idx[key] = _index(root, (g,))
    return idx


def verify_index(idx: dict[str, dict[str, Path]], *, expect: dict[str, int] | None = None) -> dict:
    """Count check against the measured ground truth."""
    expect = expect or {"defect": 5913, "normal": 3663, "testA": 1000, "testB": 1842}
    got = {k: len(v) for k, v in idx.items()}
    failures = [f"{k}: {got.get(k, 0)} != {n}" for k, n in expect.items()
                if got.get(k, 0) != n]
    return {"counts": got, "expected": expect, "failures": failures, "ok": not failures}


def verify_dimensions(
    paths, *, sample: int | None = None, seed: int = 42
) -> dict:
    """Assert every image is exactly 2446x1000.

    ``sample=None`` checks all of them.  Reading only the JPEG header via PIL
    (``.size`` before ``.load()``) makes a full 9,576-image pass cheap.
    """
    from PIL import Image

    paths = list(paths)
    if sample is not None and sample < len(paths):
        import random

        paths = random.Random(seed).sample(paths, sample)

    bad: list[tuple[str, tuple[int, int]]] = []
    unreadable: list[str] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                if im.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
                    bad.append((Path(p).name, im.size))
        except Exception:  # noqa: BLE001 - a corrupt JPEG must not abort the sweep
            unreadable.append(Path(p).name)

    return {
        "checked": len(paths),
        "expected_size": (IMAGE_WIDTH, IMAGE_HEIGHT),
        "wrong_size": bad[:20],
        "n_wrong_size": len(bad),
        "unreadable": unreadable[:20],
        "n_unreadable": len(unreadable),
        "ok": not bad and not unreadable,
    }
