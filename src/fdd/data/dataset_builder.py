"""Materialise Ultralytics-format datasets for the M2 control and the M3 tiled run.

Two builders, one contract
--------------------------
``build_baseline``  -- the 640x640 control (M2).  The images are used at native
    2446x1000 and Ultralytics letterboxes them at load time, so nothing is
    re-encoded: files are **hard-linked** into the dataset tree (same NTFS
    volume => zero extra bytes, no admin rights, unlike symlinks on Windows).

``build_tiled``     -- the main event (M3).  Each image becomes 3 full-height
    1000x1000 strips plus 1 downscaled global view, and boxes are clipped with
    the >=40%-visible rule from ``tiling.py``.  These *are* new pixels, so they
    are encoded to disk (~4-6 GB for the defect set).

Both emit the ``images/{split}`` + ``labels/{split}`` layout that Ultralytics
requires -- its label lookup literally string-replaces ``/images/`` with
``/labels/`` in each image path, which is why a flatter layout does not work.

Val is always built from ONE fold and, for the tiled builder, evaluation still
happens on full images (see ``fdd.eval.coco_eval``) -- scoring on tiles inflates
mAP because it turns one hard full-image problem into four easy ones.
"""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .convert import ImageRecord, to_yolo_lines
from .labels import CATEGORY_NAMES_EN, IMAGE_HEIGHT, IMAGE_WIDTH
from .tiling import GLOBAL_SIZE, TILE_H, TILE_W, clip_box, tiles

GLOBAL_SUFFIX = "__g"
STRIP_SUFFIX = "__s{}"


@dataclass
class BuildReport:
    root: Path
    n_train_images: int
    n_val_images: int
    n_train_labels: int
    n_val_labels: int
    n_boxes_written: int
    n_boxes_dropped: int
    n_background_images: int
    yaml_path: Path

    @property
    def drop_rate(self) -> float:
        total = self.n_boxes_written + self.n_boxes_dropped
        return self.n_boxes_dropped / total if total else 0.0

    def as_dict(self) -> dict:
        return {
            "root": str(self.root),
            "train_images": self.n_train_images,
            "val_images": self.n_val_images,
            "train_labels": self.n_train_labels,
            "val_labels": self.n_val_labels,
            "boxes_written": self.n_boxes_written,
            "boxes_dropped": self.n_boxes_dropped,
            "drop_rate": self.drop_rate,
            "background_images": self.n_background_images,
            "data_yaml": str(self.yaml_path),
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link ``src`` to ``dst``; fall back to a copy across volumes."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_data_yaml(root: Path, *, train: str = "images/train", val: str = "images/val") -> Path:
    """Ultralytics dataset descriptor.  Class order == category ID - 1."""
    lines = [
        f"path: {root.resolve().as_posix()}",
        f"train: {train}",
        f"val: {val}",
        "names:",
        *[f"  {i}: {n}" for i, n in enumerate(CATEGORY_NAMES_EN)],
        "",
    ]
    p = root / "data.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _reset(root: Path, splits=("train", "val"), *, clean: bool = True) -> None:
    for sub in ("images", "labels"):
        for sp in splits:
            d = root / sub / sp
            if clean and d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)


def _split_of(record: ImageRecord, fold_of: dict[str, int], val_fold: int) -> str:
    return "val" if fold_of.get(record.file_name, -1) == val_fold else "train"


def _select(
    records: list[ImageRecord],
    fold_of: dict[str, int],
    val_fold: int,
    negative_ratio: float,
) -> list[tuple[ImageRecord, str]]:
    """Pair each record with its split, subsampling defect-free negatives.

    Neither reference paper uses the 3,663 normal images at all.  They are free
    false-positive suppression, but at ratio 1.0 they are 38% of the training
    set and slow every epoch down for little extra signal, so the ratio is a
    knob rather than a constant.
    """
    out: list[tuple[ImageRecord, str]] = []
    n_neg = 0
    max_neg = int(negative_ratio * sum(1 for r in records if r.is_defect))
    for r in records:
        sp = _split_of(r, fold_of, val_fold)
        if not r.is_defect:
            # Negatives are training-only: val must mirror the evaluation set,
            # and full-image COCO eval is run over the defect fold.
            if sp == "val" or n_neg >= max_neg:
                continue
            n_neg += 1
        out.append((r, sp))
    return out


# ---------------------------------------------------------------------------
# M2 -- 640x640 control
# ---------------------------------------------------------------------------
def build_baseline(
    records: list[ImageRecord],
    index: dict[str, Path],
    fold_of: dict[str, int],
    *,
    out_dir: str | Path,
    val_fold: int = 0,
    negative_ratio: float = 0.0,
    clean: bool = True,
) -> BuildReport:
    """Full-resolution images + full-image labels.  Ultralytics resizes at load."""
    root = Path(out_dir)
    _reset(root, clean=clean)

    counts = {"train": 0, "val": 0}
    label_counts = {"train": 0, "val": 0}
    n_boxes = 0
    n_bg = 0

    for r, sp in _select(records, fold_of, val_fold, negative_ratio):
        src = index.get(r.file_name)
        if src is None:
            continue
        stem = Path(r.file_name).stem
        link_or_copy(src, root / "images" / sp / r.file_name)
        lines = to_yolo_lines(r)
        (root / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts[sp] += 1
        label_counts[sp] += 1
        n_boxes += len(lines)
        if not lines:
            n_bg += 1

    yaml_path = write_data_yaml(root)
    return BuildReport(root, counts["train"], counts["val"],
                       label_counts["train"], label_counts["val"],
                       n_boxes, 0, n_bg, yaml_path)


# ---------------------------------------------------------------------------
# M3 -- native-resolution strips + global view
# ---------------------------------------------------------------------------
def _tile_jobs(
    record: ImageRecord, *, with_global: bool, strip_policy: str = "clip"
) -> tuple[list[dict], int]:
    """Plan the crops for one image: label geometry only, no pixels touched yet.

    A box is kept in a strip only if >=40% of its area survives the crop
    (``tiling.clip_box``).  Returns ``(jobs, n_orphans)`` -- an *orphan* being a
    box that survives in no emitted view at all.  Measured on all 9,523 real
    boxes that is exactly zero.

    ``strip_policy``
        ``"clip"``  (default) write the clipped fragment as the strip's label.
            Zero boxes are lost, but 10.4% of them are *truncated*: a 2446 px
            defect clipped to a 1000 px strip retains 40.9% of its area -- just
            over the keep threshold -- so the strip teaches a 1000 px box where
            the truth is 2446 px.
        ``"drop_truncated"``  omit a box from a strip unless it is whole there.
            Trades that label noise for fewer positives; the global view still
            carries every ultra-wide box at its true extent, so nothing is lost
            outright.  Which one wins is an empirical question -- run both.
    """
    stem = Path(record.file_name).stem
    jobs: list[dict] = []
    hits = [0] * len(record.boxes)

    for t in tiles():
        lines = []
        for i, b in enumerate(record.boxes):
            local = clip_box((b.x1, b.y1, b.x2, b.y2), t)
            if local is None:
                continue
            x1, y1, x2, y2 = local
            if strip_policy == "drop_truncated":
                whole = (x2 - x1) * (y2 - y1) >= 0.999 * b.area
                if not whole:
                    continue
            hits[i] += 1
            lines.append(
                f"{b.label - 1} {(x1 + x2) / 2 / TILE_W:.6f} {(y1 + y2) / 2 / TILE_H:.6f} "
                f"{(x2 - x1) / TILE_W:.6f} {(y2 - y1) / TILE_H:.6f}"
            )
        jobs.append({
            "name": f"{stem}{STRIP_SUFFIX.format(t.index)}.jpg",
            "crop": (t.x0, t.y0, t.x1, t.y1),
            "resize": None,
            "lines": lines,
        })

    if with_global:
        gw, gh = GLOBAL_SIZE
        lines = [
            f"{b.label - 1} {(b.x1 + b.x2) / 2 / IMAGE_WIDTH:.6f} "
            f"{(b.y1 + b.y2) / 2 / IMAGE_HEIGHT:.6f} "
            f"{b.w / IMAGE_WIDTH:.6f} {b.h / IMAGE_HEIGHT:.6f}"
            for b in record.boxes
        ]
        jobs.append({
            "name": f"{stem}{GLOBAL_SUFFIX}.jpg",
            "crop": None,
            "resize": (gw, gh),
            "lines": lines,
        })
        hits = [h + 1 for h in hits]

    return jobs, sum(1 for h in hits if h == 0)


def _render(src: Path, jobs: list[dict], img_dir: Path, lab_dir: Path, quality: int) -> tuple[int, int]:
    import cv2

    im = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if im is None:
        return (0, 0)
    if im.shape[1] != IMAGE_WIDTH or im.shape[0] != IMAGE_HEIGHT:
        raise ValueError(f"{src.name}: expected {IMAGE_WIDTH}x{IMAGE_HEIGHT}, got "
                         f"{im.shape[1]}x{im.shape[0]}")

    written = boxes = 0
    for j in jobs:
        if j["crop"] is not None:
            x0, y0, x1, y1 = j["crop"]
            out = im[y0:y1, x0:x1]
        else:
            out = cv2.resize(im, j["resize"], interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(img_dir / j["name"]), out,
                    [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        (lab_dir / f"{Path(j['name']).stem}.txt").write_text(
            "\n".join(j["lines"]), encoding="utf-8")
        written += 1
        boxes += len(j["lines"])
    return written, boxes


def build_tiled(
    records: list[ImageRecord],
    index: dict[str, Path],
    fold_of: dict[str, int],
    *,
    out_dir: str | Path,
    val_fold: int = 0,
    negative_ratio: float = 0.0,
    with_global: bool = True,
    strip_policy: str = "clip",
    jpeg_quality: int = 92,
    workers: int = 8,
    clean: bool = True,
    progress=None,
) -> BuildReport:
    """Write 3 native strips (+1 global view) per image with remapped labels.

    ``progress`` may be ``tqdm`` (or any callable returning an iterator) so the
    notebook can show a bar without this module importing one.
    """
    root = Path(out_dir)
    _reset(root, clean=clean)

    plan: list[tuple[Path, list[dict], str]] = []
    n_orphans = 0
    for r, sp in _select(records, fold_of, val_fold, negative_ratio):
        src = index.get(r.file_name)
        if src is None:
            continue
        jobs, orphans = _tile_jobs(r, with_global=with_global, strip_policy=strip_policy)
        n_orphans += orphans
        plan.append((src, jobs, sp))

    counts = {"train": 0, "val": 0}
    totals = {"boxes": 0, "bg": 0}

    def run(item):
        src, jobs, sp = item
        return sp, _render(src, jobs, root / "images" / sp, root / "labels" / sp, jpeg_quality)

    it = plan if progress is None else progress(plan)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for sp, (written, boxes) in ex.map(run, it):
            counts[sp] += written
            totals["boxes"] += boxes

    # background tiles = crops that ended up with no surviving box
    for sub in ("train", "val"):
        d = root / "labels" / sub
        if d.exists():
            totals["bg"] += sum(1 for p in d.glob("*.txt") if p.stat().st_size == 0)

    yaml_path = write_data_yaml(root)
    return BuildReport(
        root, counts["train"], counts["val"], counts["train"], counts["val"],
        totals["boxes"], n_orphans, totals["bg"], yaml_path,
    )
