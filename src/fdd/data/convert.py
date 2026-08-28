"""Annotation ingestion + COCO/YOLO conversion, with hard assertions.

The Tianchi annotation file is a FLAT list -- one entry per bounding box, not
per image::

    [{"name": "<img>.jpg", "defect_name": "断氨纶", "bbox": [x1, y1, x2, y2]}, ...]

``bbox`` is absolute-pixel **xyxy**, not xywh.

partA / partB trap
------------------
``partA/Annotations/anno_train.json`` and ``partB/Annotations/anno_train.json``
are byte-identical (md5 8ca9efa45e3f4ade805a12019a5880a3) and EACH covers all
4,774 train1 defect images.  Load it once.  Loading both doubles every box.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .labels import (
    CATEGORY_NAMES_EN,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    to_label,
    to_yolo_index,
)

# ---------------------------------------------------------------------------
# Expected values measured directly from the released zips.  These are the
# M1 gate.  If your run disagrees, the pipeline is wrong -- not these numbers.
# ---------------------------------------------------------------------------
EXPECTED_DEFECT_IMAGES = 5913
EXPECTED_NORMAL_IMAGES = 3663
EXPECTED_BOXES = 9523
EXPECTED_PER_CATEGORY: dict[int, int] = {
    1: 312, 2: 401, 3: 1055, 4: 1996, 5: 134,
    6: 161, 7: 195, 8: 213, 9: 396, 10: 284,
    11: 160, 12: 915, 13: 452, 14: 336, 15: 473,
    16: 302, 17: 546, 18: 361, 19: 470, 20: 361,
}
assert sum(EXPECTED_PER_CATEGORY.values()) == EXPECTED_BOXES


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: int
    defect_name: str

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass
class ImageRecord:
    file_name: str
    source: str                       # "train1" | "train2"
    is_defect: bool
    width: int = IMAGE_WIDTH
    height: int = IMAGE_HEIGHT
    boxes: list[Box] = field(default_factory=list)

    @property
    def labels(self) -> set[int]:
        return {b.label for b in self.boxes}


class ConversionError(RuntimeError):
    """Raised when an M1 gate assertion fails."""


def load_annotations(json_path: str | Path, source: str) -> dict[str, list[Box]]:
    """Read one ``anno_train.json`` into ``{file_name: [Box, ...]}``."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ConversionError(f"{json_path}: expected a JSON list, got {type(raw)}")

    grouped: dict[str, list[Box]] = defaultdict(list)
    unmapped: Counter[str] = Counter()

    for i, entry in enumerate(raw):
        name = entry["name"]
        dn = entry["defect_name"]
        x1, y1, x2, y2 = (float(v) for v in entry["bbox"])
        try:
            label = to_label(dn)
        except KeyError:
            unmapped[dn] += 1
            continue
        if not (0 <= x1 < x2 <= IMAGE_WIDTH and 0 <= y1 < y2 <= IMAGE_HEIGHT):
            raise ConversionError(
                f"{json_path}[{i}] ({name}): bbox out of bounds or degenerate: "
                f"[{x1}, {y1}, {x2}, {y2}]"
            )
        grouped[name].append(Box(x1, y1, x2, y2, label, dn))

    if unmapped:
        raise ConversionError(
            "Unmapped defect_name values (do NOT drop these rows -- extend "
            f"DEFECT_NAME_TO_LABEL): {dict(unmapped)}"
        )
    return dict(grouped)


def build_dataset(
    train1_json: str | Path,
    train2_json: str | Path,
    train1_normal: list[str] | None = None,
    train2_normal: list[str] | None = None,
) -> list[ImageRecord]:
    """Assemble the full record list.

    ``train1_json`` must be given ONCE (either the partA or the partB copy --
    they are identical and each covers all of train1).
    """
    records: list[ImageRecord] = []

    for src, path in (("train1", train1_json), ("train2", train2_json)):
        for file_name, boxes in load_annotations(path, src).items():
            records.append(ImageRecord(file_name, src, True, boxes=boxes))

    for src, names in (("train1", train1_normal), ("train2", train2_normal)):
        for file_name in names or []:
            records.append(ImageRecord(file_name, src, False))

    return records


def verify(records: list[ImageRecord], *, strict_normal: bool = True) -> dict:
    """Run the M1 gate.  Raises ConversionError on any failure."""
    defect = [r for r in records if r.is_defect]
    normal = [r for r in records if not r.is_defect]
    boxes = [b for r in defect for b in r.boxes]

    failures: list[str] = []

    if len(defect) != EXPECTED_DEFECT_IMAGES:
        failures.append(f"defect images: {len(defect)} != {EXPECTED_DEFECT_IMAGES}")
    if strict_normal and len(normal) != EXPECTED_NORMAL_IMAGES:
        failures.append(f"normal images: {len(normal)} != {EXPECTED_NORMAL_IMAGES}")
    if len(boxes) != EXPECTED_BOXES:
        failures.append(f"boxes: {len(boxes)} != {EXPECTED_BOXES}")

    per_cat = Counter(b.label for b in boxes)
    if set(per_cat) != set(range(1, NUM_CLASSES + 1)):
        failures.append(f"category ids present: {sorted(per_cat)} != 1..{NUM_CLASSES}")
    for cid, expected in EXPECTED_PER_CATEGORY.items():
        if per_cat.get(cid, 0) != expected:
            failures.append(f"category {cid}: {per_cat.get(cid, 0)} != {expected}")

    dupes = [n for n, c in Counter(r.file_name for r in records).items() if c > 1]
    if dupes:
        failures.append(f"duplicate file_name entries ({len(dupes)}): {dupes[:5]}")

    bad_dims = [r.file_name for r in records
                if (r.width, r.height) != (IMAGE_WIDTH, IMAGE_HEIGHT)]
    if bad_dims:
        failures.append(f"non-2446x1000 images ({len(bad_dims)}): {bad_dims[:5]}")

    if "双纬" not in {b.defect_name for b in boxes}:
        failures.append("sanity: '双纬' not found -- the trap fix may be inactive")

    if failures:
        raise ConversionError("M1 GATE FAILED:\n  - " + "\n  - ".join(failures))

    return {
        "defect_images": len(defect),
        "normal_images": len(normal),
        "boxes": len(boxes),
        "per_category": dict(sorted(per_cat.items())),
        "distinct_defect_names": len({b.defect_name for b in boxes}),
        "max_boxes_per_image": max(len(r.boxes) for r in defect),
        "multi_class_images": sum(1 for r in defect if len(r.labels) > 1),
    }


# ---------------------------------------------------------------------------
# Emitters
# ---------------------------------------------------------------------------
def to_coco(records: list[ImageRecord], *, include_normal: bool = True) -> dict:
    """Serialise to COCO detection format (category IDs 1..20 preserved)."""
    images, annotations = [], []
    ann_id = 1
    for img_id, r in enumerate(records, start=1):
        if not include_normal and not r.is_defect:
            continue
        images.append({
            "id": img_id,
            "file_name": r.file_name,
            "width": r.width,
            "height": r.height,
            "source": r.source,
            "is_defect": r.is_defect,
        })
        for b in r.boxes:
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": b.label,
                "bbox": [round(b.x1, 2), round(b.y1, 2),
                         round(b.w, 2), round(b.h, 2)],   # COCO = xywh
                "area": round(b.area, 2),
                "iscrowd": 0,
            })
            ann_id += 1
    return {
        "info": {"description": "Tianchi Guangdong Round-1 cloth flaw detection"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": n, "supercategory": "defect"}
                       for i, n in enumerate(CATEGORY_NAMES_EN)],
    }


def to_yolo_lines(record: ImageRecord) -> list[str]:
    """YOLO txt lines: ``cls cx cy w h`` normalised.  Empty for normal images."""
    out = []
    for b in record.boxes:
        cx = (b.x1 + b.x2) / 2 / record.width
        cy = (b.y1 + b.y2) / 2 / record.height
        w = b.w / record.width
        h = b.h / record.height
        out.append(f"{to_yolo_index(b.label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def to_submission(
    predictions: list[dict], *, ndigits: int = 2
) -> list[dict]:
    """Competition ``result.json`` schema.

    Each prediction: ``{"name", "category", "bbox": [x1,y1,x2,y2], "score"}``.
    Defect-free images must simply be absent from the list.
    """
    out = []
    for p in predictions:
        x1, y1, x2, y2 = p["bbox"]
        out.append({
            "name": p["name"],
            "category": int(p["category"]),
            "bbox": [round(float(x1), ndigits), round(float(y1), ndigits),
                     round(float(x2), ndigits), round(float(y2), ndigits)],
            "score": float(p["score"]),
        })
    return out
