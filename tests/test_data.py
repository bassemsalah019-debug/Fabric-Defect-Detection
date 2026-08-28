"""M1 regression tests.  Run: pytest -q  (or python tests/test_data.py)"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdd.data import convert, split, tiling  # noqa: E402
from fdd.data.labels import (  # noqa: E402
    CATEGORY_NAMES_EN, DEFECT_NAME_TO_LABEL, NUM_CLASSES,
    from_yolo_index, to_label, to_yolo_index,
)

T1 = ROOT / "data/raw/train1/Annotations/anno_train.json"
T2 = ROOT / "data/raw/train2/Annotations/anno_train.json"


# --------------------------------------------------------------------------
# label taxonomy
# --------------------------------------------------------------------------
def test_the_shuangwei_trap():
    """双纬 (weft) is in the DATA; 双维 (dimension) is in the README."""
    assert "双纬" in DEFECT_NAME_TO_LABEL, "the actual data spelling is missing"
    assert "双维" in DEFECT_NAME_TO_LABEL, "the README spelling is missing"
    assert to_label("双纬") == to_label("双维") == 20
    assert ord("双纬"[1]) != ord("双维"[1]), "these must be different characters"


def test_taxonomy_shape():
    assert len(DEFECT_NAME_TO_LABEL) == 35   # 34 real names + the README variant
    assert set(DEFECT_NAME_TO_LABEL.values()) == set(range(1, NUM_CLASSES + 1))
    assert len(CATEGORY_NAMES_EN) == NUM_CLASSES


def test_yolo_index_roundtrip():
    for cid in range(1, NUM_CLASSES + 1):
        assert from_yolo_index(to_yolo_index(cid)) == cid
    assert to_yolo_index(1) == 0 and to_yolo_index(20) == 19


# --------------------------------------------------------------------------
# conversion gate
# --------------------------------------------------------------------------
def test_m1_gate():
    records = convert.build_dataset(T1, T2)
    stats = convert.verify(records, strict_normal=False)
    assert stats["defect_images"] == convert.EXPECTED_DEFECT_IMAGES
    assert stats["boxes"] == convert.EXPECTED_BOXES
    assert stats["per_category"] == convert.EXPECTED_PER_CATEGORY
    assert stats["distinct_defect_names"] == 34


def test_partA_partB_double_load_is_detected():
    """Loading the identical train1 JSON twice must trip the gate."""
    records = convert.build_dataset(T1, T2) + convert.build_dataset(T1, T2)
    try:
        convert.verify(records, strict_normal=False)
    except convert.ConversionError as exc:
        assert "boxes" in str(exc) or "duplicate" in str(exc)
    else:
        raise AssertionError("double-load was NOT detected -- gate is too weak")


def test_coco_is_xywh_and_yolo_is_normalised():
    records = convert.build_dataset(T1, T2)
    coco = convert.to_coco(records[:50], include_normal=False)
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        assert w > 0 and h > 0
        assert abs(a["area"] - round(w * h, 2)) < 1.0
    for line in convert.to_yolo_lines(records[0]):
        cls, cx, cy, w, h = line.split()
        assert 0 <= int(cls) < NUM_CLASSES
        assert all(0.0 <= float(v) <= 1.0 for v in (cx, cy, w, h))


def test_submission_schema():
    out = convert.to_submission([
        {"name": "a.jpg", "category": 3, "bbox": [1.234, 2.345, 9.876, 8.765],
         "score": 0.5}
    ])
    assert out == [{"name": "a.jpg", "category": 3,
                    "bbox": [1.23, 2.35, 9.88, 8.77], "score": 0.5}]
    json.dumps(out)  # must be serialisable


# --------------------------------------------------------------------------
# tiling
# --------------------------------------------------------------------------
def test_tile_layout_covers_full_width():
    t = tiling.tiles()
    assert len(t) == 3
    assert t[0].x0 == 0 and t[-1].x1 == 2446
    assert all(x.h == 1000 for x in t), "strips must be full height"
    overlaps = [t[i].x1 - t[i + 1].x0 for i in range(len(t) - 1)]
    assert all(o == 277 for o in overlaps), overlaps


def test_clip_and_unclip_roundtrip():
    t = tiling.tiles()[1]
    box = (800.0, 100.0, 900.0, 400.0)          # fully inside strip 1
    local = tiling.clip_box(box, t)
    assert local is not None
    assert tiling.to_global(local, t) == box


def test_clip_rejects_slivers():
    t = tiling.tiles()[0]                        # x in [0, 1000)
    assert tiling.clip_box((990.0, 0.0, 1990.0, 100.0), t) is None  # 1% visible
    assert tiling.clip_box((0.0, 0.0, 100.0, 100.0), t) is not None


def test_no_box_is_orphaned_by_the_strip_layout():
    records = convert.build_dataset(T1, T2)
    boxes = [(b.x1, b.y1, b.x2, b.y2) for r in records for b in r.boxes]
    s = tiling.tile_assignment_stats(boxes)
    assert s["discard_rate"] < 0.03, f"M3 gate: {s['discard_rate']:.3%} orphaned"


def test_global_view_rescaling():
    full = tiling.scale_to_global((0.0, 0.0, 1632.0, 667.0))
    assert abs(full[2] - 2446) < 1e-6 and abs(full[3] - 1000) < 1e-6


# --------------------------------------------------------------------------
# splitting
# --------------------------------------------------------------------------
def test_every_class_appears_in_every_fold():
    records = convert.build_dataset(T1, T2)
    labels = [r.labels for r in records]
    folds = split.iterative_stratification(labels, 5, seed=42)
    rep = split.fold_report(labels, folds, 5)
    assert rep["all_classes_in_all_folds"], rep["min_class_images_any_fold"]
    sizes = [f["n_samples"] for f in rep["folds"].values()]
    assert max(sizes) - min(sizes) < 0.05 * sum(sizes) / 5 + 50, sizes


def test_split_is_deterministic_and_disjoint():
    records = convert.build_dataset(T1, T2)
    labels = [r.labels for r in records]
    a = split.iterative_stratification(labels, 5, seed=42)
    b = split.iterative_stratification(labels, 5, seed=42)
    assert (a == b).all(), "split must be reproducible"
    assert set(a.tolist()) == {0, 1, 2, 3, 4}
    assert (a >= 0).all(), "every sample must be assigned exactly one fold"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
