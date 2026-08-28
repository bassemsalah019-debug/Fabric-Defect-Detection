"""M2/M3 regression tests: geometry stats, fusion, coordinate round-trips.

The one bug class these exist to catch: a wrong tile->full inverse map produces
perfectly plausible-looking boxes and a quietly halved mAP, with no traceback
and no visible symptom until hours of training have been spent.

Run: pytest -q  (or python tests/test_pipeline.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdd.data import convert, stats, tiling  # noqa: E402
from fdd.data.dataset_builder import _tile_jobs  # noqa: E402
from fdd.data.labels import IMAGE_HEIGHT, IMAGE_WIDTH  # noqa: E402
from fdd.inference.fusion import iou_matrix, soft_nms, weighted_box_fusion  # noqa: E402
from fdd.inference.predictor import _to_full, drop_degenerate  # noqa: E402

T1 = ROOT / "data/raw/train1/Annotations/anno_train.json"
T2 = ROOT / "data/raw/train2/Annotations/anno_train.json"


def _records():
    return convert.build_dataset(T1, T2)


# ---------------------------------------------------------------------------
# geometry -- §1.6 must be reproducible, not trusted
# ---------------------------------------------------------------------------
def test_geometry_matches_the_master_prompt():
    summary = stats.summarise(_records())
    bad = {k: v for k, v in summary["reference_checks"].items() if not v["ok"]}
    assert not bad, f"measured geometry disagrees with the master prompt: {bad}"


def test_the_decisive_calculation():
    """640x640 must put the median small box below one stride-8 P3 cell."""
    summary = stats.summarise(_records())
    rows = {r["strategy"]: r for r in summary["resolution_table"]}
    assert not rows["640x640 letterbox"]["detectable_at_p3"], (
        "if this passes, the whole tiling rationale is void -- recheck the data"
    )
    assert rows["native tile (1000x1000 strip)"]["detectable_at_p3"]
    w, h = summary["geometry"]["median_small_box_wh"]
    assert 15 <= w <= 26 and 20 <= h <= 34, (w, h)


def test_class_imbalance_is_what_we_planned_for():
    per_class = stats.per_class_table([r for r in _records() if r.is_defect])
    assert per_class["_imbalance_ratio"] > 10, "M5 copy-paste step assumes a long tail"
    assert per_class[4]["boxes"] == 1996 and per_class[5]["boxes"] == 134


# ---------------------------------------------------------------------------
# tiling <-> full-image coordinate round trip
# ---------------------------------------------------------------------------
def test_strip_inverse_map_is_lossless():
    for t in tiling.tiles():
        box = np.array([[10.0, 20.0, 300.0, 400.0]])
        full = _to_full(box, t)
        back = full.copy()
        back[:, [0, 2]] -= t.x0
        back[:, [1, 3]] -= t.y0
        assert np.allclose(back, box), (t.index, full)


def test_global_inverse_map_is_lossless():
    gw, gh = tiling.GLOBAL_SIZE
    box = np.array([[0.0, 0.0, float(gw), float(gh)]])
    full = _to_full(box, None)
    assert abs(full[0, 2] - IMAGE_WIDTH) < 1e-6
    assert abs(full[0, 3] - IMAGE_HEIGHT) < 1e-6


def test_to_full_clips_to_image_bounds():
    t = tiling.tiles()[2]
    box = np.array([[900.0, 900.0, 1200.0, 1200.0]])   # runs off the right/bottom
    full = _to_full(box, t)
    assert full[0, 2] <= IMAGE_WIDTH and full[0, 3] <= IMAGE_HEIGHT


def test_clipping_a_fully_outside_box_produces_a_zero_height_line():
    """Regression: this is the shape of the bug, so pin the behaviour.

    A box predicted entirely below the image bottom has BOTH y edges clamped to
    1000, so ``_to_full`` returns a zero-height line rather than nothing. That
    is why ``drop_degenerate`` has to exist -- clipping alone cannot express
    "this detection is not on the image".
    """
    t = tiling.tiles()[1]
    box = np.array([[100.0, 1010.0, 300.0, 1080.0]])   # wholly below the image
    full = _to_full(box, t)
    assert full[0, 1] == full[0, 3] == IMAGE_HEIGHT, full
    assert full[0, 3] - full[0, 1] == 0.0


def test_drop_degenerate_removes_clipped_slivers():
    boxes = np.array([
        [100.0, 100.0, 200.0, 200.0],          # valid
        [2344.5, 1000.0, 2437.6, 1000.0],      # zero height (the real bug)
        [500.0, 500.0, 500.0, 900.0],          # zero width
        [10.0, 10.0, 10.4, 40.0],              # sub-pixel width
    ])
    scores = np.array([0.9, 0.0004, 0.0004, 0.02])
    labels = np.array([4, 18, 3, 7])

    b, s, l = drop_degenerate(boxes, scores, labels)
    assert len(b) == 1 and s[0] == 0.9 and l[0] == 4
    assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()


def test_drop_degenerate_handles_empty():
    b, s, l = drop_degenerate(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    assert len(b) == len(s) == len(l) == 0


def test_predict_array_returns_the_image_name_not_a_view_label():
    """Regression: the view loop must not shadow predict_array's `name` param.

    It did, so every prediction came back labelled "g" (the global view) instead
    of the file name. Downstream, `to_coco_detections` looks predictions up by
    file name -- so every detection was silently dropped and evaluation reported
    a clean, plausible-looking **0.0000 mAP with zero detections**. No error, no
    traceback; the two models under comparison simply agreed on nothing.
    """
    from fdd.inference.predictor import PredictorConfig, TiledPredictor

    class _StubBoxes:
        def __init__(self):
            self.xyxy = _T(np.array([[10.0, 10.0, 60.0, 60.0]]))
            self.conf = _T(np.array([0.9]))
            self.cls = _T(np.array([3]))

    class _T:                       # minimal stand-in for a torch tensor
        def __init__(self, a):
            self._a = a

        def cpu(self):
            return self

        def numpy(self):
            return self._a

    class _Res:
        boxes = _StubBoxes()

    class _StubModel:
        def predict(self, crops, **kw):
            return [_Res() for _ in crops]

    cfg = PredictorConfig(use_whole=False, use_strips=True, use_global=True,
                          edge_policy="keep", device="cpu", half=False)
    img = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    out = TiledPredictor(_StubModel(), cfg).predict_array(img, name="abc123.jpg")

    assert out["name"] == "abc123.jpg", (
        f"got {out['name']!r} -- the view label leaked into the result identity")
    assert len(out["boxes"]) > 0, "stub model returned boxes; none survived"


def test_submission_schema_rejects_a_degenerate_box():
    """The consequence the fix prevents: one sliver invalidates result.json."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mk", ROOT / "scripts" / "40_make_submission.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)

    good = [{"name": "a.jpg", "category": 1, "bbox": [1.0, 2.0, 5.0, 9.0], "score": 0.5}]
    bad = good + [{"name": "a.jpg", "category": 2,
                   "bbox": [2344.5, 1000.0, 2437.6, 1000.0], "score": 0.0004}]
    assert mk.validate(good, {"a.jpg"}) == []
    assert mk.validate(bad, {"a.jpg"}), "validator must reject a zero-height box"


# ---------------------------------------------------------------------------
# dataset builder label maths
# ---------------------------------------------------------------------------
def test_tile_labels_are_normalised_and_recoverable():
    """A box written into a strip label must map back to its original pixels."""
    rec = convert.ImageRecord("x.jpg", "train1", True, boxes=[
        convert.Box(800.0, 100.0, 900.0, 400.0, 4, "结头")
    ])
    jobs, orphans = _tile_jobs(rec, with_global=True)
    assert orphans == 0
    assert len(jobs) == 4                       # 3 strips + global

    strip1 = jobs[1]                            # x in [723, 1723)
    assert len(strip1["lines"]) == 1
    _, cx, cy, w, h = (float(v) for v in strip1["lines"][0].split())
    assert all(0.0 <= v <= 1.0 for v in (cx, cy, w, h))

    t = tiling.tiles()[1]
    x1 = (cx - w / 2) * tiling.TILE_W + t.x0
    x2 = (cx + w / 2) * tiling.TILE_W + t.x0
    assert abs(x1 - 800.0) < 0.5 and abs(x2 - 900.0) < 0.5


def test_no_real_box_is_orphaned_by_the_builder():
    total = orphans = 0
    for r in _records():
        if not r.is_defect:
            continue
        _, o = _tile_jobs(r, with_global=True)
        orphans += o
        total += len(r.boxes)
    assert total == convert.EXPECTED_BOXES
    assert orphans == 0, f"{orphans}/{total} boxes survive in no view"


def test_strips_alone_lose_nothing_but_truncate_the_ultra_wide_boxes():
    """The 0% discard rate is real -- and it is NOT the whole story (D3).

    A 2446 px box clipped to a 1000 px strip retains 1000/2446 = 40.9% of its
    area, just over the 40% keep rule, so it is kept as a *fragment*.  Nothing
    is discarded; ~10% of boxes are quietly mislabelled instead.  That is what
    the global branch exists to fix, and reading "orphan rate 0%" as "tiling is
    free" is the mistake this test blocks.
    """
    boxes = [(b.x1, b.y1, b.x2, b.y2) for r in _records() for b in r.boxes]
    s = tiling.tile_assignment_stats(boxes)

    assert s["orphan_boxes"] == 0
    assert s["discard_rate"] < 0.03                     # the M3 gate

    assert 0.05 < s["truncation_rate"] < 0.20, s["truncation_rate"]
    assert s["truncated_boxes"] + s["intact_boxes"] == s["n_boxes"]

    # every truncated box is intact in the global view, so nothing is lost
    orphans_with_global = sum(_tile_jobs(r, with_global=True)[1]
                              for r in _records() if r.is_defect)
    assert orphans_with_global == 0


def test_drop_truncated_policy_hands_wide_boxes_to_the_global_branch():
    """The alternative label policy must still orphan nothing."""
    wide = convert.ImageRecord("w.jpg", "train1", True, boxes=[
        convert.Box(0.0, 10.0, float(IMAGE_WIDTH), 900.0, 18, "稀密档")
    ])
    clip_jobs, _ = _tile_jobs(wide, with_global=True, strip_policy="clip")
    drop_jobs, drop_orphans = _tile_jobs(wide, with_global=True,
                                         strip_policy="drop_truncated")

    assert sum(len(j["lines"]) for j in clip_jobs[:3]) == 3   # in all 3 strips
    assert sum(len(j["lines"]) for j in drop_jobs[:3]) == 0   # in none of them
    assert len(drop_jobs[3]["lines"]) == 1                    # but in the global view
    assert drop_orphans == 0


# ---------------------------------------------------------------------------
# fusion
# ---------------------------------------------------------------------------
def test_iou_matrix_basics():
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    assert abs(iou_matrix(a, a)[0, 0] - 1.0) < 1e-9
    b = np.array([[100.0, 100.0, 110.0, 110.0]])
    assert iou_matrix(a, b)[0, 0] == 0.0


def test_wbf_merges_duplicate_views_of_one_defect():
    """Three strips see the same defect; WBF must emit one averaged box."""
    boxes = np.array([
        [100.0, 100.0, 200.0, 200.0],
        [104.0, 98.0, 196.0, 202.0],
        [102.0, 101.0, 199.0, 199.0],
    ])
    scores = np.array([0.9, 0.8, 0.7])
    labels = np.array([3, 3, 3])
    fb, fs, fl = weighted_box_fusion(boxes, scores, labels, iou_thr=0.55,
                                     n_views=4, conf_type="avg")
    assert len(fb) == 1 and fl[0] == 3
    assert abs(fs[0] - 0.8) < 1e-6
    assert np.all(np.abs(fb[0] - boxes.mean(0)) < 5.0)


def test_wbf_keeps_different_classes_apart():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    fb, _, fl = weighted_box_fusion(boxes, np.array([0.9, 0.8]), np.array([1, 2]))
    assert len(fb) == 2 and set(fl.tolist()) == {1, 2}


def test_wbf_down_weights_single_view_detections():
    """box_and_model: a box only one of four views saw is probably a seam artefact."""
    single = weighted_box_fusion(
        np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([0.8]), np.array([1]),
        n_views=4, conf_type="box_and_model")[1][0]
    quad = weighted_box_fusion(
        np.tile(np.array([[0.0, 0.0, 10.0, 10.0]]), (4, 1)),
        np.full(4, 0.8), np.ones(4, dtype=int),
        n_views=4, conf_type="box_and_model")[1][0]
    assert single < quad
    assert abs(single - 0.2) < 1e-9 and abs(quad - 0.8) < 1e-9


def test_box_and_model_penalty_scales_with_pass_count():
    """Regression: TTA doubles the prediction passes, so n_views must double.

    If n_views stays at the view count while twice as many passes run,
    min(cluster, n_views)/n_views saturates at 1.0 and a box seen by only half
    the passes keeps full confidence -- silently switching off the single-view
    penalty. Measured cost when this was wrong: TTA scored 0.4176 vs a 0.4455
    baseline, i.e. the "improvement" made things worse.
    """
    box = np.array([[0.0, 0.0, 10.0, 10.0]])
    four = np.tile(box, (4, 1))

    # A cluster of 4 out of 4 passes is unanimous -> no penalty.
    s_of_4 = weighted_box_fusion(four, np.full(4, 0.8), np.ones(4, dtype=int),
                                 n_views=4, conf_type="box_and_model")[1][0]
    # The same cluster of 4, when 8 passes ran, is only half the evidence.
    s_of_8 = weighted_box_fusion(four, np.full(4, 0.8), np.ones(4, dtype=int),
                                 n_views=8, conf_type="box_and_model")[1][0]

    assert abs(s_of_4 - 0.8) < 1e-9
    assert abs(s_of_8 - 0.4) < 1e-9
    assert s_of_8 < s_of_4, "penalty must scale with the number of passes"


def test_wbf_handles_empty_input():
    fb, fs, fl = weighted_box_fusion(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    assert len(fb) == len(fs) == len(fl) == 0


def test_wbf_output_is_score_sorted():
    boxes = np.array([[0.0, 0.0, 5.0, 5.0], [50.0, 50.0, 60.0, 60.0],
                      [200.0, 200.0, 210.0, 210.0]])
    _, fs, _ = weighted_box_fusion(boxes, np.array([0.3, 0.9, 0.6]),
                                   np.array([1, 1, 1]))
    assert list(fs) == sorted(fs, reverse=True)


def test_soft_nms_decays_rather_than_deletes():
    """Overlapping same-class defects are real here (a run of knots)."""
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
    _, s, _ = soft_nms(boxes, np.array([0.9, 0.8]), np.array([4, 4]),
                       score_thr=0.001)
    assert len(s) == 2, "hard deletion would drop the second knot"
    assert s[1] < 0.8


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
