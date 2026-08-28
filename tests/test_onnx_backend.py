"""Parity test: the numpy ONNX backend vs Ultralytics on real images.

This backend reimplements letterboxing, YOLO output decoding and NMS. Any of
those can be subtly wrong in a way that still produces plausible boxes, so the
check is a full-pipeline mAP comparison, not a spot check on one image.

Skipped automatically when the ONNX export or the dataset is absent, so the
suite still runs on a machine without weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

WEIGHTS = ROOT / "artifacts/runs/e01_tiled1000/weights"
ONNX = WEIGHTS / "best.onnx"
PT = WEIGHTS / "best.pt"

from fdd.inference.onnx_backend import OnnxYOLO, letterbox, nms  # noqa: E402


# --------------------------------------------------------------------------
# unit-level: these need no model at all
# --------------------------------------------------------------------------
def test_letterbox_preserves_aspect_and_centres():
    img = np.zeros((1000, 2446, 3), np.uint8)
    out, r, px, py = letterbox(img, 1024)
    assert out.shape == (1024, 1024, 3)
    assert abs(r - 1024 / 2446) < 1e-6
    # width is the limiting side, so padding is vertical only
    assert px == 0 and py > 0
    # a point mapped forward then back must return to itself
    x, y = 1200.0, 500.0
    fx, fy = x * r + px, y * r + py
    assert abs((fx - px) / r - x) < 1e-6 and abs((fy - py) / r - y) < 1e-6


def test_letterbox_pads_grey_not_black():
    """114 is the value Ultralytics trains with; black shifts the border stats."""
    out, _, _, py = letterbox(np.full((500, 1000, 3), 200, np.uint8), 256)
    assert out[0, 0].tolist() == [114, 114, 114]
    assert py > 0


def test_nms_suppresses_overlap_keeps_distinct():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [500, 500, 510, 510]],
                     dtype=float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert len(keep) == 2 and keep[0] == 0 and 2 in keep


def test_nms_empty():
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5) == []


# --------------------------------------------------------------------------
# parity: needs the exported graph + the .pt + real images
# --------------------------------------------------------------------------
def _skip_reason():
    if not ONNX.exists():
        return "no ONNX export"
    if not PT.exists():
        return "no .pt weights"
    if not any((ROOT / "data/raw").rglob("*.jpg")):
        return "no extracted images"
    return None


def test_onnx_backend_matches_ultralytics():
    reason = _skip_reason()
    if reason:
        print(f"  SKIP parity ({reason})")
        return

    import cv2
    from ultralytics import YOLO

    from fdd.eval import coco_eval
    from fdd.inference.predictor import (
        PredictorConfig, TiledPredictor, to_coco_detections,
    )
    from fdd.project import Project

    proj = Project(ROOT, ROOT.parent)
    state = proj.load()
    files = state.val_files(0)[:40]
    paths = [state.flat_index[f] for f in files]
    gt = coco_eval.build_gt_subset(state.coco(), files)
    id_of = coco_eval.image_id_map(gt)

    cfg = dict(imgsz=1024, use_whole=False, use_strips=True, use_global=True,
               conf=0.001, iou=0.65, max_det=300, half=False,
               fuse_iou=0.55, conf_type="box_and_model", edge_policy="drop")

    scores = {}
    for name, model in (("ultralytics", YOLO(str(ONNX), task="detect")),
                        ("numpy-onnx", OnnxYOLO(ONNX))):
        preds = TiledPredictor(
            model, PredictorConfig(device="cpu", **cfg)).predict_many(paths)
        dets = to_coco_detections(preds, id_of)
        r = coco_eval.evaluate(gt, dets, label=name, tmp_dir=proj.reports)
        scores[name] = (r["mAP_50"], len(dets))
        print(f"  {name:12s} mAP@0.5={r['mAP_50']:.4f}  detections={len(dets):,}")

    a, b = scores["ultralytics"][0], scores["numpy-onnx"][0]
    # Liveness before agreement -- two zeros are equal but prove nothing.
    assert scores["ultralytics"][1] > 0, "reference produced no detections"
    assert scores["numpy-onnx"][1] > 0, "numpy backend produced no detections"
    assert a > 0.2, f"reference mAP implausibly low ({a:.4f})"
    assert abs(a - b) < 0.02, f"parity failure: {a:.4f} vs {b:.4f}"
    print(f"  parity OK: delta {b - a:+.4f}")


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
