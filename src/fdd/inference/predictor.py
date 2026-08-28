"""Full-image prediction from a tile-trained detector.

The model never sees a whole 2446x1000 image at native scale -- it sees three
1000x1000 strips and one 1632x667 global view.  This module runs all four,
maps every prediction back into full-image coordinates, and fuses them.

The inverse coordinate map is the part that silently breaks pipelines:
  * strip k  ->  add ``TILE_XS[k]`` to x  (``tiling.to_global``)
  * global   ->  multiply by 2446/1632 and 1000/667 (``tiling.scale_to_global``)
``tests/test_pipeline.py`` asserts the round trip is lossless, because a wrong
map produces plausible-looking boxes and a quietly halved mAP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..data.labels import IMAGE_HEIGHT, IMAGE_WIDTH, from_yolo_index
from ..data.tiling import GLOBAL_SIZE, scale_to_global, tiles
from .fusion import soft_nms, weighted_box_fusion


@dataclass
class PredictorConfig:
    imgsz: int = 1024
    conf: float = 0.001          # keep the tail: AP integrates over all recall
    iou: float = 0.65            # per-view NMS inside Ultralytics
    max_det: int = 300
    device: str = "0"
    half: bool = True
    use_global: bool = True
    use_strips: bool = True
    use_whole: bool = False      # M2 control: one letterboxed pass, no tiling
    fuse_iou: float = 0.55       # WBF cluster threshold (master prompt §3)
    conf_type: str = "box_and_model"
    final_soft_nms: bool = False
    tta_hflip: bool = False
    batch: int = 4
    per_class_thresholds: dict[int, float] = field(default_factory=dict)
    # Inference-time analogue of dataset_builder's strip_policy. See
    # drop_strip_truncated() -- costs nothing and needs no retraining.
    edge_policy: str = "keep"    # "keep" | "drop" | "downweight"
    edge_tol: float = 3.0        # px from an interior seam to count as truncated
    edge_weight: float = 0.5     # score multiplier when edge_policy="downweight"


WHOLE = "whole"          # sentinel: view is the full image, no coordinate change


def _views(img: np.ndarray, cfg: PredictorConfig) -> list[tuple[str, np.ndarray, object]]:
    """Cut one full image into the views the model was trained on.

    ``use_whole`` gives the M2 control its single letterboxed pass, so baseline
    and tiled runs share one inference + fusion + scoring path and the only
    difference between them is the thing actually under test.
    """
    import cv2

    out: list[tuple[str, np.ndarray, object]] = []
    if cfg.use_whole:
        out.append(("w", img, WHOLE))
    if cfg.use_strips:
        for t in tiles():
            out.append((f"s{t.index}", img[t.y0:t.y1, t.x0:t.x1], t))
    if cfg.use_global:
        out.append(("g", cv2.resize(img, GLOBAL_SIZE, interpolation=cv2.INTER_AREA), None))
    if not out:
        raise ValueError("no views enabled: set use_whole, use_strips or use_global")
    return out


def _to_full(boxes: np.ndarray, tile) -> np.ndarray:
    """Map view-local xyxy back to full-image coordinates."""
    if len(boxes) == 0:
        return boxes
    b = boxes.astype(float).copy()
    if tile is WHOLE:                                  # already full-image coords
        pass
    elif tile is None:                                 # global view
        sx, sy = IMAGE_WIDTH / GLOBAL_SIZE[0], IMAGE_HEIGHT / GLOBAL_SIZE[1]
        b[:, [0, 2]] *= sx
        b[:, [1, 3]] *= sy
    else:                                              # strip
        b[:, [0, 2]] += tile.x0
        b[:, [1, 3]] += tile.y0
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, IMAGE_WIDTH)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, IMAGE_HEIGHT)
    return b


# The smallest ground-truth box in this dataset is 6.7 x 8.5 px, so anything
# thinner than a pixel is not a defect -- it is a clipping artefact.
MIN_BOX_SIZE = 1.0


def interior_seams() -> dict[int, tuple[bool, bool]]:
    """Which edges of each strip are crop boundaries rather than image borders.

    Strip 0 spans x=[0,1000): its LEFT edge is the real image border, its RIGHT
    edge is a crop.  Strip 2 spans x=[1446,2446): the reverse.  Strip 1 is a
    crop on both sides.  A prediction touching a *crop* edge was cut off by the
    tiling; a prediction touching the *image* border genuinely ends there.
    """
    layout = tiles()
    out: dict[int, tuple[bool, bool]] = {}
    for t in layout:
        out[t.index] = (t.x0 > 0, t.x1 < IMAGE_WIDTH)   # (left is seam, right is seam)
    return out


def drop_strip_truncated(
    boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, tile,
    *, policy: str = "drop", tol: float = 3.0, weight: float = 0.5,
):
    """Suppress strip predictions that were cut off by the crop boundary.

    This is the inference-time twin of ``dataset_builder``'s
    ``strip_policy="drop_truncated"``, and it needs no retraining.

    Motivation, measured: fusing strips+global scores AP_large **0.4227**, which
    is *worse* than the global branch alone (**0.4403**).  Strips cannot see a
    box wider than 1000 px, so they emit a 1000 px-wide stump; WBF then averages
    that stump with the global branch's correct box and drags the fused
    coordinates inward.  The strips are not adding information about large
    objects -- they are subtracting it.

    Anything dropped here is not lost: the 277 px strip overlap means a genuine
    defect near a seam is seen whole by the neighbouring strip, and the global
    branch carries every ultra-wide box at full extent by construction.
    """
    if len(boxes) == 0 or tile is None or tile is WHOLE:
        return boxes, scores, labels

    left_is_seam, right_is_seam = interior_seams()[tile.index]
    touches = np.zeros(len(boxes), dtype=bool)
    if left_is_seam:
        touches |= boxes[:, 0] <= tile.x0 + tol
    if right_is_seam:
        touches |= boxes[:, 2] >= tile.x1 - tol

    if policy == "drop":
        keep = ~touches
        return boxes[keep], scores[keep], labels[keep]
    if policy == "downweight":
        s = scores.copy()
        s[touches] *= weight
        return boxes, s, labels
    return boxes, scores, labels


def drop_degenerate(
    boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
    *, min_size: float = MIN_BOX_SIZE,
):
    """Remove boxes that clipping collapsed to (near-)zero area.

    A detection predicted wholly outside the image -- e.g. y1, y2 both > 1000,
    which the model does emit at conf=0.001 near the bottom edge -- has *both*
    edges clamped to the same value by :func:`_to_full`, leaving a zero-height
    line rather than nothing at all.

    These must not survive: the competition submission schema requires
    ``y1 < y2`` strictly, so a single one of them invalidates the whole
    ``result.json``.  Measured on real predictions: 13 of 12,735 fused boxes
    (0.10%), every one of them touching an image edge and scoring below 0.001.
    """
    if len(boxes) == 0:
        return boxes, scores, labels
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    keep = (w >= min_size) & (h >= min_size)
    return boxes[keep], scores[keep], labels[keep]


class TiledPredictor:
    """Wraps an Ultralytics model with the strip+global view protocol."""

    def __init__(self, model, cfg: PredictorConfig | None = None):
        self.model = model
        self.cfg = cfg or PredictorConfig()

    # -- one image ---------------------------------------------------------
    def predict_image(self, image_path: str | Path) -> dict:
        """Predict on an image file on disk."""
        import cv2

        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(image_path)
        return self.predict_array(img, name=Path(image_path).name)

    def predict_array(self, img: np.ndarray, *, name: str = "array") -> dict:
        """Predict on an already-decoded BGR array.

        Split out from :meth:`predict_image` so the serving layer can work from
        an uploaded byte stream without staging a temporary file.
        """
        cfg = self.cfg
        if (img.shape[1], img.shape[0]) != (IMAGE_WIDTH, IMAGE_HEIGHT):
            raise ValueError(f"{name}: expected {IMAGE_WIDTH}x{IMAGE_HEIGHT}, "
                             f"got {img.shape[1]}x{img.shape[0]}")

        views = _views(img, cfg)
        crops = [v[1] for v in views]
        if cfg.tta_hflip:
            crops = crops + [c[:, ::-1].copy() for c in crops]

        results = self.model.predict(
            crops, imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou,
            max_det=cfg.max_det, device=cfg.device, half=cfg.half,
            verbose=False, batch=cfg.batch,
        )

        all_b, all_s, all_l = [], [], []
        for i, res in enumerate(results):
            flipped = i >= len(views)
            # NOT `name` -- that is this method's parameter (the image file
            # name) and shadowing it here silently replaced every prediction's
            # identity with a view label like "g", so downstream lookups by
            # file name matched nothing and dropped all detections.
            _view_name, crop, tile = views[i % len(views)]
            b = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            s = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros(0)
            c = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(0, int)
            if len(b) and flipped:
                w = crop.shape[1]
                b = b.copy()
                b[:, [0, 2]] = w - b[:, [2, 0]]

            fb = _to_full(b, tile)
            if cfg.edge_policy != "keep":
                # Applied in FULL-image coordinates, so the seam test compares
                # against tile.x0 / tile.x1 directly.
                fb, s, c = drop_strip_truncated(
                    fb, s, c, tile, policy=cfg.edge_policy,
                    tol=cfg.edge_tol, weight=cfg.edge_weight)
            all_b.append(fb)
            all_s.append(s)
            all_l.append(c)

        boxes = np.concatenate(all_b) if all_b else np.zeros((0, 4))
        scores = np.concatenate(all_s) if all_s else np.zeros(0)
        labels = np.concatenate(all_l) if all_l else np.zeros(0, int)

        # Before fusion: a zero-area box has undefined IoU with everything, so
        # it would seed its own junk cluster and survive into the output.
        boxes, scores, labels = drop_degenerate(boxes, scores, labels)

        # n_views must count PREDICTION PASSES, not view geometries. With
        # tta_hflip there are 2x as many passes, so passing len(views) lets
        # min(cluster, n_views)/n_views saturate at 1.0 for a box seen by only
        # half of them -- silently disabling the single-view penalty that is
        # worth +0.079 mAP (measured, postprocess_sweep.json conf_type row).
        n_passes = len(views) * (2 if cfg.tta_hflip else 1)
        boxes, scores, labels = weighted_box_fusion(
            boxes, scores, labels,
            iou_thr=cfg.fuse_iou, n_views=n_passes,
            conf_type=cfg.conf_type,
        )
        if cfg.final_soft_nms and len(boxes):
            boxes, scores, labels = soft_nms(boxes, scores, labels)

        # After fusion too: WBF averages coordinates, so a cluster could in
        # principle average down to nothing. Cheap, and this is the last point
        # before the boxes become a submission.
        boxes, scores, labels = drop_degenerate(boxes, scores, labels)

        if cfg.per_class_thresholds and len(boxes):
            thr = np.array([cfg.per_class_thresholds.get(from_yolo_index(int(c)), 0.0)
                            for c in labels])
            m = scores >= thr
            boxes, scores, labels = boxes[m], scores[m], labels[m]

        return {
            "name": name,
            "boxes": boxes,
            "scores": scores,
            "labels": labels,                                # 0-indexed YOLO
            "categories": np.array([from_yolo_index(int(c)) for c in labels], dtype=int),
        }

    # -- many images -------------------------------------------------------
    def predict_many(self, image_paths, progress=None) -> list[dict]:
        paths = list(image_paths)
        it = paths if progress is None else progress(paths)
        return [self.predict_image(p) for p in it]


def to_coco_detections(preds: list[dict], image_id_of: dict[str, int]) -> list[dict]:
    """COCO ``detections`` records for pycocotools (bbox = xywh)."""
    out = []
    for p in preds:
        img_id = image_id_of.get(p["name"])
        if img_id is None:
            continue
        for (x1, y1, x2, y2), s, c in zip(p["boxes"], p["scores"], p["categories"]):
            out.append({
                "image_id": int(img_id),
                "category_id": int(c),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(s),
            })
    return out


def to_submission_records(preds: list[dict], *, min_score: float = 0.001) -> list[dict]:
    """Competition ``result.json`` rows.  Defect-free images simply do not appear."""
    out = []
    for p in preds:
        for (x1, y1, x2, y2), s, c in zip(p["boxes"], p["scores"], p["categories"]):
            if s < min_score:
                continue
            out.append({
                "name": p["name"],
                "category": int(c),
                "bbox": [round(float(x1), 2), round(float(y1), 2),
                         round(float(x2), 2), round(float(y2), 2)],
                "score": float(s),
            })
    return out
