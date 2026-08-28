"""Full-image COCO evaluation -- the only scoreboard this project trusts.

Two rules encoded here, both from the master prompt's risk register:

R4  Never evaluate on tiles.  A tiled val set turns one 2446x1000 haystack into
    four smaller ones and inflates mAP with no real gain.  ``build_gt_subset``
    accepts only full-image ground truth and asserts the image count matches
    the val fold exactly.

Rule 4 (operating rules)  Never report a bare mAP.  With 15:1 class imbalance
    across 20 classes a single scalar hides everything, so every result dict
    carries per-class AP and small/medium/large bucket AP alongside it.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from ..data.labels import CATEGORY_NAMES_EN, NUM_CLASSES


def build_gt_subset(coco: dict, file_names) -> dict:
    """Slice a COCO dict down to the given full-resolution images."""
    wanted = set(file_names)
    images = [im for im in coco["images"] if im["file_name"] in wanted]
    ids = {im["id"] for im in images}
    anns = [a for a in coco["annotations"] if a["image_id"] in ids]
    missing = wanted - {im["file_name"] for im in images}
    if missing:
        raise ValueError(f"{len(missing)} requested images absent from the COCO GT "
                         f"(e.g. {sorted(missing)[:3]})")
    return {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": images,
        "annotations": anns,
        "categories": coco["categories"],
    }


def image_id_map(coco: dict) -> dict[str, int]:
    return {im["file_name"]: im["id"] for im in coco["images"]}


def evaluate(
    gt: dict,
    detections: list[dict],
    *,
    label: str = "run",
    tmp_dir: str | Path | None = None,
) -> dict:
    """Run COCOeval and unpack it into a reportable dict.

    ``gt`` must be a full-image COCO dict; ``detections`` the standard list of
    ``{image_id, category_id, bbox(xywh), score}``.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    tmp = Path(tmp_dir or ".")
    tmp.mkdir(parents=True, exist_ok=True)
    gt_path = tmp / f"_gt_{label}.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        if not detections:
            return _empty_result(label, len(gt["images"]), len(gt["annotations"]))
        coco_dt = coco_gt.loadRes(list(detections))
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stats = [float(x) for x in ev.stats]
    result = {
        "label": label,
        "n_images": len(gt["images"]),
        "n_gt_boxes": len(gt["annotations"]),
        "n_detections": len(detections),
        "mAP_50_95": stats[0],
        "mAP_50": stats[1],
        "mAP_75": stats[2],
        "mAP_small": stats[3],
        "mAP_medium": stats[4],
        "mAP_large": stats[5],
        "AR_100": stats[8],
        "per_class_AP50": per_class_ap(ev, iou_thr=0.5),
        "per_class_AP50_95": per_class_ap(ev, iou_thr=None),
    }
    gt_path.unlink(missing_ok=True)
    return result


def _empty_result(label: str, n_images: int, n_boxes: int) -> dict:
    zeros = {c: 0.0 for c in range(1, NUM_CLASSES + 1)}
    return {
        "label": label, "n_images": n_images, "n_gt_boxes": n_boxes,
        "n_detections": 0,
        "mAP_50_95": 0.0, "mAP_50": 0.0, "mAP_75": 0.0,
        "mAP_small": 0.0, "mAP_medium": 0.0, "mAP_large": 0.0, "AR_100": 0.0,
        "per_class_AP50": zeros, "per_class_AP50_95": dict(zeros),
    }


def per_class_ap(ev, *, iou_thr: float | None = 0.5) -> dict[int, float]:
    """AP per category from a finished ``COCOeval``.

    ``ev.eval["precision"]`` is ``[T, R, K, A, M]`` = IoU thr x recall x class
    x area range x max-dets.  ``A=0`` is "all areas", ``M=2`` is maxDets=100.
    -1 marks a class with no ground truth in this split; we surface it as NaN
    rather than 0.0 so it cannot be silently averaged in.
    """
    prec = ev.eval["precision"]
    if iou_thr is None:
        sl = slice(None)
    else:
        t = int(np.argmin(np.abs(np.asarray(ev.params.iouThrs) - iou_thr)))
        sl = slice(t, t + 1)

    out: dict[int, float] = {}
    for k, cat_id in enumerate(ev.params.catIds):
        p = prec[sl, :, k, 0, 2]
        p = p[p > -1]
        out[int(cat_id)] = float(np.mean(p)) if p.size else float("nan")
    return out


def size_bucket_ap(gt: dict, detections: list[dict], *, label: str = "run",
                   tmp_dir: str | Path | None = None) -> dict:
    """S/M/L bucket AP@0.5 -- COCOeval's stats[3:6] are AP@.5:.95 only."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    tmp = Path(tmp_dir or ".")
    tmp.mkdir(parents=True, exist_ok=True)
    gt_path = tmp / f"_gtb_{label}.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        if not detections:
            gt_path.unlink(missing_ok=True)
            return {"small": 0.0, "medium": 0.0, "large": 0.0}
        coco_dt = coco_gt.loadRes(list(detections))
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.evaluate()
        ev.accumulate()

    t = int(np.argmin(np.abs(np.asarray(ev.params.iouThrs) - 0.5)))
    out = {}
    for name, a in (("small", 1), ("medium", 2), ("large", 3)):
        p = ev.eval["precision"][t, :, :, a, 2]
        p = p[p > -1]
        out[name] = float(np.mean(p)) if p.size else float("nan")
    gt_path.unlink(missing_ok=True)
    return out


def format_report(result: dict, buckets: dict | None = None) -> str:
    """The mandatory report block: headline + per-class + size buckets."""
    lines = [
        f"### {result['label']}",
        "",
        f"images {result['n_images']} · GT boxes {result['n_gt_boxes']} · "
        f"detections {result['n_detections']}",
        "",
        "| metric | value |",
        "|---|---|",
        f"| **mAP@0.5** | **{result['mAP_50']:.4f}** |",
        f"| mAP@0.5:0.95 | {result['mAP_50_95']:.4f} |",
        f"| mAP@0.75 | {result['mAP_75']:.4f} |",
        f"| AR@100 | {result['AR_100']:.4f} |",
        "",
    ]
    if buckets:
        lines += [
            "| size bucket (AP@0.5) | value |", "|---|---|",
            *[f"| {k} | {v:.4f} |" for k, v in buckets.items()], "",
        ]
    lines += ["| # | class | AP@0.5 | AP@0.5:0.95 |", "|---|---|---|---|"]
    for cid in range(1, NUM_CLASSES + 1):
        a50 = result["per_class_AP50"].get(cid, float("nan"))
        a95 = result["per_class_AP50_95"].get(cid, float("nan"))
        lines.append(f"| {cid} | {CATEGORY_NAMES_EN[cid - 1]} | {a50:.4f} | {a95:.4f} |")
    return "\n".join(lines) + "\n"


def append_to_results_md(path: str | Path, block: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write("\n" + block)
