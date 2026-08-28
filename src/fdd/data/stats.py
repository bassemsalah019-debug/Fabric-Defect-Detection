"""Regenerates every geometry number quoted in CURSOR_MASTER_PROMPT §1.5/§1.6.

The master prompt states those numbers as measured ground truth.  This module
exists so the claim is *checkable* rather than trusted: run it and the pipeline
either reproduces the table or it is wrong.

The headline number -- median small box 20x27 px -- is what makes 640x640
letterboxing mathematically hopeless (20 * 640/2446 = 5.2 px, below one
stride-8 P3 cell).  Everything downstream follows from it.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .convert import Box, ImageRecord
from .labels import IMAGE_HEIGHT, IMAGE_WIDTH

# COCO's canonical area thresholds
SMALL_AREA = 32 ** 2
MEDIUM_AREA = 96 ** 2

# Values quoted in the master prompt, for the assertion table.
REFERENCE = {
    "median_width": 32.9,
    "median_height": 69.4,
    "median_aspect": 0.53,
    "frac_small": 0.250,
    "frac_medium": 0.385,
    "frac_large": 0.366,
    "frac_wider_than_1024": 0.096,
    "frac_taller_than_900": 0.118,
    "max_boxes_per_image": 37,
    "multi_class_images": 898,
}


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def box_geometry(boxes: list[Box]) -> dict:
    """Width/height/aspect percentiles, COCO size buckets, extreme fractions."""
    if not boxes:
        raise ValueError("no boxes")
    w = np.array([b.w for b in boxes], dtype=float)
    h = np.array([b.h for b in boxes], dtype=float)
    area = w * h
    ar = w / h

    small = int((area < SMALL_AREA).sum())
    medium = int(((area >= SMALL_AREA) & (area < MEDIUM_AREA)).sum())
    large = int((area >= MEDIUM_AREA).sum())
    n = len(boxes)

    # The decisive number: the typical SMALL object, which is what 640x640 kills.
    sm = area < SMALL_AREA
    median_small_wh = (float(np.median(w[sm])), float(np.median(h[sm]))) if sm.any() else (0.0, 0.0)

    return {
        "n_boxes": n,
        "width": {"min": float(w.min()), "p25": _pct(w, 25), "median": _pct(w, 50),
                  "p75": _pct(w, 75), "p95": _pct(w, 95), "max": float(w.max())},
        "height": {"min": float(h.min()), "p25": _pct(h, 25), "median": _pct(h, 50),
                   "p75": _pct(h, 75), "p95": _pct(h, 95), "max": float(h.max())},
        "aspect_w_over_h": {"p5": _pct(ar, 5), "p25": _pct(ar, 25), "median": _pct(ar, 50),
                            "p75": _pct(ar, 75), "p95": _pct(ar, 95)},
        "size_buckets": {"small": small, "medium": medium, "large": large},
        "size_fractions": {"small": small / n, "medium": medium / n, "large": large / n},
        "median_small_box_wh": median_small_wh,
        "frac_wider_than_1024": float((w > 1024).mean()),
        "frac_taller_than_900": float((h > 900).mean()),
        "frac_wider_than_tile": float((w > 1000).mean()),
    }


def resolution_table(median_small_wh: tuple[float, float]) -> list[dict]:
    """§1.7 -- what each input strategy does to the median small object.

    P3 (stride 8) is the finest head in a stock YOLO.  An object smaller than
    one P3 cell cannot be assigned a positive sample, so it is not merely hard
    to detect -- it is unreachable by the loss.
    """
    sw, sh = median_small_wh
    rows = []
    for name, scale in (
        ("640x640 letterbox", 640 / IMAGE_WIDTH),
        ("1024 long side", 1024 / IMAGE_WIDTH),
        ("1600 long side", 1600 / IMAGE_WIDTH),
        ("native tile (1000x1000 strip)", 1.0),
    ):
        w, h = sw * scale, sh * scale
        rows.append({
            "strategy": name,
            "scale": scale,
            "small_box_px": (w, h),
            "p3_cells": (w / 8.0, h / 8.0),          # stride-8 grid cells covered
            "p2_cells": (w / 4.0, h / 4.0),          # with the FD-YOLO P2 head
            "detectable_at_p3": w >= 8.0 and h >= 8.0,
        })
    return rows


def per_class_table(records: list[ImageRecord]) -> dict[int, dict]:
    """Boxes and images per category -- the imbalance evidence for M5 step 3."""
    box_counts: Counter[int] = Counter()
    img_counts: Counter[int] = Counter()
    for r in records:
        for b in r.boxes:
            box_counts[b.label] += 1
        for lab in r.labels:
            img_counts[lab] += 1
    out = {}
    for cid in sorted(box_counts):
        out[cid] = {"boxes": box_counts[cid], "images": img_counts[cid]}
    if box_counts:
        hi, lo = max(box_counts.values()), min(box_counts.values())
        out["_imbalance_ratio"] = round(hi / lo, 2)  # type: ignore[index]
    return out


def summarise(records: list[ImageRecord]) -> dict:
    """Everything §1.5 + §1.6 in one dict, plus a pass/fail against REFERENCE."""
    defect = [r for r in records if r.is_defect]
    boxes = [b for r in defect for b in r.boxes]
    geo = box_geometry(boxes)

    measured = {
        "median_width": geo["width"]["median"],
        "median_height": geo["height"]["median"],
        "median_aspect": geo["aspect_w_over_h"]["median"],
        "frac_small": geo["size_fractions"]["small"],
        "frac_medium": geo["size_fractions"]["medium"],
        "frac_large": geo["size_fractions"]["large"],
        "frac_wider_than_1024": geo["frac_wider_than_1024"],
        "frac_taller_than_900": geo["frac_taller_than_900"],
        "max_boxes_per_image": max(len(r.boxes) for r in defect),
        "multi_class_images": sum(1 for r in defect if len(r.labels) > 1),
    }
    checks = {
        k: {"measured": measured[k], "reference": REFERENCE[k],
            "ok": abs(measured[k] - REFERENCE[k]) <= (
                0.5 if isinstance(REFERENCE[k], int) else
                max(0.05 * abs(REFERENCE[k]), 0.002))}
        for k in REFERENCE
    }
    return {
        "geometry": geo,
        "resolution_table": resolution_table(geo["median_small_box_wh"]),
        "per_class": per_class_table(defect),
        "reference_checks": checks,
        "all_reference_checks_pass": all(c["ok"] for c in checks.values()),
        "image_size": (IMAGE_WIDTH, IMAGE_HEIGHT),
    }
