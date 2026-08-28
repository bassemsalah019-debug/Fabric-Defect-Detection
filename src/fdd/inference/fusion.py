"""Weighted Box Fusion and soft-NMS -- numpy only, no ``ensemble-boxes`` needed.

Why WBF and not NMS for tiled inference
---------------------------------------
31.5% of ground-truth boxes fall inside more than one strip (measured on all
9,523 boxes), so the same defect is predicted 2-3 times from different crops.
NMS *discards* the losers; WBF averages them, weighted by score.  For a defect
sitting near a strip seam each view sees a different fraction of it, so the
coordinate average is systematically closer to the truth than any single view.
chuliuT reports ~+1 mAP from soft-NMS alone on this dataset; WBF is the
stronger version of the same idea when the duplicates come from known-different
views rather than from jitter.

Reference: Solovyev, Wang & Gabruseva (2021), *Weighted boxes fusion*.
"""

from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two ``(N, 4)`` / ``(M, 4)`` xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.prod(np.clip(a[:, 2:] - a[:, :2], 0, None), axis=1)
    area_b = np.prod(np.clip(b[:, 2:] - b[:, :2], 0, None), axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def weighted_box_fusion(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    iou_thr: float = 0.55,
    score_thr: float = 0.0,
    n_views: int = 1,
    conf_type: str = "avg",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse overlapping same-class boxes into score-weighted averages.

    Parameters
    ----------
    boxes, scores, labels
        ``(N, 4)`` xyxy in **full-image** coordinates, ``(N,)``, ``(N,)``.
    iou_thr
        Cluster membership threshold.  0.55 per the master prompt.
    n_views
        Number of independent views a box could have come from (4 = three
        strips + global).  With ``conf_type="box_and_model"`` a cluster seen by
        only one view is down-weighted, which suppresses tile-edge phantoms.
    conf_type
        ``"avg"`` (mean of cluster scores), ``"max"``, or ``"box_and_model"``
        (mean, scaled by ``min(cluster_size, n_views) / n_views``).
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if len(boxes) == 0:
        return boxes, scores, labels

    keep = scores >= score_thr
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    if len(boxes) == 0:
        return boxes, scores, labels

    out_b, out_s, out_l = [], [], []
    for lab in np.unique(labels):
        m = labels == lab
        b, s = boxes[m], scores[m]
        order = np.argsort(-s)
        b, s = b[order], s[order]

        clusters: list[list[int]] = []
        fused: list[np.ndarray] = []          # running fused box per cluster
        for i in range(len(b)):
            if fused:
                ious = iou_matrix(b[i:i + 1], np.stack(fused))[0]
                j = int(np.argmax(ious))
                matched = ious[j] >= iou_thr
            else:
                matched = False
                j = -1
            if matched:
                clusters[j].append(i)
            else:
                clusters.append([i])
                fused.append(b[i].copy())
            # refresh the cluster's fused box (score-weighted centroid)
            k = j if matched else len(clusters) - 1
            idx = clusters[k]
            w = s[idx]
            fused[k] = (b[idx] * w[:, None]).sum(0) / max(w.sum(), 1e-9)

        for k, idx in enumerate(clusters):
            cs = s[idx]
            if conf_type == "max":
                conf = float(cs.max())
            elif conf_type == "box_and_model":
                conf = float(cs.mean()) * min(len(idx), n_views) / n_views
            else:
                conf = float(cs.mean())
            out_b.append(fused[k])
            out_s.append(conf)
            out_l.append(lab)

    if not out_b:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=labels.dtype)

    ob = np.stack(out_b)
    os_ = np.asarray(out_s, dtype=float)
    ol = np.asarray(out_l)
    order = np.argsort(-os_)
    return ob[order], os_[order], ol[order]


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    sigma: float = 0.5,
    score_thr: float = 0.001,
    method: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class soft-NMS (Bodla et al. 2017).

    Decays neighbours instead of deleting them.  On this dataset defects of the
    same class genuinely cluster (a run of knots along one weft line), so hard
    NMS deletes true positives; chuliuT logged ~+1 mAP switching to soft-NMS.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1).copy()
    labels = np.asarray(labels).reshape(-1)
    kb, ks, kl = [], [], []

    for lab in np.unique(labels):
        m = np.flatnonzero(labels == lab)
        b, s = boxes[m].copy(), scores[m].copy()
        while len(s):
            i = int(np.argmax(s))
            if s[i] < score_thr:
                break
            kb.append(b[i].copy())
            ks.append(float(s[i]))
            kl.append(lab)
            keep = np.arange(len(s)) != i
            b, s = b[keep], s[keep]
            if not len(s):
                break
            ious = iou_matrix(kb[-1][None, :], b)[0]
            if method == "linear":
                decay = np.where(ious > 0.5, 1.0 - ious, 1.0)
            else:
                decay = np.exp(-(ious ** 2) / sigma)
            s = s * decay
            alive = s >= score_thr
            b, s = b[alive], s[alive]

    if not kb:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=labels.dtype)
    ob, os_, ol = np.stack(kb), np.asarray(ks), np.asarray(kl)
    order = np.argsort(-os_)
    return ob[order], os_[order], ol[order]
