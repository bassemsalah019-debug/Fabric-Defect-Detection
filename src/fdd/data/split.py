"""Iterative multi-label stratified k-fold (Sechidis et al., 2011).

Why not ``sklearn.train_test_split(stratify=...)``?
  * 15.2% of defect images carry more than one distinct class, so there is no
    single label to stratify on.
  * The rarest class appears in only 122 images.  Naive splitting routinely
    leaves a fold with zero positives for it, which silently corrupts per-class
    AP and makes early-stopping decisions meaningless.

Implemented inline (numpy only) so the project has no dependency on
``iterative-stratification``.
"""

from __future__ import annotations

import numpy as np


def iterative_stratification(
    labels: list[set[int]],
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign each sample to a fold.

    Parameters
    ----------
    labels
        ``labels[i]`` is the set of class IDs present in sample *i*.  An empty
        set marks a negative/background sample (e.g. a defect-free image).
    n_splits
        Number of folds.
    seed
        RNG seed for deterministic tie-breaking.

    Returns
    -------
    ndarray of shape (n_samples,) with fold indices in ``0..n_splits-1``.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    folds = np.full(n, -1, dtype=int)

    classes = sorted({c for s in labels for c in s})
    cls_index = {c: i for i, c in enumerate(classes)}
    n_cls = len(classes)

    # desired[k]        -> remaining capacity of fold k
    # desired_c[k, j]   -> remaining capacity of fold k for class j
    desired = np.full(n_splits, n / n_splits, dtype=float)
    counts = np.zeros(n_cls, dtype=float)
    for s in labels:
        for c in s:
            counts[cls_index[c]] += 1
    desired_c = np.tile(counts / n_splits, (n_splits, 1))

    remaining = {i for i in range(n)}
    per_class_members: list[set[int]] = [set() for _ in range(n_cls)]
    for i, s in enumerate(labels):
        for c in s:
            per_class_members[cls_index[c]].add(i)

    negatives = [i for i, s in enumerate(labels) if not s]
    remaining -= set(negatives)

    while remaining:
        # pick the class with fewest remaining unassigned samples (>0)
        sizes = np.array([
            len(per_class_members[j] & remaining) for j in range(n_cls)
        ], dtype=float)
        sizes[sizes == 0] = np.inf
        if not np.isfinite(sizes).any():
            break
        j = int(np.argmin(sizes))

        for i in sorted(per_class_members[j] & remaining):
            col = desired_c[:, j]
            best = np.flatnonzero(col == col.max())
            if len(best) > 1:
                sub = desired[best]
                best = best[np.flatnonzero(sub == sub.max())]
            k = int(best[0]) if len(best) == 1 else int(rng.choice(best))

            folds[i] = k
            remaining.discard(i)
            desired[k] -= 1
            for c in labels[i]:
                desired_c[k, cls_index[c]] -= 1

    # distribute negatives to keep fold sizes balanced
    for i in negatives:
        k = int(np.argmax(desired))
        folds[i] = k
        desired[k] -= 1

    if (folds < 0).any():  # pragma: no cover - defensive
        leftovers = np.flatnonzero(folds < 0)
        for pos, i in enumerate(leftovers):
            folds[i] = pos % n_splits
    return folds


def fold_report(labels: list[set[int]], folds: np.ndarray, n_splits: int = 5) -> dict:
    """Per-fold sample counts and per-class positive-image counts."""
    classes = sorted({c for s in labels for c in s})
    report: dict = {"n_splits": n_splits, "folds": {}}
    for k in range(n_splits):
        idx = np.flatnonzero(folds == k)
        per_class = {c: 0 for c in classes}
        n_pos = 0
        for i in idx:
            if labels[i]:
                n_pos += 1
            for c in labels[i]:
                per_class[c] += 1
        report["folds"][k] = {
            "n_samples": int(len(idx)),
            "n_positive": n_pos,
            "n_background": int(len(idx)) - n_pos,
            "per_class_images": per_class,
        }
    report["min_class_images_any_fold"] = min(
        v for f in report["folds"].values() for v in f["per_class_images"].values()
    )
    report["all_classes_in_all_folds"] = report["min_class_images_any_fold"] > 0
    return report
