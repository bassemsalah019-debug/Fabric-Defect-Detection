"""Visual sanity checks.

These exist because a coordinate bug in a detection pipeline is invisible in
the metrics until hours of training have been wasted.  Drawing the boxes back
onto the pixels is the cheapest possible check that the annotations, the strip
layout and the inverse coordinate map all agree.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.labels import CATEGORY_NAMES_EN, IMAGE_HEIGHT, IMAGE_WIDTH
from ..data.tiling import GLOBAL_SIZE, TILE_XS, tiles

# 20 visually separable colours (tab20 order), RGB 0-255
_PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207), (174, 199, 232), (255, 187, 120),
    (152, 223, 138), (255, 152, 150), (197, 176, 213), (196, 156, 148),
    (247, 182, 210), (199, 199, 199), (219, 219, 141), (158, 218, 229),
]


def color_for(label: int) -> tuple[int, int, int]:
    return _PALETTE[(label - 1) % len(_PALETTE)]


def draw_boxes(
    img: np.ndarray,
    boxes,
    labels,
    scores=None,
    *,
    thickness: int = 3,
    font_scale: float = 0.9,
    bgr: bool = True,
) -> np.ndarray:
    """Draw xyxy boxes with category names.  ``img`` is modified on a copy."""
    import cv2

    out = img.copy()
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        c = color_for(int(lab))
        c = (c[2], c[1], c[0]) if bgr else c
        cv2.rectangle(out, (x1, y1), (x2, y2), c, thickness)
        name = CATEGORY_NAMES_EN[int(lab) - 1] if 1 <= int(lab) <= 20 else str(lab)
        text = f"{int(lab)}:{name}" + (f" {scores[i]:.2f}" if scores is not None else "")
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = max(y1, th + 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), c, -1)
        cv2.putText(out, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def overlay_grid(
    records,
    index: dict[str, Path],
    out_path: str | Path,
    *,
    n: int = 20,
    cols: int = 2,
    width: int = 900,
    seed: int = 42,
    prefer_diverse_classes: bool = True,
    jpeg_quality: int = 85,
) -> Path:
    """Annotated contact sheet -- the M1 deliverable that needs real pixels.

    Picks images spanning as many categories as possible so a mis-mapped class
    ID shows up as a visibly wrong label rather than hiding in the head classes.
    """
    import cv2

    defect = [r for r in records if r.is_defect and r.file_name in index]
    if not defect:
        raise ValueError("no defect images found in the index")

    rng = np.random.default_rng(seed)
    if prefer_diverse_classes:
        by_class: dict[int, list] = {}
        for r in defect:
            for lab in r.labels:
                by_class.setdefault(lab, []).append(r)
        chosen, used = [], set()
        for lab in sorted(by_class):                     # one per class first
            pool = [r for r in by_class[lab] if r.file_name not in used]
            if pool and len(chosen) < n:
                pick = pool[int(rng.integers(len(pool)))]
                chosen.append(pick)
                used.add(pick.file_name)
        while len(chosen) < n:                           # top up at random
            pick = defect[int(rng.integers(len(defect)))]
            if pick.file_name not in used:
                chosen.append(pick)
                used.add(pick.file_name)
    else:
        idx = rng.choice(len(defect), size=min(n, len(defect)), replace=False)
        chosen = [defect[i] for i in idx]

    scale = width / IMAGE_WIDTH
    cell_h = int(round(IMAGE_HEIGHT * scale))
    rows = (len(chosen) + cols - 1) // cols
    sheet = np.full((rows * cell_h, cols * width, 3), 30, dtype=np.uint8)

    for i, r in enumerate(chosen):
        im = cv2.imread(str(index[r.file_name]), cv2.IMREAD_COLOR)
        if im is None:
            continue
        drawn = draw_boxes(im, [(b.x1, b.y1, b.x2, b.y2) for b in r.boxes],
                           [b.label for b in r.boxes], thickness=6, font_scale=1.6)
        small = cv2.resize(drawn, (width, cell_h), interpolation=cv2.INTER_AREA)
        cv2.putText(small, r.file_name[:28], (6, cell_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rr, cc = divmod(i, cols)
        sheet[rr * cell_h:(rr + 1) * cell_h, cc * width:(cc + 1) * width] = small

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Fabric weave is high-frequency texture, so PNG barely compresses it -- a
    # 20-image contact sheet lands at ~24 MB and bloats the committed notebook
    # that embeds it. JPEG at q85 is visually identical for this purpose.
    cv2.imwrite(str(out), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    return out


def tiling_diagram(record, index: dict[str, Path], out_path: str | Path,
                   *, width: int = 1600) -> Path:
    """One image with the 3 strip boundaries and its boxes drawn on top.

    Makes the overlap regions -- where WBF has to do its job -- literal.
    """
    import cv2

    im = cv2.imread(str(index[record.file_name]), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(index[record.file_name])
    canvas = draw_boxes(im, [(b.x1, b.y1, b.x2, b.y2) for b in record.boxes],
                        [b.label for b in record.boxes], thickness=5, font_scale=1.4)

    shades = [(0, 255, 255), (255, 0, 255), (0, 255, 0)]
    for t, col in zip(tiles(), shades):
        cv2.rectangle(canvas, (t.x0 + 3, 3), (t.x1 - 3, IMAGE_HEIGHT - 3), col, 6)
        cv2.putText(canvas, f"strip {t.index}  x=[{t.x0},{t.x1})", (t.x0 + 16, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 4, cv2.LINE_AA)
    for x in (TILE_XS[1], TILE_XS[0] + 1000, TILE_XS[2], TILE_XS[1] + 1000):
        cv2.line(canvas, (x, 0), (x, IMAGE_HEIGHT), (255, 255, 255), 2)

    h = int(round(IMAGE_HEIGHT * width / IMAGE_WIDTH))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.resize(canvas, (width, h), interpolation=cv2.INTER_AREA))
    return out


def resolution_comparison(record, index: dict[str, Path], out_path: str | Path,
                          *, crop: int = 256) -> Path:
    """Side-by-side proof of §1.7: the same small defect at 640 vs native.

    Left  = crop taken after letterboxing the full image to 640x640.
    Right = the identical crop taken at native resolution.
    If the left panel is mush, no backbone or loss function will recover it.
    """
    import cv2

    im = cv2.imread(str(index[record.file_name]), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(index[record.file_name])

    smalls = sorted(record.boxes, key=lambda b: b.area)
    b = smalls[0]
    cx, cy = int((b.x1 + b.x2) / 2), int((b.y1 + b.y2) / 2)

    half = crop // 2
    x0 = max(0, min(cx - half, IMAGE_WIDTH - crop))
    y0 = max(0, min(cy - half, IMAGE_HEIGHT - crop))
    native = im[y0:y0 + crop, x0:x0 + crop].copy()

    s = 640 / IMAGE_WIDTH
    small_img = cv2.resize(im, (640, int(round(IMAGE_HEIGHT * s))),
                           interpolation=cv2.INTER_AREA)
    lx0 = int(round(x0 * s))
    ly0 = int(round(y0 * s))
    lcrop = int(round(crop * s))
    lo = small_img[ly0:ly0 + lcrop, lx0:lx0 + lcrop]
    lo = cv2.resize(lo, (crop, crop), interpolation=cv2.INTER_NEAREST)

    def annot(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (crop - 1, 26), (0, 0, 0), -1)
        cv2.putText(out, text, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return out

    panel = np.concatenate([
        annot(lo, f"640 letterbox: {b.w * s:.1f}x{b.h * s:.1f}px"),
        np.full((crop, 8, 3), 255, np.uint8),
        annot(native, f"native: {b.w:.0f}x{b.h:.0f}px"),
    ], axis=1)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), panel)
    return out


def global_view_size() -> tuple[int, int]:
    return GLOBAL_SIZE
