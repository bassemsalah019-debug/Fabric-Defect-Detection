"""Native-resolution tiling for 2446x1000 fabric images.

Design derived from measured box geometry, not guessed
------------------------------------------------------
* median *small* box is 20 x 27 px.  At a 640x640 letterbox (scale 0.262) that
  becomes 5.3 x 7.2 px -- smaller than one stride-8 P3 grid cell, i.e.
  mathematically undetectable.  At native scale it stays 20 x 27 px.
* 11.8% of boxes are taller than 900 px  -> tiles must span the FULL height.
* 9.6% of boxes are wider than 1024 px   -> some boxes cannot fit in any tile,
  so a downscaled GLOBAL view runs alongside the tiles and the two are fused.

Scheme: 3 full-height strips of 1000x1000 at x = 0, 723, 1446 (277 px overlap)
plus one global view at 1632x667 (keep-ratio).
"""

from __future__ import annotations

from dataclasses import dataclass

from .labels import IMAGE_HEIGHT, IMAGE_WIDTH

TILE_W = 1000
TILE_H = IMAGE_HEIGHT           # full height -- never cut vertically
TILE_XS = (0, 723, 1446)        # 277 px overlap; 1446 + 1000 = 2446 exactly
GLOBAL_SIZE = (1632, 667)       # keep-ratio downscale of the full image
MIN_VISIBLE_FRACTION = 0.40     # keep a clipped box only if >=40% area survives


@dataclass(frozen=True)
class Tile:
    index: int
    x0: int
    y0: int
    w: int = TILE_W
    h: int = TILE_H

    @property
    def x1(self) -> int:
        return self.x0 + self.w

    @property
    def y1(self) -> int:
        return self.y0 + self.h


def tiles(width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> list[Tile]:
    """The fixed strip layout.  Asserts the layout covers the image exactly."""
    if (width, height) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise ValueError(
            f"tiling is calibrated for {IMAGE_WIDTH}x{IMAGE_HEIGHT}, "
            f"got {width}x{height}"
        )
    out = [Tile(i, x, 0) for i, x in enumerate(TILE_XS)]
    assert out[0].x0 == 0 and out[-1].x1 == width, "strips must cover full width"
    return out


def clip_box(
    box: tuple[float, float, float, float],
    tile: Tile,
    min_fraction: float = MIN_VISIBLE_FRACTION,
) -> tuple[float, float, float, float] | None:
    """Clip an absolute-coord xyxy box into tile-local coords.

    Returns ``None`` when the surviving area falls below ``min_fraction`` of
    the original -- those boxes are dropped for this tile (the global view or a
    neighbouring overlapping strip is expected to carry them).
    """
    x1, y1, x2, y2 = box
    orig_area = (x2 - x1) * (y2 - y1)
    if orig_area <= 0:
        return None

    cx1, cy1 = max(x1, tile.x0), max(y1, tile.y0)
    cx2, cy2 = min(x2, tile.x1), min(y2, tile.y1)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    if ((cx2 - cx1) * (cy2 - cy1)) / orig_area < min_fraction:
        return None

    return (cx1 - tile.x0, cy1 - tile.y0, cx2 - tile.x0, cy2 - tile.y0)


def to_global(
    box: tuple[float, float, float, float], tile: Tile
) -> tuple[float, float, float, float]:
    """Inverse of :func:`clip_box`'s coordinate shift: tile-local -> full image."""
    x1, y1, x2, y2 = box
    return (x1 + tile.x0, y1 + tile.y0, x2 + tile.x0, y2 + tile.y0)


def scale_to_global(
    box: tuple[float, float, float, float],
    scaled_w: int = GLOBAL_SIZE[0],
    scaled_h: int = GLOBAL_SIZE[1],
) -> tuple[float, float, float, float]:
    """Map a box predicted on the downscaled global view back to full res."""
    sx = IMAGE_WIDTH / scaled_w
    sy = IMAGE_HEIGHT / scaled_h
    x1, y1, x2, y2 = box
    return (x1 * sx, y1 * sy, x2 * sx, y2 * sy)


def tile_assignment_stats(boxes: list[tuple[float, float, float, float]]) -> dict:
    """Diagnostics for the M3 gate.

    Three distinct outcomes, and conflating them is a trap:

    ``orphan_boxes``
        Survive in NO strip.  Measured on all 9,523 real boxes: **zero**.
    ``truncated_boxes``
        Survive somewhere, but *nowhere intact* -- every strip that keeps them
        keeps only a clipped fragment.  Measured: **993 (10.4%)**.  These are
        the ultra-wide defects: a 2446 px box clipped to a 1000 px strip retains
        1000/2446 = 40.9% of its area, which squeaks past the 40% keep rule.
        The strip label therefore claims a 1000 px defect where the truth is
        2446 px -- label noise, not data loss.  The global branch is the only
        view in which these boxes have their real extent, which is what makes
        it load-bearing rather than a nice-to-have.
    ``intact_boxes``
        Whole inside at least one strip.

    The M3 gate is on ``discard_rate`` (< 3%); ``truncation_rate`` is reported
    so the 0% discard figure cannot be read as "tiling is free".
    """
    layout = tiles()
    kept_by_tile = [0] * len(layout)
    orphans = truncated = intact = duplicated = 0

    for b in boxes:
        orig_area = (b[2] - b[0]) * (b[3] - b[1])
        hits = 0
        best_fraction = 0.0
        for t in layout:
            local = clip_box(b, t)
            if local is None:
                continue
            kept_by_tile[t.index] += 1
            hits += 1
            area = (local[2] - local[0]) * (local[3] - local[1])
            best_fraction = max(best_fraction, area / orig_area if orig_area else 0.0)
        if hits == 0:
            orphans += 1
        else:
            if hits > 1:
                duplicated += 1
            if best_fraction < 0.999:
                truncated += 1
            else:
                intact += 1

    n = max(len(boxes), 1)
    return {
        "n_boxes": len(boxes),
        "kept_by_tile": kept_by_tile,
        "orphan_boxes": orphans,
        "discard_rate": orphans / n,
        "truncated_boxes": truncated,
        "truncation_rate": truncated / n,
        "intact_boxes": intact,
        "duplicated_across_tiles": duplicated,
        "duplication_rate": duplicated / n,
    }
