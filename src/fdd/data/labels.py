"""Class taxonomy for the Tianchi Guangdong Round-1 cloth-flaw dataset.

The dataset ships 34 fine-grained Chinese defect names which the competition
README collapses into 20 category IDs (plus 0 = no defect, never emitted).

CRITICAL TRAP
-------------
The README's mapping table prints ``双维`` (dual-*dimension*).  The actual
annotation files contain ``双纬`` (dual-*weft*) -- 19 boxes across
train1+train2.  These are different Unicode characters.  A dict built by
transcribing the README raises KeyError or silently drops rows.  Both spellings
are included below.  The reference implementation
(chuliuT/Tianchi_Fabric_defects_detection, ``JsonToCoco.py``) hit and fixed the
same issue.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# 34 defect names -> 20 category IDs
# --------------------------------------------------------------------------
DEFECT_NAME_TO_LABEL: dict[str, int] = {
    "破洞": 1,
    "水渍": 2, "油渍": 2, "污渍": 2,
    "三丝": 3,
    "结头": 4,
    "花板跳": 5,
    "百脚": 6,
    "毛粒": 7,
    "粗经": 8,
    "松经": 9,
    "断经": 10,
    "吊经": 11,
    "粗维": 12,
    "纬缩": 13,
    "浆斑": 14,
    "整经结": 15,
    "星跳": 16, "跳花": 16,
    "断氨纶": 17,
    "稀密档": 18, "浪纹档": 18, "色差档": 18,
    "磨痕": 19, "轧痕": 19, "修痕": 19, "烧毛痕": 19,
    "死皱": 20, "云织": 20,
    "双纬": 20,   # <-- present in the DATA
    "双维": 20,   # <-- printed in the README; kept for safety
    "双经": 20, "跳纱": 20, "筘路": 20, "纬纱不良": 20,
}

NUM_CLASSES = 20  # detector classes, IDs 1..20 (0 = background / no defect)

# Reporting names, index i == category ID i+1
CATEGORY_NAMES_EN: list[str] = [
    "hole",               # 1  破洞
    "stain",              # 2  水渍/油渍/污渍
    "three-silk",         # 3  三丝
    "knot",               # 4  结头
    "flower-board-skip",  # 5  花板跳
    "hundred-feet",       # 6  百脚
    "hairball",           # 7  毛粒
    "coarse-warp",        # 8  粗经
    "loose-warp",         # 9  松经
    "broken-warp",        # 10 断经
    "hanging-warp",       # 11 吊经
    "coarse-weft",        # 12 粗维
    "weft-shrink",        # 13 纬缩
    "starch-spot",        # 14 浆斑
    "warping-knot",       # 15 整经结
    "star-skip",          # 16 星跳/跳花
    "broken-spandex",     # 17 断氨纶
    "density-band",       # 18 稀密档/浪纹档/色差档
    "abrasion-mark",      # 19 磨痕/轧痕/修痕/烧毛痕
    "misc-weave",         # 20 死皱/云织/双纬/双经/跳纱/筘路/纬纱不良
]
assert len(CATEGORY_NAMES_EN) == NUM_CLASSES

# Native image geometry -- constant for every image in this dataset.
IMAGE_WIDTH = 2446
IMAGE_HEIGHT = 1000


def to_label(defect_name: str) -> int:
    """Map a raw Chinese ``defect_name`` to its category ID (1..20)."""
    try:
        return DEFECT_NAME_TO_LABEL[defect_name]
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(
            f"Unmapped defect_name {defect_name!r} (U+"
            f"{' U+'.join(f'{ord(c):04X}' for c in defect_name)}). "
            "Add it to DEFECT_NAME_TO_LABEL -- do NOT drop the row."
        ) from exc


def category_name(label: int) -> str:
    """English reporting name for a category ID (1..20)."""
    if not 1 <= label <= NUM_CLASSES:
        raise ValueError(f"label must be in 1..{NUM_CLASSES}, got {label}")
    return CATEGORY_NAMES_EN[label - 1]


def to_yolo_index(label: int) -> int:
    """Category ID (1..20) -> 0-indexed class for Ultralytics."""
    return label - 1


def from_yolo_index(index: int) -> int:
    """0-indexed Ultralytics class -> category ID (1..20)."""
    return index + 1
