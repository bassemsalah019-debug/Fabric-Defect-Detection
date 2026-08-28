"""Streamlit demo for the fabric defect detector.

    streamlit run src/fdd/serve/app_streamlit.py

Shows the two things a still image cannot: **where** the strip boundaries fall
relative to the detections, and what the model does at different confidence
thresholds.  Both matter because the seam-handling rule (OBSTACLES.md O7) is the
project's main contribution and is invisible in a plain box overlay.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from fdd.data.labels import CATEGORY_NAMES_EN, IMAGE_HEIGHT, IMAGE_WIDTH  # noqa: E402
from fdd.data.tiling import tiles  # noqa: E402
from fdd.inference.predictor import PredictorConfig, TiledPredictor  # noqa: E402
from fdd.utils import viz  # noqa: E402

WEIGHTS = ROOT / "artifacts/runs/e01_tiled1000/weights/best.pt"

st.set_page_config(page_title="Fabric Defect Detection", layout="wide")


@st.cache_resource
def load_model(path: str):
    from ultralytics import YOLO

    return YOLO(path)


st.title("Fabric Defect Detection")
st.caption(
    "Tiled native-resolution detector · 20 classes · YOLO11m · "
    "mAP@0.5 = 0.4992 on held-out fold 0"
)

with st.sidebar:
    st.header("Configuration")
    conf = st.slider("Confidence threshold", 0.01, 0.95, 0.25, 0.01)
    tta = st.checkbox(
        "hflip TTA", value=False,
        help="Higher aggregate mAP (+0.017) but 2x latency and LOWER "
             "large-object AP (0.4273 -> 0.4092). Off is the operating default.")
    edge_drop = st.checkbox(
        "Drop seam-truncated strips", value=True,
        help="A 1000px strip cannot represent a 2446px box, so it emits a "
             "stump that drags the fused result inward. Worth +0.036 mAP.")
    show_strips = st.checkbox("Show strip boundaries", value=True)
    st.divider()
    st.caption(f"weights: `{WEIGHTS.name}`")
    st.caption(f"expects {IMAGE_WIDTH}x{IMAGE_HEIGHT} images")

if not WEIGHTS.exists():
    st.error(f"No weights at {WEIGHTS}. Train first: "
             "`python scripts/10_train.py --exp m3`")
    st.stop()

uploaded = st.file_uploader("Upload a fabric image", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info(
        "Upload a 2446x1000 loom image. The tiling is calibrated for that "
        "geometry — other sizes are rejected rather than silently mis-mapped."
    )
    st.stop()

import cv2  # noqa: E402

arr = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
if arr is None:
    st.error("Could not decode that file.")
    st.stop()

h, w = arr.shape[:2]
if (w, h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
    st.error(f"Expected {IMAGE_WIDTH}x{IMAGE_HEIGHT}, got {w}x{h}. "
             "The strip offsets would land on meaningless coordinates.")
    st.stop()

model = load_model(str(WEIGHTS))
cfg = PredictorConfig(
    imgsz=1024, use_whole=False, use_strips=True, use_global=True,
    conf=conf, iou=0.65, max_det=300, device="0", half=True,
    fuse_iou=0.55, conf_type="box_and_model",
    edge_policy="drop" if edge_drop else "keep",
    tta_hflip=tta,
)

with st.spinner("Running 3 strips + global view…"):
    t0 = time.time()
    out = TiledPredictor(model, cfg).predict_array(arr, name=uploaded.name)
    secs = time.time() - t0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Detections", len(out["boxes"]))
c2.metric("Latency", f"{secs:.2f} s")
c3.metric("Views", 8 if tta else 4)
c4.metric("Classes found", len(set(out["categories"].tolist())))

canvas = viz.draw_boxes(arr, out["boxes"], out["categories"], out["scores"],
                        thickness=4, font_scale=1.1)
if show_strips:
    for t, col in zip(tiles(), [(0, 255, 255), (255, 0, 255), (0, 255, 0)]):
        cv2.rectangle(canvas, (t.x0 + 2, 2), (t.x1 - 2, IMAGE_HEIGHT - 2), col, 3)

st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB),
         caption=f"{uploaded.name} — {len(out['boxes'])} detections at conf ≥ {conf}",
         use_container_width=True)

if len(out["boxes"]):
    import pandas as pd

    df = pd.DataFrame({
        "category": out["categories"],
        "class": [CATEGORY_NAMES_EN[int(c) - 1] for c in out["categories"]],
        "score": np.round(out["scores"], 4),
        "x1": np.round(out["boxes"][:, 0], 1),
        "y1": np.round(out["boxes"][:, 1], 1),
        "x2": np.round(out["boxes"][:, 2], 1),
        "y2": np.round(out["boxes"][:, 3], 1),
        "width": np.round(out["boxes"][:, 2] - out["boxes"][:, 0], 1),
        "height": np.round(out["boxes"][:, 3] - out["boxes"][:, 1], 1),
    }).sort_values("score", ascending=False)
    st.dataframe(df, use_container_width=True, hide_index=True)

    wide = int((df["width"] > 1000).sum())
    if wide:
        st.info(f"{wide} detection(s) wider than a single 1000 px strip — these "
                "can only come from the global branch. That branch exists "
                "precisely for them.")
else:
    st.success(f"No defects detected above conf ≥ {conf}. "
               "Lower the threshold to inspect weaker candidates.")
