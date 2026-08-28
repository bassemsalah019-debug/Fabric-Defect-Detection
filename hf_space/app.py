"""Fabric Defect Detection — Hugging Face Space demo.

Runs the tiled native-resolution detector on CPU via ONNX Runtime.

Latency note: the free CPU tier runs 4 views of 1024x1024 per image, so expect
roughly 10-25 s per image. On the RTX 2000 Ada this configuration takes 0.11 s.
The demo is faithful to the real pipeline rather than a trimmed-down version.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from fdd.data.labels import CATEGORY_NAMES_EN, IMAGE_HEIGHT, IMAGE_WIDTH
from fdd.data.tiling import tiles
from fdd.inference.predictor import PredictorConfig, TiledPredictor
from fdd.utils import viz

MODEL = Path(__file__).parent / "model.onnx"

st.set_page_config(page_title="Fabric Defect Detection", layout="wide",
                   page_icon="🧵")


@st.cache_resource
def load_model():
    from ultralytics import YOLO
    return YOLO(str(MODEL), task="detect")


st.title("🧵 Fabric Defect Detection")
st.markdown(
    "**Tiled native-resolution detector** · 20 defect classes · YOLO11m  \n"
    "**mAP@0.5 = 0.4992** on a held-out fold — versus **0.442** best published "
    "(Jin et al. 2025, *Appl. Sci.* 15:3228, same 20 classes)."
)

with st.expander("How it works — and why 640×640 fails on this data"):
    st.markdown(
        """
Every image is **2446 × 1000 px** and 25% of defects are smaller than 32² px.
The median *small* defect is **20 × 27 px**.

Letterboxing to 640 × 640 scales by 640/2446 = **0.262**, turning that defect
into **5.3 × 7.2 px** — smaller than one stride-8 grid cell. It cannot be
assigned a positive training sample, so it receives **no gradient at all**.
It is not hard to detect; it is outside the model's hypothesis space.

**The fix:** cut the image into **3 full-height 1000 px strips** at native
resolution (the defect stays 20 × 27 px) plus a **global view** at 1632 × 667
for defects wider than any strip, then fuse with **Weighted Box Fusion**.

**Seam handling** — a 1000 px strip *cannot represent* a 2446 px box, so it
emits a truncated stump that drags the fused box inward. Suppressing strip
predictions that touch an interior seam is worth **+0.036 mAP** with no
retraining. Toggle it in the sidebar to see the effect.
        """
    )

with st.sidebar:
    st.header("Configuration")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.30, 0.05)
    edge_drop = st.checkbox("Drop seam-truncated strips", True,
                            help="+0.036 mAP. The project's main contribution.")
    use_global = st.checkbox("Global branch", True,
                            help="Only view that can hold a >1000 px defect.")
    use_strips = st.checkbox("Strip branch", True,
                            help="Native resolution — finds the small defects.")
    show_strips = st.checkbox("Show strip boundaries", True)
    st.divider()
    st.caption("Free CPU tier: ~10–25 s per image (0.11 s on an RTX 2000 Ada).")

if not MODEL.exists():
    st.error("model.onnx missing from the Space.")
    st.stop()

up = st.file_uploader("Upload a 2446 × 1000 fabric image",
                      type=["jpg", "jpeg", "png"])
if up is None:
    st.info(
        "Upload a loom image at **2446 × 1000**. Other sizes are rejected: the "
        "strip offsets are calibrated for this geometry and would otherwise "
        "land on meaningless coordinates.\n\n"
        "Images come from the Alibaba Tianchi *Guangdong Cloth Flaw Detection* "
        "dataset (Round 1)."
    )
    st.stop()

arr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
if arr is None:
    st.error("Could not decode that file.")
    st.stop()

h, w = arr.shape[:2]
if (w, h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
    st.error(f"Expected {IMAGE_WIDTH}×{IMAGE_HEIGHT}, got {w}×{h}.")
    st.stop()

if not (use_strips or use_global):
    st.error("Enable at least one branch.")
    st.stop()

cfg = PredictorConfig(
    imgsz=1024, use_whole=False, use_strips=use_strips, use_global=use_global,
    conf=0.05, iou=0.65, max_det=300,
    device="cpu", half=False,                     # free tier has no GPU
    fuse_iou=0.55, conf_type="box_and_model",
    edge_policy="drop" if edge_drop else "keep",
)

with st.spinner(f"Running {int(use_strips) * 3 + int(use_global)} views on CPU…"):
    t0 = time.time()
    out = TiledPredictor(load_model(), cfg).predict_array(arr, name=up.name)
    secs = time.time() - t0

keep = out["scores"] >= conf
boxes, scores, cats = out["boxes"][keep], out["scores"][keep], out["categories"][keep]

c1, c2, c3 = st.columns(3)
c1.metric("Detections", len(boxes))
c2.metric("Latency", f"{secs:.1f} s")
c3.metric("Classes found", len(set(cats.tolist())))

canvas = viz.draw_boxes(arr, boxes, cats, scores, thickness=4, font_scale=1.1)
if show_strips:
    for t, col in zip(tiles(), [(0, 255, 255), (255, 0, 255), (0, 255, 0)]):
        cv2.rectangle(canvas, (t.x0 + 2, 2), (t.x1 - 2, IMAGE_HEIGHT - 2), col, 3)

st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), use_container_width=True,
         caption=f"{up.name} — {len(boxes)} detections at conf ≥ {conf}")

if len(boxes):
    import pandas as pd
    df = pd.DataFrame({
        "class": [CATEGORY_NAMES_EN[int(c) - 1] for c in cats],
        "id": cats,
        "score": np.round(scores, 3),
        "width": np.round(boxes[:, 2] - boxes[:, 0], 1),
        "height": np.round(boxes[:, 3] - boxes[:, 1], 1),
    }).sort_values("score", ascending=False)
    st.dataframe(df, use_container_width=True, hide_index=True)

    wide = int((df["width"] > 1000).sum())
    if wide:
        st.info(f"{wide} detection(s) wider than one 1000 px strip — these can "
                "only come from the global branch.")
else:
    st.success(f"No defects above conf ≥ {conf}.")

st.divider()
st.caption(
    "Graduation project · supervised by **Dr. Tarek Ghonim** · "
    "Khaled Awad, Hazem Shokr, Hazem Mohamed, Bassem Salah, Hossam Elnagar"
)
