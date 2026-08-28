"""Streamlit Community Cloud entry point.

Cloud deployment differs from the local demo in one important way: the model is
**downloaded from Hugging Face at runtime** rather than committed to the repo.
A 40 MB ONNX graph in git would bloat every clone and sit near GitHub's file-size
warning threshold, while the same file is already published and versioned at
huggingface.co/hazemaaa/fabric-defect-detection.

Streamlit Cloud runs on CPU in a low-memory onnxruntime configuration, so four
views of 1024x1024 take roughly 20-40 s per image. The identical configuration
takes 0.11 s on an RTX 2000 Ada.
"""

from __future__ import annotations

import platform
import sys
import time
import traceback
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Fabric Defect Detection", layout="wide",
                   page_icon="🧵")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

HF_REPO = "hazemaaa/fabric-defect-detection"
HF_FILE = "model.onnx"


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "cv2", "onnxruntime", "pandas", "huggingface_hub",
                "streamlit"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as exc:  # noqa: BLE001
            out[mod] = f"MISSING ({type(exc).__name__})"
    return out


# Streamlit Cloud redacts exception text on the public page, which turns any
# failure into "an error occurred" with no way to act on it. Importing inside a
# guard and surfacing the traceback ourselves keeps the app diagnosable by
# whoever is looking at it, which matters more here than hiding internals.
try:
    import cv2
    import numpy as np

    from fdd.data.labels import CATEGORY_NAMES_EN, IMAGE_HEIGHT, IMAGE_WIDTH
    from fdd.data.tiling import tiles
    from fdd.inference.predictor import PredictorConfig, TiledPredictor
    from fdd.utils import viz
except Exception:  # noqa: BLE001
    st.error("Startup failed while importing dependencies.")
    st.caption("Environment as the container actually resolved it:")
    st.json(_versions())
    st.code(traceback.format_exc(), language="text")
    st.info(
        "Check the version table above: a package showing `MISSING` has no "
        "wheel for this interpreter. If `fdd.*` is what failed, the repo is "
        "incomplete — `src/fdd/` must contain `data/`, `inference/` and "
        "`utils/`, and an over-broad `.gitignore` pattern can silently exclude "
        "them without the commit ever failing."
    )
    st.stop()


@st.cache_resource(show_spinner="Downloading model from Hugging Face…")
def load_model():
    """Load the ONNX graph through the numpy backend.

    Deliberately NOT ultralytics: it declares opencv-python (the GUI build,
    which needs libGL.so.1) and pulls torch (~800 MB) even to run an ONNX file.
    On Streamlit Cloud that meant a renamed Debian package, a memory ceiling and
    Python 3.14 wheel risk, all at once. OnnxYOLO drives the same graph with
    numpy + onnxruntime and is verified to give identical mAP
    (tests/test_onnx_backend.py: 0.6164 vs 0.6165).
    """
    from huggingface_hub import hf_hub_download

    from fdd.inference.onnx_backend import OnnxYOLO

    path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
    # low_memory + max_batch=1 is what keeps this inside the container.
    # Measured peak RSS on the 4-view path at imgsz=1024:
    #     default     1,956 MB   1.9 s
    #     low_memory     163 MB   4.8 s
    # onnxruntime's CPU arena allocator grows and never releases, so the
    # default configuration approaches the ~2.7 GB ceiling once Streamlit and
    # pandas are also resident -- and an OOM kill is not a Python exception, so
    # it surfaces as the blank "Oh no" page with nothing to debug.
    # 12x the headroom for 2.5x the latency is the right trade here.
    return OnnxYOLO(path, low_memory=True, max_batch=1)


def load_model_or_report():
    """Load the model, surfacing the real failure instead of a redacted one."""
    try:
        return load_model()
    except Exception:  # noqa: BLE001
        st.error("Could not load the model.")
        st.json(_versions())
        st.code(traceback.format_exc(), language="text")
        st.info(
            f"The graph is fetched at runtime from `{HF_REPO}`. Check that the "
            "repo is public and that onnxruntime imported cleanly above."
        )
        st.stop()


st.title("🧵 Fabric Defect Detection")
st.markdown(
    "**Tiled native-resolution detector** · 20 defect classes · YOLO11m  \n"
    "**mAP@0.5 = 0.4992** on a held-out fold — versus **0.442** best published "
    "(Jin et al. 2025, *Appl. Sci.* 15:3228, same 20 classes)."
)

with st.expander("Why 640×640 fails on this dataset — the core idea"):
    st.markdown(
        """
Every image is **2446 × 1000 px** and 25% of defects are smaller than 32² px.
The median *small* defect is **20 × 27 px**.

Letterboxing to 640 × 640 scales by 640/2446 = **0.262**, turning that defect
into **5.3 × 7.2 px** — smaller than one stride-8 grid cell. It cannot be
assigned a positive training sample, so it receives **no gradient at all**.
It is not hard to detect; it is outside the model's hypothesis space.

**The fix:** three full-height 1000 px strips at native resolution (the defect
stays 20 × 27 px) plus a global view at 1632 × 667 for defects wider than any
strip, fused with **Weighted Box Fusion**.

**Seam handling** — a 1000 px strip *cannot represent* a 2446 px box, so it
emits a truncated stump that drags the fused box inward. Suppressing strip
predictions that touch an interior seam is worth **+0.036 mAP** with no
retraining. Toggle it in the sidebar and watch AP_large change.

**Reading the scores.** They are *not* calibrated probabilities. Each detection
is weighted by how many of the four views saw it, which suppresses artefacts at
the strip seams and is worth a measured +0.079 mAP. But the three strips overlap
in only two narrow bands, so **no point in the image is visible to all four
views** — most of the width is seen by exactly two, and those detections are
already halved before they reach the threshold slider. **A score of 0.10 here is
a strong detection.** Start low and raise it.
        """
    )

with st.sidebar:
    st.header("Configuration")
    # Default 0.10, NOT 0.30. Scores here are not calibrated probabilities:
    # conf_type="box_and_model" scales a detection by how many of the 4 views
    # saw it, and because the strips only overlap in two narrow bands, no point
    # in the image is visible to all 4. Most of the width is seen by exactly 2
    # views, so a typical score is already halved before it reaches this slider.
    # A real defect measured 0.284 here while scoring 0.569 under plain
    # averaging — at the old 0.30 default it was silently hidden.
    conf = st.slider("Confidence threshold", 0.02, 0.80, 0.10, 0.02,
                     help="Scores are view-count weighted and therefore "
                          "compressed — 0.10 here is a strong detection.")
    edge_drop = st.checkbox("Drop seam-truncated strips", True,
                            help="+0.036 mAP — the project's main contribution.")
    use_strips = st.checkbox("Strip branch", True,
                             help="Native resolution — finds the small defects.")
    use_global = st.checkbox("Global branch", True,
                             help="Only view that can hold a >1000 px defect.")
    show_strips = st.checkbox("Show strip boundaries", True)
    st.divider()
    with st.expander("Environment"):
        st.json(_versions())
    st.caption("Cloud CPU, low-memory mode: ~20–40 s per image "
               "(0.11 s on an RTX 2000 Ada).")
    st.caption(f"Model: `{HF_REPO}`")

up = st.file_uploader("Upload a 2446 × 1000 fabric image",
                      type=["jpg", "jpeg", "png"])
if up is None:
    st.info(
        "Upload a loom image at **2446 × 1000**. Other sizes are rejected — the "
        "strip offsets are calibrated for this geometry and would otherwise land "
        "on meaningless coordinates.\n\n"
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
    device="cpu", half=False,
    fuse_iou=0.55, conf_type="box_and_model",
    edge_policy="drop" if edge_drop else "keep",
)

n_views = int(use_strips) * 3 + int(use_global)
with st.spinner(f"Running {n_views} views on CPU…"):
    t0 = time.time()
    out = TiledPredictor(load_model_or_report(), cfg).predict_array(arr, name=up.name)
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
    st.warning(
        f"Nothing above conf ≥ {conf:.2f}. Because scores are view-count "
        "weighted (see the explainer above), genuine defects often land between "
        "**0.05 and 0.30** — try dragging the threshold down before concluding "
        "the fabric is clean."
    )

st.divider()
st.caption(
    "Graduation project · supervised by **Dr. Tarek Ghonim** · "
    "Khaled Awad, Hazem Shokr, Hazem Mohamed, Bassem Salah, Hossam Elnagar"
)
