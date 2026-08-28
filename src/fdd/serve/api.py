"""FastAPI service exposing the tiled detector.

    uvicorn fdd.serve.api:app --host 0.0.0.0 --port 8000

Design notes
------------
* The model is loaded **once at startup**, not per request.  Loading YOLO11m
  costs ~2 s; doing it per request would dominate the ~110 ms of actual work.
* The default configuration is **m3b, not m3c**.  m3c scores higher on aggregate
  mAP but hflip TTA doubles latency (0.11 -> 0.22 s/image) *and* costs
  large-object accuracy (AP_L 0.4273 -> 0.4092).  A production line cares about
  throughput and about the large defects that ruin a whole bolt of cloth, so the
  operating default differs from the leaderboard default.  Override with
  ``?tta=true`` per request.
* Inputs are validated against the 2446x1000 geometry the tiling is calibrated
  for.  A wrong-sized image is rejected with 422 rather than silently producing
  garbage boxes, because the strip offsets would no longer correspond to
  anything real.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS = ROOT / "artifacts/runs/e01_tiled1000/weights/best.pt"

try:
    from fastapi import FastAPI, File, HTTPException, Query, UploadFile
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise SystemExit("FastAPI not installed: pip install -e '.[serve]'") from exc

from ..data.labels import CATEGORY_NAMES_EN, IMAGE_HEIGHT, IMAGE_WIDTH
from ..inference.predictor import PredictorConfig, TiledPredictor

app = FastAPI(
    title="Fabric Defect Detection",
    description="Tiled native-resolution detector for 20 fabric defect classes "
                "on 2446x1000 loom images.",
    version="1.0.0",
)

_state: dict = {"model": None, "predictor": None, "weights": None}


class Detection(BaseModel):
    category: int
    name: str
    bbox: list[float]        # xyxy, full-image coordinates
    score: float


class PredictResponse(BaseModel):
    filename: str
    n_detections: int
    detections: list[Detection]
    inference_seconds: float
    config: str


# The model-level floor must stay LOW even when the caller asks for a high
# threshold: WBF needs the weak candidates in order to form clusters at all, and
# `conf_type="box_and_model"` then scales a cluster's score by how many views saw
# it. Filtering at the model would therefore delete the very evidence that
# decides the final score. The caller's threshold is applied to the FUSED score
# instead -- otherwise `?conf=0.25` can return a detection scoring 0.076, which
# is what an earlier version of this endpoint did.
MODEL_CONF_FLOOR = 0.05


def _build(tta: bool) -> TiledPredictor:
    cfg = PredictorConfig(
        imgsz=1024, use_whole=False, use_strips=True, use_global=True,
        conf=MODEL_CONF_FLOOR,
        iou=0.65, max_det=300, device="0", half=True,
        fuse_iou=0.55, conf_type="box_and_model",
        edge_policy="drop",      # see OBSTACLES.md O7
        tta_hflip=tta,
    )
    return TiledPredictor(_state["model"], cfg)


@app.on_event("startup")
def _load() -> None:
    from ultralytics import YOLO

    weights = DEFAULT_WEIGHTS
    if not weights.exists():
        print(f"WARNING: no weights at {weights} — /predict will return 503")
        return
    t0 = time.time()
    _state["model"] = YOLO(str(weights))
    _state["weights"] = str(weights)
    _state["predictor"] = _build(tta=False)
    _state["predictor_tta"] = _build(tta=True)
    print(f"model loaded in {time.time() - t0:.1f}s from {weights}")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if _state["model"] is not None else "no_model",
        "weights": _state["weights"],
        "expected_image_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "classes": len(CATEGORY_NAMES_EN),
    }


@app.get("/classes")
def classes() -> dict:
    """Category id -> English name.  Ids are 1-based, matching the competition."""
    return {str(i + 1): n for i, n in enumerate(CATEGORY_NAMES_EN)}


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    tta: bool = Query(False, description="hflip TTA: +mAP, 2x latency, -AP_large"),
) -> PredictResponse:
    if _state["model"] is None:
        raise HTTPException(503, "model not loaded")

    import cv2

    raw = await file.read()
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise HTTPException(400, "could not decode image")

    h, w = arr.shape[:2]
    if (w, h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise HTTPException(
            422,
            f"expected {IMAGE_WIDTH}x{IMAGE_HEIGHT}, got {w}x{h}. The strip "
            "layout is calibrated for this geometry; other sizes would place "
            "the tile offsets on meaningless coordinates.")

    predictor: TiledPredictor = _state["predictor_tta" if tta else "predictor"]

    t0 = time.time()
    out = predictor.predict_array(arr, name=file.filename or "upload.jpg")
    secs = time.time() - t0

    # Threshold on the FUSED score, so `conf` means what the caller expects.
    dets = [
        Detection(category=int(c), name=CATEGORY_NAMES_EN[int(c) - 1],
                  bbox=[round(float(v), 2) for v in b], score=round(float(s), 4))
        for b, s, c in zip(out["boxes"], out["scores"], out["categories"])
        if float(s) >= conf
    ]
    return PredictResponse(
        filename=file.filename or "upload.jpg",
        n_detections=len(dets),
        detections=dets,
        inference_seconds=round(secs, 3),
        config="m3c (tiled + global + TTA)" if tta else "m3b (tiled + global)",
    )


@app.exception_handler(Exception)
async def _unhandled(request, exc):  # pragma: no cover
    return JSONResponse(status_code=500, content={"error": str(exc)})
