# Fabric Defect Detection — inference image.
#
# Ships the ONNX graph rather than the .pt checkpoint: the training stack
# (torch + ultralytics training deps) is ~2.5 GB and pins a CUDA build, while
# onnxruntime serves the same graph with a fraction of that and no coupling to
# the training environment. Measured parity on 150 val images:
#   PyTorch  mAP@0.5 = 0.5313
#   ONNX     mAP@0.5 = 0.5305   (delta 0.0008, i.e. FP16 noise)
#
# Note on speed: ONNX is NOT faster here (0.141 vs 0.114 s/img on this GPU).
# The reason to use it is deployment size and dependency isolation, not latency.

FROM python:3.10-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# opencv needs these even in headless builds
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so a code change does not invalidate the layer.
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --upgrade pip && pip install -e ".[serve]"

# The exported graph. Build with:
#   python -m fdd.serve.onnx_export
# before `docker build`, or mount artifacts/ at run time instead.
COPY artifacts/runs/e01_tiled1000/weights/best.onnx \
     /app/artifacts/runs/e01_tiled1000/weights/best.onnx

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', \
        timeout=4).status == 200 else 1)"

# One worker on purpose: the model is loaded per process and holds GPU memory,
# so N workers means N copies of the weights. Scale with replicas, not workers.
CMD ["uvicorn", "fdd.serve.api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1"]


# --- Streamlit demo variant -------------------------------------------------
# docker build --target demo -t fdd-demo .
FROM base AS demo
EXPOSE 8501
CMD ["streamlit", "run", "src/fdd/serve/app_streamlit.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true"]
