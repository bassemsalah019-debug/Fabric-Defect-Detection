# Hugging Face Space (docker SDK) running the Streamlit demo.
# HF routes traffic to port 7860 and runs the container as uid 1000.

FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# opencv needs these even in headless builds
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces run as a non-root user; matching it avoids permission errors when
# streamlit and ultralytics write their config/cache directories.
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user --upgrade pip && pip install --user -r requirements.txt

COPY --chown=user . .

# Ultralytics writes a settings file on first import; give it a writable home.
ENV YOLO_CONFIG_DIR=/home/user/.config/Ultralytics \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 7860

CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", "--server.address=0.0.0.0"]
