# CrossVQA Phase 2 Container (FastAPI REST + Optional Mounted Gradio UI)
# Build from repository root:
#   docker build -f DEMO/deploy/Dockerfile -t crossvqa-demo:latest .
# For CUDA GPU builds:
#   docker build -f DEMO/deploy/Dockerfile --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 -t crossvqa-demo:cuda .

FROM python:3.12-slim

ARG TORCH_INDEX_URL=""

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    USE_TF=0 \
    TRANSFORMERS_NO_TF=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/data/hf_cache \
    CROSSVQA_MOUNT_GRADIO=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY DEMO/requirements.txt /app/DEMO/requirements.txt

RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        pip install --upgrade pip && \
        pip install torch --index-url "$TORCH_INDEX_URL" && \
        pip install -r /app/DEMO/requirements.txt; \
    else \
        pip install --upgrade pip && \
        pip install -r /app/DEMO/requirements.txt; \
    fi

# Copy DEMO app + static verified thesis benchmark assets (excludes .cache via .dockerignore or explicit paths)
COPY DEMO/app.py DEMO/serve_api.py DEMO/__init__.py /app/DEMO/
COPY DEMO/configs /app/DEMO/configs
COPY DEMO/core /app/DEMO/core
COPY DEMO/ui /app/DEMO/ui
COPY DEMO/api /app/DEMO/api
COPY DEMO/assets /app/DEMO/assets
COPY TRAIN/src/adapters.py /app/TRAIN/src/adapters.py
COPY CROSSVQA_RESULTS_TO_DATE.json /app/CROSSVQA_RESULTS_TO_DATE.json
COPY EVALUATION/ALT_THREE_SPLITS/figures/test /app/EVALUATION/ALT_THREE_SPLITS/figures/test

RUN mkdir -p /data/hf_cache /app/DEMO/.cache/checkpoints && \
    touch /app/TRAIN/__init__.py /app/TRAIN/src/__init__.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "DEMO.serve_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
