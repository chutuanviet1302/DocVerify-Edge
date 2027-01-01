# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# System libraries for OpenCV, pypdfium2, and PostgreSQL driver
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install \
      fastapi uvicorn[standard] pydantic pydantic-settings python-multipart \
      sqlalchemy psycopg2-binary opencv-python-headless numpy pillow pypdfium2 pyyaml \
      onnxruntime rapidocr-onnxruntime onnx rapidfuzz streamlit plotly pandas \
      mlflow psutil httpx reportlab \
      --extra-index-url https://download.pytorch.org/whl/cpu torch

COPY configs/ ./configs/
COPY src/ ./src/
COPY ui/ ./ui/
COPY scripts/ ./scripts/
COPY data/sample_receipts/ ./data/sample_receipts/
COPY data/eval_reports/ ./data/eval_reports/
COPY artifacts/models/spatial_kie.onnx ./artifacts/models/spatial_kie.onnx

RUN mkdir -p data/uploads artifacts/models mlruns

EXPOSE 8000 8501 5000 7860

CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
