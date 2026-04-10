# ── Stage 1: base image ───────────────────────────────────────────────────────
FROM python:3.11-slim AS base

# System dependencies for OpenCV, PIL, timm, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1-mesa-glx \
    libgomp1 \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: install Python dependencies ──────────────────────────────────────
FROM base AS deps

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Stage 3: final image ──────────────────────────────────────────────────────
FROM deps AS final

WORKDIR /app

# Copy project files
COPY config.py      ./config.py
COPY model.py       ./model.py
COPY dataset.py     ./dataset.py
COPY train.py       ./train.py
COPY evaluate.py    ./evaluate.py
COPY predict.py     ./predict.py
COPY api.py         ./api.py
COPY utils/         ./utils/

# Create output directories
RUN mkdir -p results/explanations checkpoints

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command: start the FastAPI server
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# ─────────────────────────────────────────────────────────────────────────────
# Build and run:
#
#   docker build -t retinal-oct .
#   docker run -p 8000:8000 \
#       -v $(pwd)/checkpoints:/app/checkpoints:ro \
#       -v $(pwd)/results:/app/results \
#       retinal-oct
#
# Test the API:
#   curl -X POST http://localhost:8000/predict \
#       -F "file=@/path/to/oct_image.jpg"
# ─────────────────────────────────────────────────────────────────────────────
