FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    WMH_JOBS_DIR=/tmp/wmh_jobs \
    WMH_JOB_TTL_HOURS=24 \
    WMH_CHECKPOINT_PATH="" \
    WMH_DEVICE=auto \
    HD_BET_PARAMS_DIR=/root/.hd-bet

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt ./

# Slim image: CPU-only PyTorch + the web runtime only (no Streamlit / pandas / plotly, see requirements-dev.txt).
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-api.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY api/ ./api/
COPY frontend/ ./frontend/
COPY README.md ./

RUN mkdir -p /app/checkpoints /tmp/wmh_jobs /tmp/matplotlib /root/.hd-bet

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
