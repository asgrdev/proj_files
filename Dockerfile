
# ============================================================
# Base
# ============================================================

FROM python:3.13-slim

ENV UV_HTTP_TIMEOUT=300
ENV UV_HTTP_RETRIES=5
ENV UV_CONCURRENT_DOWNLOADS=4
# Pin UV version for reproducible builds
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/rag_ingestion/.venv/bin:${PATH}" \
    PYTHONPATH="/app/shared:/app/rag_ingestion" \
    PORT=8080 \
    WORKERS=1

WORKDIR /app/rag_ingestion


# ============================================================
# System Dependencies
# ============================================================

# RUN apt-get update \
#     && apt-get install -y --no-install-recommends \
#         ca-certificates \
#     && rm -rf /var/lib/apt/lists/*
#--++OCR---
# نسخهٔ fas از apt را حذف   تا تداخل نداشته باشد
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        tesseract-ocr \
        tesseract-ocr-eng \
        curl \
    && rm -rf /var/lib/apt/lists/*

# دانلود tessdata_best (fas + eng + osd)
RUN mkdir -p /opt/tessdata-best \
    && curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/fas.traineddata -o /opt/tessdata-best/fas.traineddata \
    && curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/eng.traineddata -o /opt/tessdata-best/eng.traineddata \
    && curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata/main/osd.traineddata -o /opt/tessdata-best/osd.traineddata

# مهم‌ترین خط: TESSDATA_PREFIX
ENV TESSDATA_PREFIX=/opt/tessdata-best

# Install Tesseract TSV output configuration in the custom tessdata directory.
RUN test -s /usr/share/tesseract-ocr/5/tessdata/configs/tsv \
    && install -D -m 0644 \
        /usr/share/tesseract-ocr/5/tessdata/configs/tsv \
        /opt/tessdata-best/configs/tsv \
    && test -r /opt/tessdata-best/configs/tsv


# ============================================================
# Layer 1: Shared Package
# ============================================================

COPY services/shared/rag_common /app/shared/rag_common


# ============================================================
# Layer 2: Python Dependencies
# ============================================================

#COPY services/rag_ingestion/pyproject.toml ./
COPY services/rag_ingestion/pyproject.toml services/rag_ingestion/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project


# ============================================================
# Layer 3: Application
# ============================================================

COPY services/rag_ingestion/app ./app

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen  --no-dev

 
# ============================================================
# Layer 4: Runtime Security & Writable Cache
# ============================================================

RUN groupadd --system appuser \
    && useradd --system \
        --gid appuser \
        --home-dir /home/appuser \
        --create-home \
        appuser \
    \
    # Keep application code and virtualenv root-owned
    && chown -R root:root /app/rag_ingestion /app/shared \
    && chmod -R a+rX /app/rag_ingestion /app/shared \
    && chmod -R go-w /app/rag_ingestion /app/shared \
    \
    # Create private writable directories for runtime cache
    && install -d \
        -o appuser \
        -g appuser \
        -m 0700 \
        /home/appuser \
        /home/appuser/.cache \
        /home/appuser/.cache/huggingface \
        /home/appuser/.cache/huggingface/hub

# ============================================================
# Runtime Cache Configuration
# ============================================================

ENV HOME=/home/appuser \
    XDG_CACHE_HOME=/home/appuser/.cache \
    HF_HOME=/home/appuser/.cache/huggingface \
    HF_HUB_CACHE=/home/appuser/.cache/huggingface/hub

# Allow the non-root worker to download/cache RapidOCR model files.
# Keep the virtualenv and application source read-only.
RUN RAPIDOCR_MODELS_DIR="$( \
    /app/rag_ingestion/.venv/bin/python -c \
    'import pathlib, rapidocr; print(pathlib.Path(rapidocr.__file__).resolve().parent / "models")' \
    )" \
    && mkdir -p "${RAPIDOCR_MODELS_DIR}" \
    && chown -R appuser:appuser "${RAPIDOCR_MODELS_DIR}" \
    && chmod 0755 "${RAPIDOCR_MODELS_DIR}"    

USER appuser


# ============================================================
# Runtime
# ============================================================

EXPOSE 8080

HEALTHCHECK \
    --interval=20s \
    --timeout=5s \
    --start-period=30s \
    --retries=5 \
    CMD python -c "import urllib.request, os; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8080'), timeout=4)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS}"]
