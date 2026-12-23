FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/narsa/.cache/huggingface \
    DATABASE_URL=sqlite:////state/narsa.db BACKUP_DIR=/state/backups
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 narsa \
    && install -d -o narsa -g narsa /state /app/backend/data /app/backend/models/voices
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements-docker.txt && pip check
USER narsa
RUN python -m piper_tts.download_voices fr_FR-siwis-medium ar_JO-kareem-medium --download-dir backend/models/voices
COPY backend/__init__.py backend/
COPY backend/app/rag/ingest_documents.py backend/app/rag/
COPY backend/data/documents backend/data/documents
RUN python -m backend.app.rag.ingest_documents
ENV HF_HUB_OFFLINE=1
COPY backend/ backend/
COPY frontend/web/ frontend/web/
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).close()"]
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
