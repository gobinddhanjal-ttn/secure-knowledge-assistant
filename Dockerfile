FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    CHROMA_DIR=/data/chroma \
    AUDIT_LOG=/logs/audit.jsonl

WORKDIR /app

# CPU-only torch keeps the image small; if that index is unreachable the next step installs the default wheel.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    || echo "CPU torch wheel unavailable, falling back to the default wheel" ; \
    pip install -r requirements.txt

# Pre-download the embedding and reranker models. If the build has no network access this is not fatal:
# the models are then downloaded on first start into the HF cache.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')" \
    || echo "WARNING: model pre-download failed; models will download on first start"

COPY app ./app
COPY sample_docs ./sample_docs
COPY keys.json ./keys.json
COPY docker-entrypoint.sh ./docker-entrypoint.sh

RUN sed -i 's/\r$//' docker-entrypoint.sh && chmod +x docker-entrypoint.sh \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /data /logs /opt/hf \
    && chown -R app:app /data /logs /opt/hf /app

USER app
VOLUME ["/data", "/logs"]
EXPOSE 8000

# Builds the index on first start (when /data/chroma is empty), then runs the command.
ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]