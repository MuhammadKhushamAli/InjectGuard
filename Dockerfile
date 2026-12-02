FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=10000 \
    INJECTGUARD_AUDIT_LOG=/var/data/audit.jsonl

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends gosu tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN --mount=type=cache,id=injectguard-pip-cache-v2,target=/root/.cache/pip \
    pip install --timeout=300 --retries=20 -r requirements.txt

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /home/app --create-home app \
    && install -d -o app -g app /var/data

COPY --chown=app:app src ./src
COPY --chown=app:app web ./web
COPY --chown=app:app docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod 755 /usr/local/bin/docker-entrypoint.sh

EXPOSE 10000

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["sh", "-c", "exec uvicorn web.server:app --host 0.0.0.0 --port ${PORT:-10000}"]
