# Orchestrator image (CPU only). Build context: orchestrator/.
# Config (/app/config, read-only) and call data (/app/data) are mounted by compose;
# no secret is baked in. Secrets arrive as environment variables.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN groupadd --system --gid 10001 standin \
    && useradd --system --uid 10001 --gid standin --home-dir /app --shell /usr/sbin/nologin standin \
    && mkdir -p /app/config /app/data \
    && chown -R standin:standin /app

# Dependencies first (read from pyproject.toml) so source edits do not invalidate this layer.
COPY pyproject.toml /build/pyproject.toml
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('/build/pyproject.toml','rb'))['project']['dependencies']))" > /build/requirements.txt \
    && pip install -r /build/requirements.txt

# Then the package itself, installed into site-packages (it is not run from /app).
COPY standin /build/standin
RUN pip install --no-deps /build && rm -rf /build

WORKDIR /app
USER standin

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=6s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=5)"]

CMD ["python", "-m", "standin.server", "--config", "/app/config/bot.yaml", "--host", "0.0.0.0", "--port", "8080"]
