# CUDA 12 + cuDNN 9 runtime, which is what CTranslate2 4.x (faster-whisper 1.2) is built against.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app
COPY requirements.txt .
RUN pip3 install -r requirements.txt
COPY stt_service ./stt_service

USER app
ENV STT_MODEL_PATH=/models/stt/faster-whisper-large-v3-turbo \
    STT_DEVICE=cuda STT_COMPUTE_TYPE=float16 PORT=9001 \
    HF_HUB_OFFLINE=1
EXPOSE 9001
# Loading + warm-up takes a while; healthz is 503 until it is done.
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=6 \
    CMD curl -fsS http://127.0.0.1:9001/healthz || exit 1
CMD ["python3", "-m", "stt_service"]
