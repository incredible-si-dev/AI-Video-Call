FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# espeak-ng: Kokoro's G2P falls back to it for out-of-dictionary words.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip espeak-ng curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app
COPY requirements.txt .
RUN pip3 install -r requirements.txt \
    # misaki downloads this spaCy model on first use, which would fail offline at run time.
    && python3 -m spacy download en_core_web_sm
COPY tts_service ./tts_service

USER app
ENV TTS_KOKORO_DIR=/models/tts/kokoro TTS_KOKORO_VOICE=af_heart \
    TTS_PIPER_DIR=/models/tts/piper TTS_PIPER_VOICE=en_US-lessac-medium \
    TTS_ENGINES=kokoro,piper TTS_DEFAULT_ENGINE=kokoro TTS_DEVICE=cuda PORT=9002 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 9002
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=6 \
    CMD curl -fsS http://127.0.0.1:9002/healthz || exit 1
CMD ["python3", "-m", "tts_service"]
