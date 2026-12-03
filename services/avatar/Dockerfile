FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# python3.10 (Ubuntu 22.04) is what MuseTalk's README recommends. build-essential/python3-dev: xtcocotools (a
# mmpose dependency) may have to be compiled. libgl1/libglib2.0-0: opencv-python (the mm* packages want the full one).
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-dev build-essential git curl \
       ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

# MuseTalk is not a pip package: clone the pinned commit and put it on PYTHONPATH.
# Keep MUSETALK_COMMIT in step with avatar_service/backend.py (it is also exported below and read from there).
ARG MUSETALK_COMMIT=c7513c27150a86d8c11222a5058940269fd06196
RUN git init -q /opt/MuseTalk \
    && cd /opt/MuseTalk \
    && git remote add origin https://github.com/TMElyralab/MuseTalk.git \
    && git fetch -q --depth 1 origin "${MUSETALK_COMMIT}" \
    && git checkout -q --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${MUSETALK_COMMIT}" \
    && rm -rf .git assets data

WORKDIR /app
COPY requirements.txt .
# chumpy (needed by mmpose) has a setup.py that imports pip internals: it only builds with --no-build-isolation
# against the system pip (22.0.2), and it only imports with numpy < 1.24 (pinned in requirements.txt).
RUN pip3 install wheel numpy==1.23.5 \
    && pip3 install --no-build-isolation chumpy==0.70 \
    && pip3 install -r requirements.txt \
    # S3FD face detector weights (musetalk/utils/face_detection): upstream downloads them with torch.hub at first
    # use, which would fail offline. Fetch here into the torch hub cache layout; the sha256 was computed from this URL.
    && mkdir -p /opt/torch/hub/checkpoints \
    && curl -fsSL -o /opt/torch/hub/checkpoints/s3fd-619a316812.pth \
       https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth \
    && echo "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543  /opt/torch/hub/checkpoints/s3fd-619a316812.pth" | sha256sum -c -
COPY avatar_service ./avatar_service
RUN mkdir -p /data/avatar/cache && chown -R app:app /data/avatar

USER app
ENV PORT=9004 AVATAR_BACKEND=musetalk \
    AVATAR_REFERENCE=/data/avatar/reference.mp4 AVATAR_CACHE_DIR=/data/avatar/cache \
    AVATAR_MAX_SECONDS=10 AVATAR_WIDTH=1280 AVATAR_HEIGHT=720 \
    AVATAR_MODELS_DIR=/models/avatar/musetalk AVATAR_MUSETALK_DIR=/opt/MuseTalk AVATAR_WORKDIR=/tmp/musetalk-work \
    MUSETALK_COMMIT=${MUSETALK_COMMIT} PYTHONPATH=/opt/MuseTalk \
    TORCH_HOME=/opt/torch \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba-cache
EXPOSE 9004
# healthz answers at once (ready=false while the reference is prepared, which takes minutes the first time).
HEALTHCHECK --interval=10s --timeout=3s --start-period=180s --retries=6 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9004/healthz', timeout=2)" || exit 1
CMD ["python3", "-m", "avatar_service"]
