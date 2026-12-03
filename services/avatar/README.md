# avatar service

Lip-sync of a looped reference video of the owner's face to the bot's speech, with **MuseTalk 1.5**. Port 9004,
compose network only. aiohttp HTTP layer in `avatar_service/server.py`; reference preparation (shared by all
backends) in `avatar_service/reference.py`; model-specific code only in `avatar_service/backend.py`
(`MuseTalkBackend`, and `FakeBackend` for tests). The wire contract is `docs/protocol.md` section 4 and is
implemented as written.

The orchestrator keeps the looped video itself; this service sends back only the lip-synced face region of each
frame (the "box"), already blended with MuseTalk's face-parsing mask, for the orchestrator to paste in.

## API (summary, see protocol.md)

- `GET /healthz` - always 200: `{"status", "ready", "backend"}` (`"error"` is added when preparation failed).
- `GET /v1/reference` - 503 `{"ready": false, "progress": 0..1}` while preparing, then
  `{"version", "fps", "width", "height", "frames": N, "boxes": [[x1,y1,x2,y2] * N]}`.
- `GET /v1/reference/frames/{i}.jpg` - the untouched cycle frame `i` (404 outside `0..N-1`).
- `POST /v1/render?start_cycle=K&stream=S` - body int16 mono 16 kHz PCM, a non-zero multiple of 640 samples, at
  most 50 frames. 200 with `X-Frames`, `X-Reference-Version` and n concatenated RGB uint8 patches, patch j shaped
  as the box of cycle frame `(K+j) mod N`. 400 for a bad length, too many frames or bad parameters, 503 when
  not ready (checked first), 500 if the backend fails.

Choices where the contract is silent: `start_cycle` is any non-negative integer (taken mod N); `stream` defaults to
`default` and is at most 64 characters; the extra `error` field on `/healthz` and on the 503 bodies carries the
reason a preparation failed.

### Cycle, boxes, context

- Cycle: the base clip (M frames) forward, then reversed, so N = 2M; cycle frame `c` is base frame `c` if `c < M`
  else `2M-1-c`.
- Box of a frame: the area MuseTalk's blend touches, that is `get_image_prepare_material`'s `crop_box` (the face
  box grown by 1.5x, square) cut to the frame. It is computed once per base frame, so it is identical for every render
  of that frame and equals the box in `/v1/reference`.
- Left audio context: per `stream`, the service keeps the last 25 frames (1 s) of audio and the cycle index its
  last render ended at (mod N). A request whose `start_cycle` equals that index (mod N) gets the stored audio prepended
  as left context (its frames are computed as part of the audio feature window and dropped from the output); any
  other `start_cycle` starts without context. There is no right context: the tail is padded with zero features.
- One GPU job at a time (an `asyncio.Lock` around the render thread).

## Reference preparation

On start (in the background, `/healthz` answers at once) the service reads `AVATAR_REFERENCE`, takes at most
`AVATAR_MAX_SECONDS`, resamples to 25 fps (nearest source frame), letterboxes to `AVATAR_WIDTH` x `AVATAR_HEIGHT`
and round-trips each frame through JPEG; the decoded JPEG is the image everything is computed and blended on, so a
patch pasted onto the orchestrator's decoded frame matches. The backend then computes per-frame face boxes, VAE
latents and blend masks. The result is cached in `AVATAR_CACHE_DIR/<version>/`, `version` being the first 16 hex
characters of sha256(video sha256 + JSON of the settings that change the result: size, fps, seconds, JPEG quality,
cache format, backend signature including the MuseTalk commit and its margin/parsing settings). The directory is
written as `<version>.partial` and renamed, so a crash never leaves a half-written entry. `progress` goes
0 -> 1 while preparing. A cache entry that cannot be read is rebuilt.

If the video is missing, the service logs an error, keeps `/healthz` up with `ready: false` and does **not** load models or
retry: put the file in place and restart the container. Same for an unusable video (no face found, unreadable).

## MuseTalk integration

Upstream: `TMElyralab/MuseTalk` (MIT), pinned to commit **`c7513c27150a86d8c11222a5058940269fd06196`**
(`Dockerfile` `ARG MUSETALK_COMMIT`, read back by `backend.py` through the `MUSETALK_COMMIT` env var; keep both
in step). The v1.5 inference code was read at that commit: `scripts/realtime_inference.py`, `musetalk/utils/utils.py`,
`audio_processor.py`, `preprocessing.py`, `blending.py`, `face_parsing/`, `models/vae.py`, `models/unet.py`.

v1.5 settings: `unet` from `musetalkV15` (`unet.pth` + `musetalk.json`), `vae_type="sd-vae"`, fp16 for UNet, VAE,
positional encoding and Whisper, timestep 0, `bbox_shift` 0, `extra_margin` 10 below the chin box
(`AVATAR_EXTRA_MARGIN`), `parsing_mode="jaw"` (`AVATAR_PARSING_MODE`), cheek widths 90, audio padding 2 left / 2 right.

Relative paths: upstream opens `./models/...` (VAE, UNet, Whisper, DWPose, face parsing) and
`./musetalk/utils/dwpose/*.py` relative to the working directory, and `preprocessing.py` loads DWPose and S3FD at import
time. Without editing upstream, `MuseTalkBackend.load()` creates `AVATAR_WORKDIR` (default `/tmp/musetalk-work`,
writable) with two symlinks - `models` -> `AVATAR_MODELS_DIR` (`/models/avatar/musetalk`, which is exactly the layout
`deploy/models.lock` produces) and `musetalk` -> `/opt/MuseTalk/musetalk` - and `chdir`s there before the first MuseTalk
import. The clone itself is on `PYTHONPATH`. Hence all configured paths are made absolute at start.

Deviations from the upstream scripts (all deliberate):
- Audio features: `AudioProcessor.get_audio_feature` wants a WAV path (`librosa.load`). The PCM is converted to float
  (`/32768`) and fed to the same `feature_extractor` directly (one segment, as the rest is under 30 s), then
  `get_whisper_chunk(fps=25)` is used unchanged. 320 zero samples are appended first: `get_whisper_chunk` computes
  `floor(len/16000*25)` in floating point, which is 1 short for some whole multiples of 640 samples (29, 57, 58, ... frames).
  With the padding the chunk count is exactly `samples/640`, one chunk per output frame.
- `get_landmark_and_bbox` is called in chunks of 25 frames to report progress; a chunk with no face (upstream divides by
  the face count in a summary print) is treated as "no face". Frames without a detection reuse the nearest detected box
  (upstream would skip the frame and misalign the latent list).
- Latents, masks and boxes are computed for the M base frames only (the reversed half is identical).
- The blend is run by upstream's `get_image_blending`, but on the box-sized sub-image of the frame with coordinates
  translated, instead of on the whole 1280x720 frame (the result is the same; checked against upstream's function on
  random frames and boxes, including frame edges).
- `unet.model` gets `.eval()` (upstream leaves the freshly built module in train mode; dropout is 0 so it is a no-op).

S3FD weights: `musetalk/utils/face_detection` downloads `s3fd-619a316812.pth` via `torch.hub` on first use, which
cannot work offline. The Dockerfile downloads it at build time into `TORCH_HOME=/opt/torch/hub/checkpoints` and verifies
its sha256 (it is not in `deploy/models.lock`).

### Dependency versions

The README of MuseTalk at the pinned commit asks for Python 3.10, PyTorch 2.0.1 (cu118), `requirements.txt`, and
`mim install mmengine / "mmcv==2.0.1" / "mmdet==3.1.0" / "mmpose==1.1.0"`; the same pins are in `requirements.txt`
here (see the comments there). `numpy==1.23.5` is required by upstream and by `chumpy` (which fails to import with
numpy >= 1.24). TensorFlow, TensorBoard, Gradio, gdown, moviepy, ffmpeg-python, omegaconf and imageio from upstream's
`requirements.txt` are training / demo only and are not installed. The image is `nvidia/cuda:12.4.1-runtime-ubuntu22.04`
like the other services; the torch cu118 wheels bring their own CUDA libraries.

## Models layout (mounted read-only at /models)

```
/models/avatar/musetalk/musetalkV15/{unet.pth, musetalk.json}
/models/avatar/musetalk/sd-vae/{config.json, diffusion_pytorch_model.bin}
/models/avatar/musetalk/whisper/{config.json, pytorch_model.bin, preprocessor_config.json}
/models/avatar/musetalk/dwpose/dw-ll_ucoco_384.pth
/models/avatar/musetalk/face-parse-bisent/{79999_iter.pth, resnet18-5c106cde.pth}
/models/avatar/musetalk/syncnet/   (training only, not read)
```

## Environment

| Variable | Default |
|---|---|
| `AVATAR_BACKEND` | `musetalk` (`fake`: CPU test backend) |
| `AVATAR_REFERENCE` | `/data/avatar/reference.mp4` |
| `AVATAR_MAX_SECONDS` | `10` |
| `AVATAR_WIDTH` / `AVATAR_HEIGHT` | `1280` / `720` |
| `AVATAR_CACHE_DIR` | `/data/avatar/cache` (read-write; uid 10001) |
| `AVATAR_JPEG_QUALITY` | `90` |
| `AVATAR_MODELS_DIR` | `/models/avatar/musetalk` |
| `AVATAR_MUSETALK_DIR` | `/opt/MuseTalk` |
| `AVATAR_WORKDIR` | `/tmp/musetalk-work` |
| `AVATAR_EXTRA_MARGIN` / `AVATAR_PARSING_MODE` / `AVATAR_BATCH_SIZE` | `10` / `jaw` / `25` |
| `PORT` | `9004` |
| `LOG_LEVEL` | `INFO` (JSON logs on stdout) |

`AVATAR_BACKEND=fake` needs only aiohttp, numpy and opencv; the video is still read from `AVATAR_REFERENCE`.

## Not verified (no GPU or Docker was available when this was written)

Everything under "MuseTalk integration" was written from the upstream source and has never run. The pure-Python
parts that do not need torch were checked (blend equivalence, frame-count arithmetic, the whole HTTP/cache path with
the fake backend). Open points: that the pip resolution in `requirements.txt` succeeds and imports cleanly together
(torch 2.0.1 + mmcv 2.0.1 ops + mmpose 1.1.0 + numpy 1.23.5 + diffusers 0.30.2); the chumpy build workaround; a
real-time budget of 200 ms per 5-frame block (Whisper-tiny on a 30 s padded window, UNet, VAE decode, five blends);
the quality of `get_whisper_chunk` with zero-padded tail and 1 s left context; the DWPose checkpoint loading through
`mmengine`; GPU memory next to vLLM and the other services.

## Tests

```
cd services/avatar
python -m pytest -q
```

Needs `aiohttp`, `numpy`, `opencv-python` (or headless), `pytest`, `pytest-asyncio`. Tests use `FakeBackend` and a
small generated video; torch and MuseTalk are never imported.
