# GPU server deployment (milestone M1)

Docker Compose stack plus an idempotent setup script for one rented GPU VM. Everything
listens on the Tailscale address only; nothing is bound to a public interface.

| File | Purpose |
|---|---|
| `setup.sh` | One command on a fresh VM: prerequisites, Docker, NVIDIA toolkit, Tailscale, `.env`, models, images |
| `docker-compose.yml` | The stack: vLLM, SearXNG, STT, TTS, embeddings, orchestrator (+ optional avatar, debug relay) |
| `searxng/settings.yml` | SearXNG settings (JSON output on, limiter off, six engines) |
| `models.lock` | Model manifest: repo, pinned revision, target folder, include patterns, sha256 for plain files |
| `fetch_models.py` | The downloader `setup.sh` runs (resume, verify, completion markers) |
| `standin` | Control script: `up down status logs sync vram update` |
| `check_m1.sh` | M1 acceptance checks, run on the VM |

## 1. Provision the VM

Requirements: Ubuntu 22.04, root + SSH (a real VM or bare metal, not a container pod), one 48 GB NVIDIA
GPU (A6000, L40S, A40), about 100 GB of local disk, a persistent storage volume, and an NVIDIA
driver already installed (`nvidia-smi` must work; GPU cloud images such as Lambda Stack have it).
The pinned vLLM image is the CUDA 12.9 build and needs driver 575 or newer.

Example on Lambda Cloud:

1. Create a **persistent filesystem** in the same region as the instance (Storage -> Filesystems).
   Size it for the models: about 65 GB core, about 75 GB with the avatar, plus call data.
2. Launch a 1x A6000 or 1x L40S 48 GB instance, Ubuntu 22.04 image, attach the filesystem and your SSH key.
3. SSH in. Lambda mounts filesystems under `/lambda/nfs/<name>` (check with `df -h`); the stack expects
   `/data` by default. Either symlink it (`sudo ln -s /lambda/nfs/<name> /data`) or set `MODELS_DIR` and
   `DATA_DIR` in `.env` to folders on the volume. `setup.sh` warns when those paths are on the root disk.
   (Mount point and attach behaviour are from memory of the provider's docs: confirm on the instance.)
4. Clone the repository onto the instance (or onto the volume).

## 2. Tailscale

Create a reusable auth key in the Tailscale admin console (Settings -> Keys), ideally tagged and with
a short expiry, and put it in `.env` as `TAILSCALE_AUTHKEY=...`. `setup.sh` then joins the tailnet
as `TAILSCALE_HOSTNAME` (default `standin-gpu`) on its own. The key is passed to `tailscale up` through a
temporary file so it is not visible in the process list or the log. Blank it afterwards: the orchestrator
container receives the whole `.env`.

Without a key, `setup.sh` prints `sudo tailscale up --hostname=standin-gpu`, continues, and you
run that command (open the printed URL to approve the node) before `deploy/standin up`.

## 3. Run setup

```bash
git clone <repo> && cd AI_StandIn
sudo ./deploy/setup.sh              # everything; first run about 20-40 min (mostly the ~65 GB of models)
sudo ./deploy/setup.sh --dry-run    # show what would change, install nothing
deploy/standin up                   # start the stack (vLLM needs a few minutes to load)
deploy/check_m1.sh                  # M1 acceptance checks
```

| Flag | Effect |
|---|---|
| `--models-only` | Only what the downloader needs (apt prerequisites, directories, `.env`), then the model downloads. No Docker, toolkit, Tailscale or images. |
| `--skip-models` | Everything except the model downloads. |
| `--with-avatar` | Also fetch the MuseTalk 1.5 weights, build the avatar image and create `DATA_DIR/avatar` (writable by the containers). |
| `--dry-run` | Print the actions; nothing is installed, downloaded or written. |
| `--start` | Run `deploy/standin up` at the end. |
| `--help` | Usage. |

Each step checks before acting (apt packages, driver, Docker and the compose plugin, NVIDIA Container
Toolkit and the Docker runtime entry, Tailscale state, `.env`, directories, model completion markers,
images present at their pinned tag, a GPU smoke test inside a container). Re-runs skip what is done and
print elapsed time per step plus a summary table and the current VRAM. The log is appended to
`${DATA_DIR}/logs/setup.log`. An existing `.env` is never overwritten; only an empty or missing
`SEARXNG_SECRET` is filled in.

### Models

All downloads use the Hugging Face CLI, `hf download` (the current command; `huggingface-cli download` is
the older name), from a small venv at `${DATA_DIR}/venv-hf` with `huggingface_hub==2.5.0` pinned.
`hf download --local-dir` resumes interrupted files and skips complete ones. `fetch_models.py` then
verifies each repo against the Hub API (file sizes, and the LFS sha256 right after a download) and writes a
marker `.standin-<name>.json` in the target folder only on success. A later run with an unchanged entry
trusts the marker after a local size check, without network. Plain files (Silero, resnet18) are checked
against a sha256 in `models.lock`. To force a re-fetch, delete the marker.

| Target under `${MODELS_DIR}` | Source | Revision pinned |
|---|---|---|
| `llm/Qwen3-32B-AWQ` | `Qwen/Qwen3-32B-AWQ` | `0499c3ac` |
| `stt/faster-whisper-large-v3-turbo` | `dropbox-dash/faster-whisper-large-v3-turbo` (the renamed `mobiuslabsgmbh/...` repo that faster-whisper's own `large-v3-turbo` alias points to) | `0a363e91` |
| `tts/kokoro` | `hexgrad/Kokoro-82M` | `f3ff3571` |
| `tts/piper` | `rhasspy/piper-voices`, only `en/en_US/lessac/medium/*` | `670c4b32` |
| `embed/bge-m3` | `BAAI/bge-m3` (PyTorch weights, tokenizer, colbert/sparse heads; no onnx/) | `5617a9f6` |
| `vad/silero/silero_vad.onnx` | `snakers4/silero-vad` tag `v6.3`, `src/silero_vad/data/silero_vad.onnx`, sha256 `f6f4407b...` | tag + sha256 |
| `avatar/musetalk/...` (`--with-avatar`) | `TMElyralab/MuseTalk` (musetalkV15), `stabilityai/sd-vae-ft-mse`, `openai/whisper-tiny`, `yzd-v/DWPose`, `ByteDance/LatentSync` (syncnet), resnet18 from download.pytorch.org (sha256 pinned), face-parse-bisent from Google Drive | all HF repos pinned; face-parse-bisent has **no checksum yet** (TODO in `models.lock`) |

## 4. Using the stack

```bash
deploy/standin up | down | status | logs [service] | sync | vram | update
COMPOSE_PROFILES=avatar deploy/standin up     # with the MuseTalk avatar (needs the reference video, see below)
COMPOSE_PROFILES=debug  deploy/standin up     # also publish vLLM :8000 on the Tailscale IP
```

The scripts always pass `--env-file .env` and the right project directory. If you call `docker compose`
yourself: `docker compose --project-directory deploy --env-file .env -f deploy/docker-compose.yml ...`.

The orchestrator is published as `<tailscale-ip>:8080`; the Windows client and the browser test page use
that. `deploy/standin` reads `TAILSCALE_IP` from `.env` or asks `tailscale ip -4`.

Start-up order: vLLM first (healthcheck `start_period` 15 min), then STT/TTS/embeddings (so vLLM's memory
profiling is not disturbed by other VRAM allocations), then the orchestrator.

### Switching engines from `fake`

`config/bot.yaml` ships with every engine set to `fake`. For M1/M2 on the VM, switch them on.
The orchestrator's built-in endpoints already match the compose service names
(`http://vllm:8000`, `http://stt:9001`, `http://tts:9002`, `http://embed:9003`), so no
`endpoints:` block is needed:

```yaml
engines:
  vad: silero            # reads /models/vad/silero/silero_vad.onnx (mounted read-only)
  stt: faster-whisper
  llm: vllm              # llm.model defaults to qwen3-32b-awq = vLLM's --served-model-name
  tts: kokoro            # or piper
  avatar: musetalk       # needs COMPOSE_PROFILES=avatar; until the avatar is ready the call shows a still frame
  embedder: bge-m3       # changing the embedder rebuilds the knowledge index
```

### The avatar's reference video

Put a short clip of the face at `DATA_DIR/avatar/reference.mp4` (default `/data/standin/avatar/reference.mp4`).

- **What to film:** about 10 s, face forward and well lit, mouth closed or relaxed, little head movement, no hands near the face. Only the first 10 s are used (`AVATAR_MAX_SECONDS`).
- **How it loops:** it plays forward then backward, so there is no jump at the loop point.
- **First start:** the service prepares the video once (face boxes, latents, masks). This takes a few minutes, and the result is cached under `DATA_DIR/avatar/cache`. Until then, `/healthz` reports `ready: false` and calls show a still frame without lip-sync.
- **Changing the clip:** replace the file and restart the avatar container (`docker compose ... restart avatar`). The orchestrator picks up the new version by itself.

## 5. Stop/start cost-saving routine

The GPU bills while the instance exists. Models, call data and the downloader venv live on the persistent
volume, so a fresh instance only needs the quick re-run:

1. After the call, `deploy/standin down` is optional; just stop the instance. If the provider only
   supports terminating (Lambda On-Demand instances are, to my knowledge, terminated rather than
   stopped; verify), terminate it. The filesystem keeps everything under `MODELS_DIR`/`DATA_DIR`.
2. Before the next call: launch a new instance, attach the same filesystem, clone or pull the repo
   (keep the clone on the volume to skip this), then `sudo ./deploy/setup.sh && deploy/standin up`.
   Models are not downloaded again, so setup takes about 3-5 min (apt, Docker, Tailscale, image pulls and
   builds on the new root disk). If the root disk survives a stop, the re-run is close to a no-op.
3. vLLM then loads 20 GB of weights from the volume: allow a few more minutes before the first call.
   Wait for `deploy/standin status` to show everything healthy, or run `deploy/check_m1.sh`.

Optional, for providers that wipe the root disk: set `DOCKER_DATA_ROOT` (image store) and
`TAILSCALE_STATE_DIR` (node identity) to folders on the volume. This saves the image pulls and keeps the
same Tailscale node and address. Caveat, untested here: Docker's `overlay2` driver does not work on most
network filesystems; `setup.sh` reverts the change automatically if Docker does not come up with overlay2.
Tailscale state can live on any filesystem.

## 6. VRAM budget (48 GB card)

Targets; measured values go in the D7 test report (`deploy/standin vram`).

| Component | Budget |
|---|---|
| vLLM, Qwen3-32B AWQ, 16k context (`--gpu-memory-utilization 0.50`) | about 24 GB (weights about 19 GB + KV cache + graphs) |
| faster-whisper large-v3-turbo (STT) | about 2 GB |
| Kokoro (TTS; Piper runs on CPU) | about 1 GB |
| bge-m3 (embeddings) | about 2 GB |
| MuseTalk 1.5 (avatar, M3) | about 4-6 GB |
| CUDA contexts and fragmentation | about 3-4 GB |
| **Total** | about 36-41 GB of 48 GB, leaving 7-12 GB headroom |

`VLLM_GPU_MEMORY_UTILIZATION` in `.env` moves the LLM share (0.45 frees about 2.4 GB).

## 7. Pinned versions

| Item | Pin | Why |
|---|---|---|
| vLLM image | `vllm/vllm-openai:v0.32.0-cu129` | A stable release (newer v0.34.0 exists) built for CUDA 12.9, which runs on driver 575+; the default-CUDA tags of v0.32 and later are CUDA 13.0 builds that need driver 580+. v0.34 also changed `--gpu-memory-utilization` semantics and needs `huggingface_hub` 2.x inside the image; v0.32.0 still honours an explicit fraction, which this shared-GPU setup relies on. The `hermes` tool parser (the one used for Qwen3) and `awq_marlin` are present in this version's source. |
| SearXNG | `searxng/searxng:2026.12.1-21ec6283b` | Date-and-commit tag, no `latest`. |
| socat relay (debug profile) | `alpine/socat:1.8.0.3` | Only used with `COMPOSE_PROFILES=debug`. |
| orchestrator base | `python:3.11-slim` | As specified. |
| downloader | `huggingface_hub==2.5.0`, `PyYAML==6.0.4`, `gdown==6.5.2` | Current at writing. |

To change an image tag without editing files, set `VLLM_IMAGE_TAG`, `SEARXNG_IMAGE_TAG` or `SOCAT_IMAGE_TAG` in `.env`.

## 8. Troubleshooting

- `docker compose ... config` complains about `TAILSCALE_IP` or `SEARXNG_SECRET`: use `deploy/standin`, or run `setup.sh`.
- vLLM exits with a memory error on start: another process holds VRAM (`deploy/standin vram`), or lower
  `VLLM_GPU_MEMORY_UTILIZATION`.
- Orchestrator cannot write `/app/data`: the folder must be writable by uid 10001 (`setup.sh` does the chown).
- SearXNG returns no results: engines may be rate-limited from the VM's IP; `deploy/standin logs searxng`.
