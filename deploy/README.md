# GPU server deployment (milestone M1)

Docker Compose stack plus an idempotent setup script for one rented GPU VM. The Windows client
reaches the server on its **public IP**, and only two things are published there:

- **443/tcp:** Caddy (HTTPS), which proxies to the orchestrator. Every `/api/*` request needs the API token.
- **WebRTC UDP range** (default 50000-50100): the orchestrator's media sockets.

SSH (22/tcp, keys only) is the only other open port. The model services stay on the Docker network.
Topology, the VPN test plan and the TURN fallback are in [docs/network.md](../docs/network.md).

| File | Purpose |
|---|---|
| `setup.sh` | One command on a fresh VM: prerequisites, Docker, NVIDIA toolkit, firewall, key-only SSH, `.env` (token, public IP), models, images, Caddy's root CA |
| `docker-compose.yml` | The stack: Caddy, orchestrator, vLLM, SearXNG, STT, TTS, embeddings (+ optional avatar, debug relay) |
| `caddy/Caddyfile` | HTTPS front: certificate choice, reverse proxy to `orchestrator:8080`, timeouts, no access log |
| `searxng/settings.yml` | SearXNG settings (JSON output on, limiter off, six engines) |
| `models.lock` | Model manifest: repo, pinned revision, target folder, include patterns, sha256 for plain files |
| `fetch_models.py` | The downloader `setup.sh` runs (resume, verify, completion markers) |
| `standin` | Control script: `up down status logs sync vram bench token update` |
| `check_m1.sh` | M1 acceptance checks, run on the VM (services, HTTPS + token, exposure, SSH) |

## 1. Provision the VM

Requirements: Ubuntu 22.04, root + SSH (a real VM or bare metal, not a container pod), one 48 GB NVIDIA
GPU (A6000, L40S, A40), about 100 GB of local disk, a persistent storage volume, and an NVIDIA
driver already installed (`nvidia-smi` must work; GPU cloud images such as Lambda Stack have it).
The pinned vLLM image is the CUDA 12.9 build and needs driver 575 or newer.

Example on Lambda Cloud:

1. Create a **persistent filesystem** in the same region as the instance (Storage -> Filesystems).
   Size it for the models: about 65 GB core, about 75 GB with the avatar, plus call data.
2. Launch a 1x A6000 or 1x L40S 48 GB instance, Ubuntu 22.04 image, attach the filesystem and **your SSH
   key** (`setup.sh` turns password login off only when a key is installed).
3. **Provider firewall** (Lambda: the Firewall page of the dashboard): allow inbound **22/tcp, 443/tcp and
   50000-50100/udp** (or your `WEBRTC_PORT_MIN`-`WEBRTC_PORT_MAX`) and nothing else. This is the outer layer
   and it matters: Docker-published ports bypass the host's ufw (see section 2).
4. SSH in. Lambda mounts filesystems under `/lambda/nfs/<name>` (check with `df -h`); the stack expects
   `/data` by default. Either symlink it (`sudo ln -s /lambda/nfs/<name> /data`) or set `MODELS_DIR` and
   `DATA_DIR` in `.env` to folders on the volume. `setup.sh` warns when those paths are on the root disk.
   (Mount point and attach behaviour are from memory of the provider's docs: confirm on the instance.)
5. Clone the repository onto the instance (or onto the volume).
6. Optional: point a DNS name (A record) at the instance's public IP and set `STANDIN_DOMAIN` in `.env`
   for a publicly trusted certificate (section 2, TLS).

## 2. Network, firewall, TLS and the token

### Ports

| Port | Who listens | Reached from |
|---|---|---|
| 22/tcp | sshd (host), keys only | anywhere (the provider firewall may narrow it) |
| 443/tcp | Caddy (container) -> `orchestrator:8080` | the Windows client, the browser test page |
| 50000-50100/udp | orchestrator ICE sockets (container), published 1:1 | the Windows client (WebRTC media) |
| 8000/tcp on 127.0.0.1 | vLLM debug relay, only with `COMPOSE_PROFILES=debug` | an SSH tunnel: `ssh -L 8000:127.0.0.1:8000 <user>@<server>` |

vLLM, STT, TTS, embeddings, the avatar and SearXNG are not published at all; they are reachable on the
compose network only. `check_m1.sh` fails when anything else is published or listens publicly.

### Firewall: ufw and Docker

`setup.sh` configures ufw idempotently. It sets default deny incoming and allow outgoing. It allows
22/tcp (plus any other port sshd really listens on) **before** enabling, then 443/tcp and the UDP range.
Then it runs `ufw --force enable`, so the SSH session running the script is never cut. Rules it did not
add (an old UDP range, say) are left alone and reported.

**Docker bypasses ufw for published ports.** Docker publishes ports with its own NAT rules, and packets
pass through those before ufw's INPUT rules, so ufw never filters them. The defence here is:

1. The compose file publishes only 443/tcp and the UDP range, and `check_m1.sh` verifies it.
2. The provider's firewall allows only 22/tcp, 443/tcp and the UDP range.

Docker's `DOCKER-USER` chain (or the `ufw-docker` helper) could add a host-side filter. It was left out:
both sets of rules interact with Docker's own chains in ways that are hard to verify without a real
server, and with only the intended ports published they would add nothing.

**`userland-proxy`.** Docker starts a `docker-proxy` process per published port: about 100 for the default
UDP range, plus IPv6 twins. Outside traffic does not go through these processes (it is NAT'ed in the
kernel); they only serve connections from the host itself. Setting `"userland-proxy": false` in
`/etc/docker/daemon.json` removes them, but it changes how loopback and IPv6 traffic reach published
ports (it enables `route_localnet` on the bridge and depends on hairpin NAT). `setup.sh` therefore does
**not** change it. If the process count bothers you, set it by hand and re-run `check_m1.sh`, which
reaches Caddy through 127.0.0.1. A narrower `WEBRTC_PORT_MIN`/`MAX` range is the simpler fix: one call
needs only a few ports.

### Key-only SSH

`setup.sh` writes `/etc/ssh/sshd_config.d/00-standin.conf` with three settings:

- `PasswordAuthentication no`
- `KbdInteractiveAuthentication no`
- `PermitRootLogin prohibit-password`

It does this only when `~/.ssh/authorized_keys` of root or of the sudo user holds a usable key; keys
restricted with `command="..."`, as cloud images put on root, do not count. Otherwise it leaves
password login on and prints a loud warning. It checks the file with `sshd -t` and deletes it again if
that fails, and only then reloads ssh, which keeps open sessions. Afterwards it confirms the effective
values with `sshd -T`.

The name starts with `00-` because sshd keeps the first value it reads, and Ubuntu cloud images may ship
`50-cloud-init.conf` with `PasswordAuthentication yes`. **Test a new SSH login before closing the
session that ran setup.** To undo, delete the file and run `systemctl reload ssh`.

### TLS: domain or internal CA

Caddy (`caddy/Caddyfile`) picks the certificate from `.env`:

- **`STANDIN_DOMAIN` set:** a Let's Encrypt certificate for that name. With only 443 open, Caddy uses the
  TLS-ALPN-01 challenge, which runs on 443 itself, and the HTTP-01 challenge (which needs port 80) is
  disabled. The DNS A record must point at the public IP before the first start.
- **`STANDIN_DOMAIN` empty:** Caddy's internal CA (`tls internal`) issues a certificate for
  `STANDIN_PUBLIC_IP`. Clients that connect to a bare IP send no SNI, so the Caddyfile sets
  `default_sni` to that IP. The client trusts the CA's root:
  1. After Caddy has started, `sudo ./deploy/setup.sh --skip-models` (or `--start` on the first run) copies
     the root to `${DATA_DIR}/caddy-root.crt` and prints its SHA-256 fingerprint and a copy command.
  2. Copy that file to the Windows PC.
  3. Set `STANDIN_TLS_CA=<path to caddy-root.crt>` in the client's `.env`.

  The root is valid for years and lives in `${DATA_DIR}/caddy` on the persistent volume, so it
  survives restarts and new instances. Caddy re-issues the short-lived server certificate by itself,
  also for a new IP.

How the choice is made: the compose service runs two lines of shell before `caddy run`. They export
`CADDY_SITE` (the domain, else the IP) and `CADDY_TLS` (`acme` or `internal`). The Caddyfile reads them as
`{$CADDY_SITE}`, and `import tls_{$CADDY_TLS}` selects one of two snippets. That keeps one site block
and no generated files.

HTTP/3 is off (443/udp is not published) and there is no port 80 listener. `${DATA_DIR}/caddy` is mode
700 root, because the orchestrator mounts all of `DATA_DIR`.

### The API token

`STANDIN_API_TOKEN` lives in `.env` (mode 600). `setup.sh` generates it when it is empty: 32 random
bytes, URL-safe base64, 43 characters.

- **Header only:** every `/api/*` request needs `Authorization: Bearer <token>`; `/healthz` and the test
  page `/` do not (docs/protocol.md). Without the token the orchestrator answers 401.
- **Not logged:** Caddy has no access log, and its error logs redact `Authorization`. Do not add a `log`
  directive or set the `log_credentials` option.
- **Kept out of the setup output:** `setup.sh` prints only where the token is and its length.
- **Kept out of `ps`:** `deploy/standin sync` and `bench` run inside the container, where the token is an
  environment variable. `check_m1.sh` passes it to curl through a mode-600 header file.
- **Copying it to the client:** `deploy/standin token` prints it (with a warning on stderr). Put it in the
  Windows client's `.env`.
- **Rotating it:** blank it in `.env`, run `sudo ./deploy/setup.sh --skip-models`, `deploy/standin up` (the
  orchestrator is recreated with the new value), then update the client.
- **Who else sees `.env`:** the orchestrator container receives the whole file. Caddy gets only
  `STANDIN_DOMAIN` and `STANDIN_PUBLIC_IP`.

### Public IP

`STANDIN_PUBLIC_IP` is what the orchestrator advertises in WebRTC answers, and without a domain it is
also the certificate's name. On clouds with 1:1 NAT (Lambda included) the interface address is private,
so `setup.sh` asks an HTTPS echo service (api.ipify.org, then ifconfig.me, then icanhazip.com) when the
value is empty. If none answers, it asks you, or warns when there is no terminal. When `.env` already
has a value that differs from the detected one (a new instance usually gets a new IP), it warns: blank
the value, re-run setup and restart the stack.

## 3. Run setup

```bash
git clone <repo> && cd AI_StandIn
sudo ./deploy/setup.sh              # everything; first run about 20-40 min (mostly the ~65 GB of models)
sudo ./deploy/setup.sh --dry-run    # show what would change, install nothing
deploy/standin up                   # start the stack (vLLM needs a few minutes to load)
sudo ./deploy/setup.sh --skip-models   # no domain: export Caddy's root CA for the client (fast re-run)
sudo deploy/check_m1.sh             # M1 acceptance checks (root for the ufw/sshd/ss checks)
```

| Flag | Effect |
|---|---|
| `--models-only` | Only what the downloader needs (apt prerequisites, directories, `.env`), then the model downloads. No Docker, toolkit, firewall, SSH changes or images. |
| `--skip-models` | Everything except the model downloads. |
| `--with-avatar` | Also fetch the MuseTalk 1.5 weights, build the avatar image and create `DATA_DIR/avatar` (writable by the containers). |
| `--dry-run` | Print the actions; nothing is installed, downloaded or written. |
| `--start` | Run `deploy/standin up` at the end, then export Caddy's root CA. |
| `--help` | Usage. |

Each step checks before acting: apt packages, the driver, Docker and the compose plugin, the NVIDIA
Container Toolkit and the Docker runtime entry, `.env`, directories, ufw rules, the sshd drop-in, model
completion markers, images present at their pinned tag, a GPU smoke test inside a container, and the
copied CA file. Re-runs skip what is done and print elapsed time per step plus a summary table and the
current VRAM. The log is appended to `${DATA_DIR}/logs/setup.log`.

An existing `.env` is never overwritten. Only empty or missing `SEARXNG_SECRET`, `STANDIN_API_TOKEN` and
`STANDIN_PUBLIC_IP` are filled in. Secrets are written through awk's environment, never a command line,
and are never printed.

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
deploy/standin up | down | status | logs [service] | sync | vram | bench | token | update
COMPOSE_PROFILES=avatar deploy/standin up     # with the MuseTalk avatar (needs the reference video, see below)
COMPOSE_PROFILES=debug  deploy/standin up     # also vLLM :8000 on 127.0.0.1 (ssh -L 8000:127.0.0.1:8000 ...)
```

The scripts always pass `--env-file .env` and the right project directory. If you call `docker compose`
yourself: `docker compose --project-directory deploy --env-file .env -f deploy/docker-compose.yml ...`.
Note that `docker compose ... config` prints the whole `.env` (it inlines `env_file`), token included:
do not paste its output anywhere.

The Windows client and the browser test page use `https://<STANDIN_DOMAIN or STANDIN_PUBLIC_IP>` plus the
token. `deploy/standin sync` and `deploy/standin bench` run inside the orchestrator container against
`http://127.0.0.1:8080` and take the token from the container's environment.

Start-up order: vLLM first (healthcheck `start_period` 15 min), then STT/TTS/embeddings (so vLLM's memory
profiling is not disturbed by other VRAM allocations), then the orchestrator. Caddy starts at once and
answers 502 until the orchestrator is healthy.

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
   Models are not downloaded again, so setup takes about 3-5 min (apt, Docker, image pulls and
   builds on the new root disk). If the root disk survives a stop, the re-run is close to a no-op.
   A new instance usually has a **new public IP**: setup warns about the stale `STANDIN_PUBLIC_IP`; blank
   it, re-run setup, and point the client at the new address. With a domain, update its A record. Without
   one, the client keeps trusting the same `caddy-root.crt`.
3. vLLM then loads 20 GB of weights from the volume: allow a few more minutes before the first call.
   Wait for `deploy/standin status` to show everything healthy, or run `deploy/check_m1.sh`.

Optional, for providers that wipe the root disk: set `DOCKER_DATA_ROOT` (image store) to a folder on the
volume. This saves the image pulls. Caveat, untested here: Docker's `overlay2` driver does not work on most
network filesystems; `setup.sh` reverts the change automatically if Docker does not come up with overlay2.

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
| Caddy | `caddy:2.11.9-alpine` | Newest stable at writing (Docker Hub, 2026-11-13; linux/amd64 present). Alpine variant because it ships `curl` for the healthcheck. TLS-ALPN challenge, `tls internal`, `default_sni`, `disable_http_challenge` and the reverse-proxy options used are all in the current Caddy docs. |
| socat relay (debug profile) | `alpine/socat:1.8.0.3` | Only used with `COMPOSE_PROFILES=debug`. |
| orchestrator base | `python:3.11-slim` | As specified. |
| downloader | `huggingface_hub==2.5.0`, `PyYAML==6.0.4`, `gdown==6.5.2` | Current at writing. |

To change an image tag without editing files, set `VLLM_IMAGE_TAG`, `SEARXNG_IMAGE_TAG`, `CADDY_IMAGE_TAG` or `SOCAT_IMAGE_TAG` in `.env`.

## 8. Troubleshooting

- `docker compose ... config` complains about `STANDIN_PUBLIC_IP` or `SEARXNG_SECRET`: use `deploy/standin`, or run `setup.sh`.
- The client gets a TLS error:
  - **Without a domain:** is `STANDIN_TLS_CA` set to the copied `caddy-root.crt`, and does the client
    connect to exactly `STANDIN_PUBLIC_IP`? Also check that `${DATA_DIR}/caddy` was not wiped, because a
    new CA needs a new copy.
  - **With a domain:** `deploy/standin logs caddy` shows the ACME attempts. The A record must point at
    this server, and 443/tcp must be open in the provider firewall, because TLS-ALPN validation comes in
    on 443. Let's Encrypt limits failed validations per hour, so fix the cause before restarting in a loop.
- `401` from the API: the client's token differs from `STANDIN_API_TOKEN` in the server's `.env`
  (`deploy/standin token`). After editing `.env`, run `deploy/standin up` so the orchestrator is recreated.
- `502` from Caddy: the orchestrator is not healthy yet (vLLM still loading); `deploy/standin status`.
- HTTPS works but the call never connects (ICE fails): the UDP range is blocked. Check the provider
  firewall, `sudo ufw status`, that `WEBRTC_PORT_MIN`/`MAX` match on all three, and that
  `STANDIN_PUBLIC_IP` is current. With a VPN on the client, see the test plan and the TURN fallback in
  [docs/network.md](../docs/network.md).
- Locked out of SSH: use the provider's web console, delete `/etc/ssh/sshd_config.d/00-standin.conf`,
  and run `systemctl reload ssh`.
- vLLM exits with a memory error on start: another process holds VRAM (`deploy/standin vram`), or lower
  `VLLM_GPU_MEMORY_UTILIZATION`.
- Orchestrator cannot write `/app/data`: the folder must be writable by uid 10001 (`setup.sh` does the chown).
- SearXNG returns no results: engines may be rate-limited from the VM's IP; `deploy/standin logs searxng`.
