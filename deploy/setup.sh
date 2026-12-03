#!/usr/bin/env bash
# One-command setup for the AI stand-in GPU VM (Ubuntu 22.04, root, NVIDIA driver preinstalled).
#
#   sudo ./deploy/setup.sh [--models-only | --skip-models] [--with-avatar] [--dry-run] [--start]
#
# Idempotent: every step checks first and acts only when needed. Re-runs are fast.
# Log: ${DATA_DIR}/logs/setup.log. Secrets are never printed.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
ENV_FILE="$ROOT/.env"
ENV_EXAMPLE="$ROOT/.env.example"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"

# Pinned tooling for the host-side model downloader (see deploy/README.md for why).
HF_PIP_PKGS=("huggingface_hub==2.5.0" "PyYAML==6.0.4")
GDOWN_PIP_PKG="gdown==6.5.2"

MODELS_ONLY=0
SKIP_MODELS=0
WITH_AVATAR=0
DRY_RUN=0
START_AFTER=0

usage() {
  cat <<'EOF'
Usage: sudo ./deploy/setup.sh [options]

Prepares a fresh GPU VM for the stand-in stack: apt packages, Docker + compose plugin,
NVIDIA Container Toolkit, Tailscale, .env, directories, model downloads, image pull/build.
Safe to run again; each step is skipped when already done.

Options:
  --models-only   Only apt prerequisites for the downloader, directories, .env and the
                  model downloads. No Docker, NVIDIA toolkit, Tailscale or images.
  --skip-models   Everything except the model downloads.
  --with-avatar   Also download the MuseTalk 1.5 weights and build the avatar image
                  (the avatar service arrives with milestone M3).
  --dry-run       Print what would change; install and download nothing.
  --start         After setup, start the stack (deploy/standin up).
  -h, --help      Show this help.

Configuration comes from .env (created from .env.example if missing): MODELS_DIR,
DATA_DIR, TAILSCALE_AUTHKEY, TAILSCALE_HOSTNAME, HF_TOKEN, ...
EOF
}

while (($#)); do
  case "$1" in
    --models-only) MODELS_ONLY=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --with-avatar) WITH_AVATAR=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --start) START_AFTER=1 ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if ((MODELS_ONLY && SKIP_MODELS)); then
  echo "--models-only and --skip-models contradict each other" >&2
  exit 2
fi

# ---------------------------------------------------------------- helpers
log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '%s WARNING: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf '%s ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# run CMD...: execute, or only print in --dry-run mode.
run() {
  if ((DRY_RUN)); then
    log "[dry-run] $*"
  else
    "$@"
  fi
}

# env_get KEY [DEFAULT]: value from .env, else .env.example, else DEFAULT. Never sourced
# (values may contain shell metacharacters); surrounding quotes and CR are stripped.
env_get() {
  local key=$1 def=${2-} f val
  for f in "$ENV_FILE" "$ENV_EXAMPLE"; do
    [[ -f $f ]] || continue
    val="$(grep -E "^${key}=" "$f" | tail -n1 | cut -d= -f2- || true)"
    val="${val%$'\r'}"
    val="${val#\"}"; val="${val%\"}"; val="${val#\'}"; val="${val%\'}"
    if [[ -n $val ]]; then
      printf '%s' "$val"
      return 0
    fi
  done
  printf '%s' "$def"
}

# ensure_env_key KEY VALUE: set KEY only when it is missing or empty in .env (value is not logged).
ensure_env_key() {
  local key=$1 value=$2
  if grep -qE "^${key}=." "$ENV_FILE"; then
    return 1
  elif grep -qE "^${key}=" "$ENV_FILE"; then
    sed -i "s|^${key}=.*|${key}=${value}|" "$ENV_FILE"
  else
    printf '%s=%s\n' "$key" "$value" >>"$ENV_FILE"
  fi
}

dc() {
  docker compose --project-directory "$SCRIPT_DIR" --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "$@"
}

# ---------------------------------------------------------------- step bookkeeping
declare -a SUMMARY=()
STEP_NAME=""
STATUS=""
T_START=$SECONDS

run_step() {
  local name=$1 fn=$2 t0=$SECONDS
  STEP_NAME=$name
  STATUS="done"
  log "==> $name"
  "$fn"
  local line
  line="$(printf '%-38s %-34s %5ss' "$name" "$STATUS" "$((SECONDS - t0))")"
  SUMMARY+=("$line")
  log "    $STATUS ($((SECONDS - t0))s)"
}

on_error() {
  local rc=$? line=$1
  printf '%s ERROR: step "%s" failed (line %s, exit %s). Fix the cause and re-run; completed steps are skipped.\n' \
    "$(date +%H:%M:%S)" "${STEP_NAME:-startup}" "$line" "$rc" >&2
  exit "$rc"
}
trap 'on_error $LINENO' ERR

# ---------------------------------------------------------------- configuration + logging
MODELS_DIR="$(env_get MODELS_DIR /data/models)"
DATA_DIR="$(env_get DATA_DIR /data/standin)"
TS_HOSTNAME="$(env_get TAILSCALE_HOSTNAME standin-gpu)"

if ((EUID != 0)) && ((!DRY_RUN)); then
  die "run as root: sudo ./deploy/setup.sh"
fi

if ((!DRY_RUN)); then
  mkdir -p "$DATA_DIR/logs"
  LOG="$DATA_DIR/logs/setup.log"
  exec > >(tee -a "$LOG") 2>&1
  log "setup started (log: $LOG)"
else
  log "dry run: nothing will be installed, downloaded or written"
fi
log "repo: $ROOT  models: $MODELS_DIR  data: $DATA_DIR"
log "options: models_only=$MODELS_ONLY skip_models=$SKIP_MODELS with_avatar=$WITH_AVATAR dry_run=$DRY_RUN"

# ---------------------------------------------------------------- steps
step_preflight() {
  [[ -f $COMPOSE_FILE ]] || die "missing $COMPOSE_FILE: run this from a complete checkout of the repository"
  [[ $(uname -m) == x86_64 ]] || warn "architecture $(uname -m): the pinned images and wheels are tested for x86_64 only"
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    if [[ ${ID:-} != ubuntu || ${VERSION_ID:-} != 22.04 ]]; then
      warn "this script targets Ubuntu 22.04, found ${PRETTY_NAME:-unknown}"
    fi
  fi
  local d t
  for d in "$MODELS_DIR" "$DATA_DIR"; do
    t="$d"
    while [[ ! -e $t && $t != / ]]; do t="$(dirname "$t")"; done
    if [[ $(findmnt -no TARGET -T "$t" 2>/dev/null || echo /) == / ]]; then
      warn "$d is on the root filesystem, not a separate mount: models will be lost when the instance is deleted. Mount the persistent volume or set MODELS_DIR/DATA_DIR in .env."
    fi
  done
  STATUS="ok"
}

APT_UPDATED=0
apt_update_once() {
  if ((!APT_UPDATED)); then
    apt-get update -qq
    APT_UPDATED=1
  fi
}

apt_missing() {
  local p
  for p in "$@"; do
    dpkg -s "$p" >/dev/null 2>&1 || printf '%s\n' "$p"
  done
}

apt_install() {
  apt_update_once
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
}

step_packages() {
  local -a pkgs=(ca-certificates curl gnupg openssl jq git python3 python3-venv python3-pip)
  local -a missing
  mapfile -t missing < <(apt_missing "${pkgs[@]}")
  if ((${#missing[@]} == 0)); then
    STATUS="skipped (all present)"
    return
  fi
  log "missing packages: ${missing[*]}"
  run apt_install "${missing[@]}"
  ((DRY_RUN)) && STATUS="would install ${#missing[@]}"
  return 0
}

step_gpu_driver() {
  if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
    local line drv
    line="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n1)"
    log "GPU: $line"
    drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1)"
    if [[ $drv =~ ^[0-9]+$ ]] && ((drv < 575)); then
      warn "NVIDIA driver $drv is older than 575, which the pinned vLLM CUDA 12.9 image needs. Use a newer driver or set VLLM_IMAGE_TAG to a cu12x tag that matches."
    fi
    STATUS="skipped (driver present)"
    return
  fi
  if ((DRY_RUN)); then
    warn "nvidia-smi not working: the real run would stop here"
    STATUS="MISSING (would abort)"
    return
  fi
  die "nvidia-smi is missing or failing. This script does not install GPU drivers: use a VM image with the NVIDIA driver preinstalled (Lambda Stack images have it), or install it and re-run."
}

install_docker_repo() {
  install -m 0755 -d /etc/apt/keyrings
  if [[ ! -s /etc/apt/keyrings/docker.asc ]]; then
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    chmod a+r /etc/apt/keyrings/docker.asc
  fi
  # shellcheck disable=SC1091
  . /etc/os-release
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME:-$VERSION_CODENAME} stable" \
    >/etc/apt/sources.list.d/docker.list
  APT_UPDATED=0
}

step_docker() {
  if have docker && docker compose version >/dev/null 2>&1; then
    STATUS="skipped ($(docker --version | cut -d, -f1))"
  elif ((DRY_RUN)); then
    STATUS="would install Docker"
    log "[dry-run] add Docker apt repo and install docker-ce, docker-compose-plugin, docker-buildx-plugin"
    return
  elif have docker; then
    log "docker is installed without the compose plugin: adding docker-compose-plugin"
    install_docker_repo
    apt_install docker-compose-plugin
    STATUS="done (compose plugin added)"
  else
    install_docker_repo
    apt_install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  fi
  ((DRY_RUN)) || systemctl enable --now docker >/dev/null 2>&1 || true
  return 0
}

# daemon_json_edit: apply a python expression to /etc/docker/daemon.json (keeps other keys).
daemon_json_set_data_root() {
  python3 - "$1" <<'PY'
import json, os, sys
path = "/etc/docker/daemon.json"
cfg = {}
if os.path.exists(path) and os.path.getsize(path):
    with open(path) as f:
        cfg = json.load(f)
cfg["data-root"] = sys.argv[1]
with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
}

step_docker_data_root() {
  local want cur
  want="$(env_get DOCKER_DATA_ROOT "")"
  if [[ -z $want ]]; then
    STATUS="skipped (DOCKER_DATA_ROOT unset)"
    return
  fi
  if ! have docker; then
    STATUS="skipped (docker not installed)"
    return
  fi
  cur="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)"
  if [[ $cur == "$want" ]]; then
    STATUS="skipped (already $want)"
    return
  fi
  if ((DRY_RUN)); then
    log "[dry-run] move Docker data-root from ${cur:-?} to $want"
    STATUS="would change data-root"
    return
  fi
  log "moving Docker data-root to $want (image store is not copied; images are pulled again)"
  mkdir -p "$want"
  [[ -f /etc/docker/daemon.json ]] && cp -a /etc/docker/daemon.json /etc/docker/daemon.json.standin-bak
  daemon_json_set_data_root "$want"
  if ! systemctl restart docker || [[ $(docker info --format '{{.Driver}}' 2>/dev/null) != overlay2 ]]; then
    warn "Docker did not come up with overlay2 on $want (network filesystems usually cannot host overlay2): reverting"
    if [[ -f /etc/docker/daemon.json.standin-bak ]]; then
      mv -f /etc/docker/daemon.json.standin-bak /etc/docker/daemon.json
    else
      rm -f /etc/docker/daemon.json
    fi
    systemctl restart docker
    die "DOCKER_DATA_ROOT=$want is not usable; unset it in .env and re-run"
  fi
  rm -f /etc/docker/daemon.json.standin-bak
}

step_nvidia_toolkit() {
  local installed=0 configured=0
  dpkg -s nvidia-container-toolkit >/dev/null 2>&1 && installed=1
  have docker && docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia && configured=1
  if ((installed && configured)); then
    STATUS="skipped (installed and configured)"
    return
  fi
  if ((DRY_RUN)); then
    log "[dry-run] installed=$installed configured=$configured: would add NVIDIA apt repo, install nvidia-container-toolkit, run nvidia-ctk runtime configure --runtime=docker, restart docker"
    STATUS="would install/configure"
    return
  fi
  if ((!installed)); then
    local keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o "$keyring"
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed "s#deb https://#deb [signed-by=$keyring] https://#g" \
      >/etc/apt/sources.list.d/nvidia-container-toolkit.list
    APT_UPDATED=0
    apt_install nvidia-container-toolkit
  fi
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
  docker info --format '{{json .Runtimes}}' | grep -q nvidia \
    || die "Docker does not list the nvidia runtime after configuring it; check /etc/docker/daemon.json"
}

link_tailscale_state() {
  local dir=$1 cur=/var/lib/tailscale
  [[ -L $cur && $(readlink -f "$cur") == "$(readlink -f "$dir")" ]] && return 0
  log "keeping Tailscale state in $dir"
  systemctl stop tailscaled 2>/dev/null || true
  mkdir -p "$dir"
  chmod 700 "$dir"
  if [[ -d $cur && ! -L $cur ]]; then
    if [[ -z $(ls -A "$dir") ]]; then
      cp -a "$cur"/. "$dir"/
    fi
    mv "$cur" "$cur.standin-old"
  fi
  rm -f "$cur"
  ln -s "$dir" "$cur"
}

ts_backend_state() {
  tailscale status --json 2>/dev/null \
    | python3 -c 'import sys, json; print(json.load(sys.stdin).get("BackendState", ""))' 2>/dev/null || true
}

step_tailscale() {
  local state_dir key state ip keyfile
  state_dir="$(env_get TAILSCALE_STATE_DIR "")"
  if ((DRY_RUN)); then
    if have tailscale; then
      state="$(ts_backend_state)"
      log "[dry-run] tailscale installed, state: ${state:-unknown}"
      [[ $state == Running ]] && STATUS="skipped (up)" || STATUS="would join tailnet"
    else
      log "[dry-run] would install Tailscale and join the tailnet"
      STATUS="would install"
    fi
    return
  fi
  [[ -n $state_dir ]] && link_tailscale_state "$state_dir"
  if ! have tailscale; then
    log "installing Tailscale (official install script)"
    curl -fsSL https://tailscale.com/install.sh | sh
  fi
  systemctl enable --now tailscaled >/dev/null 2>&1 || true
  # tailscaled needs a moment before the CLI can talk to it
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    tailscale status >/dev/null 2>&1 && break
    [[ -n $(ts_backend_state) ]] && break
    sleep 1
  done
  state="$(ts_backend_state)"
  if [[ $state == Running ]]; then
    ip="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
    STATUS="skipped (up, ${ip:-no ipv4})"
    return
  fi
  key="$(env_get TAILSCALE_AUTHKEY "")"
  if [[ -n $key ]]; then
    log "joining the tailnet as $TS_HOSTNAME with TAILSCALE_AUTHKEY from .env"
    keyfile="$(mktemp)"
    chmod 600 "$keyfile"
    printf '%s' "$key" >"$keyfile"
    # The key goes through a file so it never appears in the process list or the log.
    if ! timeout 90 tailscale up --auth-key="file:$keyfile" --hostname="$TS_HOSTNAME"; then
      rm -f "$keyfile"
      die "tailscale up failed with TAILSCALE_AUTHKEY (expired or already used one-time key?)"
    fi
    rm -f "$keyfile"
    STATUS="done (joined as $TS_HOSTNAME)"
  elif [[ $state == Stopped ]]; then
    timeout 60 tailscale up --hostname="$TS_HOSTNAME" || true
    STATUS="done (reconnected)"
  else
    warn "Tailscale is installed but this node is not logged in (state: ${state:-unknown}) and TAILSCALE_AUTHKEY is empty."
    warn "Run:  sudo tailscale up --hostname=$TS_HOSTNAME   (open the printed login URL), then re-run setup or deploy/standin up."
    STATUS="NOT JOINED (run tailscale up)"
  fi
}

step_env_and_dirs() {
  local d
  if [[ -f $ENV_FILE ]]; then
    log ".env exists: left untouched"
  elif ((DRY_RUN)); then
    log "[dry-run] would create .env from .env.example"
  else
    cp "$ENV_EXAMPLE" "$ENV_FILE"
    chmod 600 "$ENV_FILE"
    log "created .env from .env.example (mode 600)"
  fi
  if [[ -f $ENV_FILE ]] && ((!DRY_RUN)); then
    if ensure_env_key SEARXNG_SECRET "$(openssl rand -hex 32)"; then
      log "generated SEARXNG_SECRET in .env"
    fi
    chmod 600 "$ENV_FILE"
  elif ((DRY_RUN)); then
    if [[ ! -f $ENV_FILE ]] || ! grep -qE '^SEARXNG_SECRET=.' "$ENV_FILE"; then
      log "[dry-run] would generate SEARXNG_SECRET"
    fi
  fi
  for d in "$MODELS_DIR"/{llm,stt,tts,embed,vad,avatar} "$DATA_DIR"/{logs,knowledge,calls}; do
    [[ -d $d ]] && continue
    run mkdir -p "$d"
  done
  # The orchestrator container runs as uid 10001 and must be able to write call data.
  if [[ -d $DATA_DIR ]] && [[ $(stat -c %u "$DATA_DIR") != "$(env_get STANDIN_UID 10001)" ]]; then
    run chown "$(env_get STANDIN_UID 10001):$(env_get STANDIN_GID 10001)" "$DATA_DIR"
  fi
  # The avatar container (uid 10001) keeps the reference video and its prepared-data cache here.
  if ((WITH_AVATAR)); then
    [[ -d $DATA_DIR/avatar ]] || run mkdir -p "$DATA_DIR/avatar"
    if [[ -d $DATA_DIR/avatar ]] && [[ $(stat -c %u "$DATA_DIR/avatar") != "$(env_get STANDIN_UID 10001)" ]]; then
      run chown "$(env_get STANDIN_UID 10001):$(env_get STANDIN_GID 10001)" "$DATA_DIR/avatar"
    fi
  fi
  STATUS="ok"
}

step_models() {
  local venv="$DATA_DIR/venv-hf" stamp want hf_token
  local -a pkgs=("${HF_PIP_PKGS[@]}")
  ((WITH_AVATAR)) && pkgs+=("$GDOWN_PIP_PKG")
  want="${pkgs[*]}"
  stamp="$venv/.standin-pkgs"

  if ((DRY_RUN)) && [[ ! -x $venv/bin/python ]]; then
    log "[dry-run] would create venv $venv with: $want"
    log "[dry-run] would run fetch_models.py for models.lock (groups: core$( ((WITH_AVATAR)) && echo ', avatar'))"
    STATUS="would download"
    return
  fi
  if [[ ! -x $venv/bin/python ]]; then
    log "creating Python venv for the Hugging Face CLI: $venv"
    python3 -m venv "$venv"
  fi
  if [[ ! -f $stamp || $(cat "$stamp") != "$want" ]]; then
    if ((DRY_RUN)); then
      log "[dry-run] would (re)install: $want"
    else
      log "installing pinned downloader packages: $want"
      "$venv/bin/pip" install --quiet --disable-pip-version-check "${pkgs[@]}"
      printf '%s' "$want" >"$stamp"
    fi
  fi
  hf_token="$(env_get HF_TOKEN "")"
  local -a args=(--models-dir "$MODELS_DIR")
  ((WITH_AVATAR)) && args+=(--with-avatar)
  ((DRY_RUN)) && args+=(--dry-run)
  if [[ -n $hf_token ]]; then
    HF_TOKEN="$hf_token" "$venv/bin/python" -I "$SCRIPT_DIR/fetch_models.py" "${args[@]}"
  else
    "$venv/bin/python" -I "$SCRIPT_DIR/fetch_models.py" "${args[@]}"
  fi
  STATUS="ok (see log above)"
}

# Values docker compose needs only to parse the file during pull/build.
prepare_compose_env() {
  local ip
  ip="$(env_get TAILSCALE_IP "")"
  if [[ -z $ip ]] && have tailscale; then
    ip="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
  fi
  export TAILSCALE_IP="${ip:-127.0.0.1}"
  if [[ -z $(env_get SEARXNG_SECRET "") ]]; then
    export SEARXNG_SECRET="dry-run-placeholder"
  fi
  local profiles="debug"
  if ((WITH_AVATAR)); then
    if [[ -d $ROOT/services/avatar ]]; then
      profiles="$profiles,avatar"
    else
      warn "services/avatar does not exist yet (milestone M3): skipping the avatar image"
    fi
  fi
  export COMPOSE_PROFILES="$profiles"
}

step_images() {
  local d img
  have docker || { STATUS="skipped (no docker, dry run)"; return; }
  [[ -f $ENV_FILE ]] || { STATUS="skipped (no .env yet, dry run)"; return; }
  for d in stt tts embed; do
    [[ -d $ROOT/services/$d ]] || die "services/$d is missing: the model service sources are part of the repository"
  done
  prepare_compose_env
  dc config --quiet || die "docker compose config failed: see the message above"

  local -a images pulled=()
  mapfile -t images < <(dc config --format json | python3 -c '
import json, sys
for svc in json.load(sys.stdin).get("services", {}).values():
    if "image" in svc and "build" not in svc:
        print(svc["image"])
')
  for img in "${images[@]}"; do
    if docker image inspect "$img" >/dev/null 2>&1; then
      log "image present: $img"
    else
      log "pulling $img"
      run docker pull "$img"
      pulled+=("$img")
    fi
  done
  log "building local images (layer cache is reused)"
  run dc build
  STATUS="ok (pulled ${#pulled[@]}, build cached/done)"
}

step_gpu_in_docker() {
  have docker || { STATUS="skipped (no docker, dry run)"; return; }
  local img
  img="vllm/vllm-openai:$(env_get VLLM_IMAGE_TAG v0.32.0-cu129)"
  if ((DRY_RUN)); then
    log "[dry-run] would run: docker run --rm --gpus all --entrypoint nvidia-smi $img -L"
    STATUS="would test"
    return
  fi
  docker image inspect "$img" >/dev/null 2>&1 || { STATUS="skipped (image not pulled)"; return; }
  if ! docker run --rm --gpus all --entrypoint nvidia-smi "$img" -L; then
    die "a container cannot see the GPU. Check the NVIDIA Container Toolkit (nvidia-ctk runtime configure --runtime=docker; systemctl restart docker)."
  fi
  STATUS="ok (GPU visible in container)"
}

step_start() {
  ((START_AFTER)) || { STATUS="skipped (use --start or deploy/standin up)"; return; }
  run "$SCRIPT_DIR/standin" up
}

# ---------------------------------------------------------------- run
run_step "Preflight" step_preflight
run_step "apt prerequisites" step_packages
if ((!MODELS_ONLY)); then
  run_step "NVIDIA driver" step_gpu_driver
  run_step "Docker + compose plugin" step_docker
  run_step "Docker data-root (optional)" step_docker_data_root
  run_step "NVIDIA Container Toolkit" step_nvidia_toolkit
  run_step "Tailscale" step_tailscale
fi
run_step ".env and directories" step_env_and_dirs
if ((!SKIP_MODELS)); then
  run_step "Model downloads" step_models
fi
if ((!MODELS_ONLY)); then
  run_step "Docker images (pull + build)" step_images
  run_step "GPU visible inside Docker" step_gpu_in_docker
  run_step "Start stack" step_start
fi

# ---------------------------------------------------------------- summary
echo
log "================ summary ($((SECONDS - T_START))s total) ================"
printf '%-38s %-34s %6s\n' "step" "result" "time"
for line in "${SUMMARY[@]}"; do printf '%s\n' "$line"; done
echo
if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
  log "VRAM now:"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
fi
if ((DRY_RUN)); then
  log "dry run finished: nothing was changed"
elif ((!MODELS_ONLY)); then
  log "next:  deploy/standin up      (first start loads the 32B model: several minutes)"
  log "       deploy/check_m1.sh     (M1 acceptance checks)"
fi
