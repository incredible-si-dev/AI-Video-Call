#!/usr/bin/env bash
# One-command setup for the AI stand-in GPU VM (Ubuntu 22.04, root, NVIDIA driver preinstalled).
#
#   sudo ./deploy/setup.sh [--models-only | --skip-models] [--with-avatar] [--dry-run] [--start]
#
# Idempotent: every step checks first and acts only when needed. Re-runs are fast.
# Log: ${DATA_DIR}/logs/setup.log. Secrets are never printed or logged, and never passed on a
# command line (they would show in ps).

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
NVIDIA Container Toolkit, firewall (ufw), key-only SSH, .env (API token, public IP),
directories, model downloads, image pull/build, Caddy's root CA for the client.
Safe to run again; each step is skipped when already done.

Options:
  --models-only   Only apt prerequisites for the downloader, directories, .env and the
                  model downloads. No Docker, NVIDIA toolkit, firewall, SSH or images.
  --skip-models   Everything except the model downloads.
  --with-avatar   Also download the MuseTalk 1.5 weights and build the avatar image
                  (the avatar service arrives with milestone M3).
  --dry-run       Print what would change; install and download nothing.
  --start         After setup, start the stack (deploy/standin up).
  -h, --help      Show this help.

Configuration comes from .env (created from .env.example if missing): MODELS_DIR,
DATA_DIR, STANDIN_PUBLIC_IP, STANDIN_DOMAIN, WEBRTC_PORT_MIN/MAX, HF_TOKEN, ...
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

# ensure_env_key KEY VALUE: set KEY only when it is missing or empty in .env. Returns 1 when
# it already has a value. The value is not logged and reaches awk through its environment,
# not its command line, so it never shows in ps.
ensure_env_key() {
  local key=$1 tmp
  grep -qE "^${key}=." "$ENV_FILE" && return 1
  tmp="$(mktemp "$ENV_FILE.XXXXXX")"
  chmod 600 "$tmp"
  ENV_KEY="$key" ENV_VALUE="$2" awk '
    BEGIN { k = ENVIRON["ENV_KEY"]; v = ENVIRON["ENV_VALUE"]; done = 0 }
    !done && index($0, k "=") == 1 { print k "=" v; done = 1; next }
    { print }
    END { if (!done) print k "=" v }
  ' "$ENV_FILE" >"$tmp"
  mv -f "$tmp" "$ENV_FILE"
}

# valid_ipv4 STRING: dotted quad with every octet 0-255.
valid_ipv4() {
  local IFS=. o
  local -a parts
  [[ $1 =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || return 1
  read -ra parts <<<"$1"
  for o in "${parts[@]}"; do ((10#$o <= 255)) || return 1; done
}

# detect_public_ip: the address the internet sees, from HTTPS echo services. On clouds with
# 1:1 NAT (Lambda, AWS, GCP, ...) the interface address is private, so it cannot be read locally.
detect_public_ip() {
  local url ip
  for url in https://api.ipify.org https://ifconfig.me/ip https://icanhazip.com; do
    ip="$(curl -4 -fsS --max-time 6 "$url" 2>/dev/null | tr -d '[:space:]' || true)"
    if valid_ipv4 "$ip"; then
      printf '%s' "$ip"
      return 0
    fi
  done
  return 1
}

sshd_bin() { command -v sshd 2>/dev/null || echo /usr/sbin/sshd; }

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

# webrtc_range: "MIN MAX" from .env (defaults 50000 50100), validated.
webrtc_range() {
  local min max
  min="$(env_get WEBRTC_PORT_MIN 50000)"
  max="$(env_get WEBRTC_PORT_MAX 50100)"
  if ! [[ $min =~ ^[0-9]+$ && $max =~ ^[0-9]+$ ]] || ! ((1024 < min && min <= max && max <= 65535)); then
    die "WEBRTC_PORT_MIN/WEBRTC_PORT_MAX in .env must be ports with 1024 < MIN <= MAX <= 65535 (got '$min'-'$max')"
  fi
  printf '%s %s' "$min" "$max"
}

# Host firewall. Note that Docker publishes container ports through its own NAT rules, which
# packets hit before ufw's INPUT rules: ufw does NOT filter published ports. The compose file
# therefore publishes only 443/tcp and the WebRTC range, check_m1.sh verifies that, and the
# provider's firewall (Lambda's dashboard firewall) must allow the same three entries only.
step_firewall() {
  local min max range before after p
  range="$(webrtc_range)"
  read -r min max <<<"$range"
  # Never lock out the current session: also allow whatever port sshd really listens on.
  local -a ssh_ports=(22)
  if [[ -x $(sshd_bin) ]]; then
    while read -r p; do
      [[ $p =~ ^[0-9]+$ && $p != 22 ]] && ssh_ports+=("$p")
    done < <("$(sshd_bin)" -T 2>/dev/null | awk '$1 == "port" { print $2 }')
  fi
  local -a rules=()
  for p in "${ssh_ports[@]}"; do rules+=("$p/tcp"); done
  rules+=("443/tcp" "${min}:${max}/udp")

  if ((DRY_RUN)); then
    if have ufw; then
      log "[dry-run] ufw now: $(ufw status 2>/dev/null | head -n1 || echo 'status unreadable (not root)')"
    else
      log "[dry-run] would install ufw"
    fi
    log "[dry-run] would set: default deny incoming, allow outgoing; allow ${rules[*]}; enable (non-interactive)"
    STATUS="would configure ufw"
    return
  fi
  have ufw || apt_install ufw
  before="$(ufw status verbose 2>/dev/null || true)"
  # SSH first, so enabling can never cut the session that is running this script.
  for p in "${rules[@]}"; do ufw allow "$p" >/dev/null; done
  ufw default deny incoming >/dev/null
  ufw default allow outgoing >/dev/null
  if ! ufw status | grep -q '^Status: active'; then
    ufw --force enable >/dev/null
  fi
  after="$(ufw status verbose)"
  log "ufw: $(printf '%s\n' "$after" | head -n1); allowed in: ${rules[*]}"
  # Rules this script did not ask for (an old WebRTC range, say) are left alone but reported.
  local extra
  extra="$(printf '%s\n' "$after" | awk '/ALLOW IN/ { print $1 }' | sort -u \
    | grep -vxF -f <(printf '%s\n' "${rules[@]}") || true)"
  [[ -n $extra ]] && warn "ufw also allows: $(echo "$extra" | tr '\n' ' ')(not set by this script; remove with: ufw delete allow <rule>)"
  if [[ $before == "$after" ]]; then STATUS="skipped (already configured)"; else STATUS="done (active)"; fi
}

# Key-only SSH, only when a key is installed for root or the sudo user (never lock the owner out).
# The drop-in is named 00-... because sshd keeps the FIRST value it reads, and cloud images often
# ship /etc/ssh/sshd_config.d/50-cloud-init.conf with "PasswordAuthentication yes".
SSHD_DROPIN=/etc/ssh/sshd_config.d/00-standin.conf
SSHD_DROPIN_CONTENT='# Written by deploy/setup.sh: key-only SSH. Delete this file and reload ssh to undo.
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password'

step_ssh_keys_only() {
  local sshd u home f eff
  local -a with_keys=()
  sshd="$(sshd_bin)"
  if [[ ! -x $sshd ]]; then
    STATUS="skipped (sshd not found)"
    return
  fi
  for u in root ${SUDO_USER:+"$SUDO_USER"}; do
    home="$(getent passwd "$u" | cut -d: -f6)"
    f="$home/.ssh/authorized_keys"
    # A line that looks like a public key. Comments and forced-command keys (cloud images put
    # 'command="echo Please login as ubuntu"' keys on root) do not count.
    if [[ -n $home ]] && grep -vE '^[[:space:]]*#|command="' "$f" 2>/dev/null \
      | grep -qE '(^|[[:space:]])(ssh-|ecdsa-|sk-)[A-Za-z0-9@.-]+[[:space:]]+AAAA'; then
      with_keys+=("$u")
    fi
  done
  if ((${#with_keys[@]} == 0)); then
    warn "!!! No SSH public key found in ~/.ssh/authorized_keys of root${SUDO_USER:+ or $SUDO_USER}."
    warn "!!! Password login is left ON so you are not locked out. Add your key (ssh-copy-id), then re-run setup."
    STATUS="SKIPPED (no authorized_keys)"
    return
  fi
  log "SSH keys present for: ${with_keys[*]}"
  if [[ -f $SSHD_DROPIN ]] && [[ $(cat "$SSHD_DROPIN") == "$SSHD_DROPIN_CONTENT" ]]; then
    STATUS="skipped (drop-in present)"
  elif ((DRY_RUN)); then
    log "[dry-run] would write $SSHD_DROPIN (PasswordAuthentication no, KbdInteractiveAuthentication no, PermitRootLogin prohibit-password), check with sshd -t, reload ssh"
    STATUS="would enforce key-only"
    return
  else
    mkdir -p "$(dirname "$SSHD_DROPIN")"
    printf '%s\n' "$SSHD_DROPIN_CONTENT" >"$SSHD_DROPIN"
    chmod 644 "$SSHD_DROPIN"
    if ! "$sshd" -t; then
      rm -f "$SSHD_DROPIN"
      warn "sshd -t rejected the configuration: removed $SSHD_DROPIN, SSH settings unchanged"
      STATUS="FAILED (sshd -t), left unchanged"
      return
    fi
    # A reload keeps existing sessions open.
    systemctl reload ssh 2>/dev/null || systemctl reload sshd
    STATUS="done (key-only; test a NEW ssh login before closing this one)"
  fi
  ((DRY_RUN)) && return
  eff="$("$sshd" -T 2>/dev/null | awk '$1 == "passwordauthentication" || $1 == "kbdinteractiveauthentication" { printf "%s=%s ", $1, $2 }')"
  if [[ $eff != *"passwordauthentication=no"* || $eff != *"kbdinteractiveauthentication=no"* ]]; then
    warn "sshd still reports: ${eff:-unknown}. Another file wins (is 'Include /etc/ssh/sshd_config.d/*.conf' at the top of /etc/ssh/sshd_config?)"
    STATUS="WARNING (password auth still on)"
  fi
}

# ensure_public_ip: fill STANDIN_PUBLIC_IP when empty (detect, else ask); warn when it is stale.
ensure_public_ip() {
  local cur ip local_ips
  cur="$(env_get STANDIN_PUBLIC_IP "")"
  ip="$(detect_public_ip || true)"
  local_ips="$(ip -4 -o addr show scope global 2>/dev/null | awk '{ sub(/\/.*/, "", $4); print $4 }' | tr '\n' ' ' || true)"
  if [[ -n $cur ]]; then
    if ! valid_ipv4 "$cur"; then
      warn "STANDIN_PUBLIC_IP=$cur in .env is not an IPv4 address"
    elif [[ -n $ip && $ip != "$cur" ]]; then
      warn "STANDIN_PUBLIC_IP in .env is $cur, but this server is seen as $ip (a new instance?)."
      warn "WebRTC will fail with the old address: blank STANDIN_PUBLIC_IP in .env and re-run setup, then restart the stack."
    else
      log "public IP: $cur (from .env)"
    fi
    return 0
  fi
  if [[ -z $ip ]] && [[ -t 0 ]] && ((!DRY_RUN)); then
    warn "could not detect the public IP (no answer from api.ipify.org, ifconfig.me, icanhazip.com)"
    read -r -p "Public IPv4 address of this server (Enter to skip): " ip || true
    valid_ipv4 "$ip" || ip=""
  fi
  if [[ -z $ip ]]; then
    warn "STANDIN_PUBLIC_IP is empty and could not be detected: set it in .env (the stack will not start without it)"
    return 0
  fi
  if [[ " $local_ips " != *" $ip "* ]]; then
    log "public IP $ip is not on any interface (${local_ips:-none}): 1:1 NAT, normal on clouds"
  fi
  if ((DRY_RUN)); then
    log "[dry-run] would set STANDIN_PUBLIC_IP=$ip in .env"
  elif [[ -f $ENV_FILE ]]; then
    ensure_env_key STANDIN_PUBLIC_IP "$ip" || true
    log "set STANDIN_PUBLIC_IP=$ip in .env (detected; change it there if wrong)"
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
  local key
  if [[ -f $ENV_FILE ]] && ((!DRY_RUN)); then
    if ensure_env_key SEARXNG_SECRET "$(openssl rand -hex 32)"; then
      log "generated SEARXNG_SECRET in .env"
    fi
    # 32 random bytes, URL-safe base64 without padding (43 characters).
    if ensure_env_key STANDIN_API_TOKEN "$(openssl rand -base64 32 | tr '+/' '-_' | tr -d '=\n')"; then
      log "generated STANDIN_API_TOKEN in .env"
    fi
    chmod 600 "$ENV_FILE"
  elif ((DRY_RUN)); then
    for key in SEARXNG_SECRET STANDIN_API_TOKEN; do
      if [[ ! -f $ENV_FILE ]] || ! grep -qE "^${key}=." "$ENV_FILE"; then
        log "[dry-run] would generate $key"
      fi
    done
  fi
  # Where the token is, never the token itself (this output goes to the setup log).
  local token
  token="$(env_get STANDIN_API_TOKEN "")"
  if [[ -n $token ]]; then
    log "API token: STANDIN_API_TOKEN in $ENV_FILE (${#token} characters). Put the same value in the"
    log "           Windows client's .env; print it with: deploy/standin token"
    ((${#token} >= 32)) || warn "STANDIN_API_TOKEN is shorter than 32 characters: blank it in .env and re-run setup to generate a strong one"
  fi
  ensure_public_ip
  for d in "$MODELS_DIR"/{llm,stt,tts,embed,vad,avatar} "$DATA_DIR"/{logs,knowledge,calls} \
    "$DATA_DIR"/caddy/{data,config}; do
    [[ -d $d ]] && continue
    run mkdir -p "$d"
  done
  # Caddy (root in its container) keeps its private keys and internal CA here. The orchestrator
  # mounts all of DATA_DIR as uid 10001, so close the folder to it.
  if [[ -d $DATA_DIR/caddy ]] && [[ $(stat -c '%u %a' "$DATA_DIR/caddy") != "0 700" ]]; then
    run chown root:root "$DATA_DIR/caddy"
    run chmod 700 "$DATA_DIR/caddy"
  fi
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
  if [[ -z $(env_get STANDIN_PUBLIC_IP "") ]]; then
    export STANDIN_PUBLIC_IP="192.0.2.1"   # documentation address, only to parse the file
  fi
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

# Without a domain, Caddy signs the server certificate with its own CA. The Windows client
# must trust that CA's root certificate: copy it out to DATA_DIR/caddy-root.crt.
CA_COPY="$DATA_DIR/caddy-root.crt"
step_caddy_ca() {
  local domain src cid
  domain="$(env_get STANDIN_DOMAIN "")"
  if [[ -n $domain ]]; then
    STATUS="skipped (STANDIN_DOMAIN: public cert)"
    return
  fi
  src="$DATA_DIR/caddy/data/caddy/pki/authorities/local/root.crt"
  if ((DRY_RUN)); then
    log "[dry-run] once Caddy runs, would copy its root CA to $CA_COPY"
    STATUS="would copy when Caddy is up"
    return
  fi
  cid="$(dc ps -q caddy 2>/dev/null | head -n1 || true)"
  if [[ -n $cid && ! -s $src ]]; then
    log "waiting for Caddy to create its internal CA"
    for _ in $(seq 1 30); do
      [[ -s $src ]] && break
      sleep 2
    done
  fi
  if [[ ! -s $src ]]; then
    STATUS="pending (start the stack, re-run setup)"
    log "Caddy has not created its CA yet: after deploy/standin up, run sudo ./deploy/setup.sh --skip-models again"
    return
  fi
  if cmp -s "$src" "$CA_COPY"; then
    STATUS="skipped (up to date)"
  else
    install -m 644 "$src" "$CA_COPY"
    STATUS="done"
  fi
  log "Caddy root CA (public certificate, not a secret): $CA_COPY"
  log "  $(openssl x509 -noout -fingerprint -sha256 -in "$CA_COPY")"
  log "  copy it to the Windows PC, for example in PowerShell there:"
  # shellcheck disable=SC2016  # $env:USERPROFILE is PowerShell syntax, printed literally
  log "    scp <user>@$(env_get STANDIN_PUBLIC_IP '<server-ip>'):$CA_COPY "'$env:USERPROFILE\standin\caddy-root.crt'
  log '  and set in the client'"'"'s .env:  STANDIN_TLS_CA=C:\Users\<you>\standin\caddy-root.crt'  log "  It stays valid across restarts and new instances while DATA_DIR/caddy is kept."
}

# ---------------------------------------------------------------- run
run_step "Preflight" step_preflight
run_step "apt prerequisites" step_packages
if ((!MODELS_ONLY)); then
  run_step "NVIDIA driver" step_gpu_driver
  run_step "Docker + compose plugin" step_docker
  run_step "Docker data-root (optional)" step_docker_data_root
  run_step "NVIDIA Container Toolkit" step_nvidia_toolkit
fi
run_step ".env and directories" step_env_and_dirs
if ((!MODELS_ONLY)); then
  run_step "Firewall (ufw)" step_firewall
  run_step "Key-only SSH" step_ssh_keys_only
fi
if ((!SKIP_MODELS)); then
  run_step "Model downloads" step_models
fi
if ((!MODELS_ONLY)); then
  run_step "Docker images (pull + build)" step_images
  run_step "GPU visible inside Docker" step_gpu_in_docker
  run_step "Start stack" step_start
  run_step "Caddy root CA for the client" step_caddy_ca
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
  log "Provider firewall (Lambda dashboard): allow only 22/tcp, 443/tcp and $(env_get WEBRTC_PORT_MIN 50000)-$(env_get WEBRTC_PORT_MAX 50100)/udp."
  log "Docker-published ports bypass ufw, so that outer firewall is the real second layer."
fi
