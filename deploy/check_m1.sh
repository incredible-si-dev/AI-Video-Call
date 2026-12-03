#!/usr/bin/env bash
# Milestone M1 acceptance checks. Run on the GPU VM after `deploy/standin up`.
#
#   deploy/check_m1.sh
#
# The services are not published, so each one is reached through its container IP on
# the compose network (the host can route to it). Exit status is the number of failures.
# Secrets are never printed.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
ENV_FILE="$ROOT/.env"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"

PASS=0
FAIL=0
ok() { printf '  PASS  %s\n' "$*"; PASS=$((PASS + 1)); }
bad() { printf '  FAIL  %s\n' "$*"; FAIL=$((FAIL + 1)); }
note() { printf '  info  %s\n' "$*"; }
section() { printf '\n== %s\n' "$*"; }

[[ -f $ENV_FILE ]] || { echo "error: $ENV_FILE not found, run sudo deploy/setup.sh first" >&2; exit 1; }
command -v docker >/dev/null 2>&1 || { echo "error: docker not found" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "error: python3 not found" >&2; exit 1; }

env_get() {
  local val
  val="$(grep -E "^$1=" "$ENV_FILE" | tail -n1 | cut -d= -f2- || true)"
  val="${val%$'\r'}"; val="${val#\"}"; val="${val%\"}"; val="${val#\'}"; val="${val%\'}"
  printf '%s' "$val"
}

# docker compose only needs these to parse the file.
TAILSCALE_IP="${TAILSCALE_IP:-$(env_get TAILSCALE_IP)}"
if [[ -z $TAILSCALE_IP ]] && command -v tailscale >/dev/null 2>&1; then
  TAILSCALE_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
fi
export TAILSCALE_IP="${TAILSCALE_IP:-127.0.0.1}"

dc() {
  docker compose --project-directory "$SCRIPT_DIR" --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "$@"
}

# svc_ip SERVICE: IPv4 of the running container on the compose network (empty if not running).
svc_ip() {
  local cid
  cid="$(dc ps -q "$1" 2>/dev/null | head -n1)"
  [[ -n $cid ]] || return 0
  docker inspect --format '{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}' "$cid" 2>/dev/null | awk '{print $1}'
}

# ------------------------------------------------------------------ service health endpoints
section "Container health"
declare -A IP
for svc in vllm searxng stt tts embed orchestrator avatar; do
  IP[$svc]="$(svc_ip "$svc")"
done
for svc in vllm searxng stt tts embed orchestrator; do
  cid="$(dc ps -q "$svc" 2>/dev/null | head -n1)"
  if [[ -z $cid ]]; then
    bad "$svc: container not running (deploy/standin up)"
    continue
  fi
  health="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$cid")"
  if [[ $health == healthy ]]; then ok "$svc: docker health = healthy"; else bad "$svc: docker health = $health"; fi
done
[[ -n ${IP[avatar]} ]] && note "avatar service is running (profile avatar)"

section "HTTP health endpoints"
check_get() { # name url
  local code
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$2" || true)"
  if [[ $code == 200 ]]; then ok "$1 -> $2 (200)"; else bad "$1 -> $2 (HTTP ${code:-none})"; fi
}
[[ -n ${IP[vllm]} ]] && check_get "vllm /health" "http://${IP[vllm]}:8000/health"
[[ -n ${IP[stt]} ]] && check_get "stt /healthz" "http://${IP[stt]}:9001/healthz"
[[ -n ${IP[tts]} ]] && check_get "tts /healthz" "http://${IP[tts]}:9002/healthz"
[[ -n ${IP[embed]} ]] && check_get "embed /healthz" "http://${IP[embed]}:9003/healthz"
[[ -n ${IP[orchestrator]} ]] && check_get "orchestrator /healthz" "http://${IP[orchestrator]}:8080/healthz"
[[ -n ${IP[searxng]} ]] && check_get "searxng /healthz" "http://${IP[searxng]}:8080/healthz"
[[ -n ${IP[avatar]} ]] && check_get "avatar /healthz" "http://${IP[avatar]}:9004/healthz"

# ------------------------------------------------------------------ vLLM: models, streaming, tool call
section "vLLM (OpenAI-compatible API)"
if [[ -z ${IP[vllm]} ]]; then
  bad "vllm container not running: skipping API checks"
else
  while IFS= read -r line; do
    case "$line" in
      PASS\ *) ok "${line#PASS }" ;;
      FAIL\ *) bad "${line#FAIL }" ;;
      *) note "$line" ;;
    esac
  done < <(python3 - "http://${IP[vllm]}:8000" <<'PY'
import json
import sys
import time
import urllib.request

base = sys.argv[1]
MODEL = "qwen3-32b-awq"


def post(payload, stream=False, timeout=120):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


# 1. /v1/models
try:
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        ids = [m["id"] for m in json.load(r)["data"]]
    print(("PASS" if MODEL in ids else "FAIL") + f" /v1/models lists {ids}")
except Exception as exc:
    print(f"FAIL /v1/models: {exc}")

# 2. streaming chat completion, thinking off
try:
    t0 = time.time()
    resp = post(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
            "max_tokens": 48,
            "temperature": 0.3,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    chunks, first, text, done = 0, None, "", False
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        delta = json.loads(data)["choices"][0].get("delta", {})
        piece = delta.get("content") or ""
        if piece and first is None:
            first = time.time() - t0
        if piece:
            chunks += 1
            text += piece
    thinking = text.lstrip().startswith("<think>")
    good = done and chunks >= 2 and not thinking
    print(
        ("PASS" if good else "FAIL")
        + f" streaming chat: {chunks} content chunks, first token {first or 0:.2f}s, [DONE]={done}, reply={text.strip()[:70]!r}"
    )
except Exception as exc:
    print(f"FAIL streaming chat: {exc}")

# 3. tool call (hermes parser): must come back as tool_calls
tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "search query"}},
                "required": ["query"],
            },
        },
    }
]
result = None
for attempt in (1, 2):
    try:
        with post(
            {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": "You must call the web_search tool for anything about current events."},
                    {"role": "user", "content": "What is the latest stable version of the Linux kernel right now?"},
                ],
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0,
                "max_tokens": 200,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ) as r:
            msg = json.load(r)["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if calls:
            args = json.loads(calls[0]["function"]["arguments"])
            result = f"tool_calls[0] = {calls[0]['function']['name']}({json.dumps(args)[:80]})"
            break
        result = f"no tool_calls (attempt {attempt}); content={str(msg.get('content'))[:60]!r}"
    except Exception as exc:
        result = f"error: {exc}"
print(("PASS" if result and result.startswith("tool_calls") else "FAIL") + f" tool call: {result}")
PY
  )
fi

# ------------------------------------------------------------------ SearXNG
section "SearXNG"
if [[ -z ${IP[searxng]} ]]; then
  bad "searxng container not running"
else
  count="$(curl -s --max-time 15 "http://${IP[searxng]}:8080/search?q=linux+kernel&format=json" \
    | python3 -c 'import sys, json; print(len(json.load(sys.stdin).get("results", [])))' 2>/dev/null || echo err)"
  if [[ $count =~ ^[0-9]+$ ]] && ((count > 0)); then
    ok "JSON search returned $count results"
  else
    bad "JSON search returned no results (got: $count). Engines may be blocked or json format disabled: deploy/standin logs searxng"
  fi
fi

# ------------------------------------------------------------------ VRAM
section "VRAM"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | sed 's/^/  /'
  total="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ $total =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]]; then
    free=$((total - used))
    if ((free >= 4096)); then ok "VRAM used ${used} MiB of ${total} MiB (${free} MiB headroom)"; else bad "only ${free} MiB VRAM headroom"; fi
  fi
  "$SCRIPT_DIR/standin" vram 2>/dev/null | sed -n '/GPU memory per process/,$p' | sed 's/^/  /'
else
  bad "nvidia-smi not found"
fi

# ------------------------------------------------------------------ exposure
section "Exposure"
public="$(docker ps --format '{{.Names}} {{.Ports}}' 2>/dev/null | grep -E '(0\.0\.0\.0|\[::\]|:::)[0-9]*:[0-9]+->' || true)"
if [[ -z $public ]]; then
  ok "no container publishes a port on all interfaces"
else
  bad "containers published on all interfaces: $(echo "$public" | awk '{print $1}' | tr '\n' ' ')"
fi
if [[ $TAILSCALE_IP != 127.0.0.1 ]]; then
  published="$(docker ps --format '{{.Ports}}' | grep -c "${TAILSCALE_IP}:8080->" || true)"
  if ((published > 0)); then ok "orchestrator published on $TAILSCALE_IP:8080"; else note "orchestrator not published on $TAILSCALE_IP:8080 (not started?)"; fi
else
  note "no Tailscale address found; skipped the published-address check"
fi

# ------------------------------------------------------------------ secrets hygiene
section "Secrets hygiene"
if git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  if git -C "$ROOT" ls-files --error-unmatch .env >/dev/null 2>&1; then
    bad ".env is tracked by git (git rm --cached .env)"
  else
    ok ".env is not tracked by git"
  fi
  if git -C "$ROOT" check-ignore -q .env; then ok ".env is git-ignored"; else bad ".env is not covered by .gitignore"; fi
else
  note "not a git checkout: skipped the tracking checks"
fi
mode="$(stat -c %a "$ENV_FILE" 2>/dev/null || echo ?)"
if [[ $mode == 600 ]]; then ok ".env mode is 600"; else note ".env mode is $mode (600 recommended)"; fi

leaks=0
if [[ -d $ROOT/config ]]; then
  # (a) literal values from .env that appear in config/ (names only are printed)
  while IFS='=' read -r key value; do
    value="${value%$'\r'}"
    [[ $key =~ (TOKEN|PASSWORD|SECRET|KEY)$ ]] || continue
    [[ ${#value} -ge 6 ]] || continue
    if grep -rqF -- "$value" "$ROOT/config" 2>/dev/null; then
      bad "value of $key from .env appears in config/"
      leaks=$((leaks + 1))
    fi
  done < <(grep -E '^[A-Z0-9_]+=' "$ENV_FILE")
  # (b) well-known secret shapes (matches are counted, not printed)
  pattern='[0-9]{8,10}:[A-Za-z0-9_-]{35}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{20,}|xox[abp]-[A-Za-z0-9-]{10,}|tskey-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----'
  n="$(grep -rEn -- "$pattern" "$ROOT/config" 2>/dev/null | wc -l)"
  if ((n > 0)); then bad "$n line(s) in config/ look like credentials (run: grep -rEn on config/ to locate)"; leaks=$((leaks + 1)); fi
  # (c) assignments such as password: "hunter2hunter2"
  n="$(grep -rEin -- '(password|passwd|secret|token|api[_-]?key)[a-z_]*[[:space:]]*[:=][[:space:]]*["'\'']?[A-Za-z0-9/+_.-]{12,}' "$ROOT/config" 2>/dev/null | wc -l)"
  if ((n > 0)); then bad "$n line(s) in config/ assign a long value to a secret-looking key"; leaks=$((leaks + 1)); fi
  ((leaks == 0)) && ok "no secret-looking values in config/"
else
  note "config/ not found"
fi

# ------------------------------------------------------------------ result
printf '\n== Result: %d passed, %d failed\n' "$PASS" "$FAIL"
exit "$FAIL"
