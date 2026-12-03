# Client ↔ orchestrator protocol

One orchestrator, one call at a time. The Windows client and the browser test page speak
the same protocol. Everything runs over Tailscale; nothing is exposed publicly.

## 1. HTTP (orchestrator, default port 8080)

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | `{"status":"ok"}` when the process is up |
| GET | `/api/status` | Session state, engine names, latency statistics |
| POST | `/api/offer` | WebRTC signalling (below) |
| POST | `/api/knowledge/sync` | Start a knowledge re-sync; returns the report when done |
| GET | `/` | Browser test page |

### `/api/offer`

Request `{"sdp": "...", "type": "offer", "client": "windows" | "web"}`.
Response `{"sdp": "...", "type": "answer"}`.

The client is always the offerer and must add, before creating the offer:

- one **audio** transceiver, `sendrecv`: sends the call audio, receives the bot's voice;
- one **video** transceiver, `recvonly`: receives the avatar (25 fps);
- one ordered data channel labelled **`control`**.

No STUN/TURN servers are used (`iceServers: []`); both ends are on the tailnet.
A new offer replaces any existing peer connection. The call session survives a dropped
connection for `server.reconnect_grace_s`, so reconnecting within that time continues the same call.

Audio in both directions is Opus, 48 kHz. The bot's voice is mono.

## 2. Control channel

JSON text messages, one object per message, always with a `type`. Times are milliseconds.
Unknown types are ignored by both sides.

### Client → server

| type | fields | meaning |
|---|---|---|
| `start` | `test: bool` (optional) | Start the call session (or re-attach to the one still alive). A new session opens with the spoken AI notice. `test: true` (used by `standin.bench`) marks a test call: it is saved but never delivered by Telegram or email and never added to memory. |
| `stop` | – | End the call; the transcript and summary are produced and delivered. |
| `mute` | `on: bool` | Bot stops speaking at once and stays silent. It keeps listening and transcribing. |
| `takeover` | `on: bool` | `true`: the owner takes the call; the bot pauses. `false`: the bot resumes and re-announces itself. |
| `redisclose` | – | Repeat the AI notice now (or right after the current reply). |
| `ping` | `t0` (client clock) | Clock-offset probe. |
| `client_latency` | `turn: int`, `ms: number` | End-of-speech → first bot audio as measured at the client. |
| `inject_text` | `text` | Debug only: treat `text` as a finished participant utterance. |

### Server → client

| type | fields | meaning |
|---|---|---|
| `session` | `id`, `resumed: bool` | Reply to `start`. |
| `state` | `state`, `muted: bool`, `paused: bool` | `state` is one of `idle`, `listening`, `thinking`, `speaking`, `ended`, `error`. Sent on every change. |
| `pong` | `t0`, `t1` (server clock) | Reply to `ping`. |
| `turn_eos` | `turn: int`, `t` (server clock) | The participant's last speech sample for this turn, on the server clock. |
| `metrics` | `turn: int`, `stages: {name: ms}`, `eos_to_audio_ms` | Server-side timings for the turn. |
| `transcript` | `role` (`participant` \| `bot`), `text`, `kind` | Live transcript line (`kind`: `reply`, `filler`, `disclosure`, `decline`). |
| `error` | `message` | Something failed; `state` follows. |

### Clock offset and client-side latency

The client sends `ping {t0}` every few seconds and receives `pong {t0, t1}` at local time `t3`.
`offset = t1 - (t0 + t3) / 2` (server clock minus client clock); keep the sample with the lowest
round trip of the last eight.

For each `turn_eos {turn, t}` the client records the local time `t_audio` of the first
non-silent bot audio sample that arrives afterwards and reports
`client_latency.ms = (t_audio + offset) - t`. This is the figure the SOW's acceptance test uses,
and it includes the VAD silence wait.

## 3. PC file agent (Windows client, default port 8765)

Read-only HTTP server run by the Windows client, bound to its Tailscale address, so the
orchestrator can sync allowed folders into its knowledge index. Only `GET` exists.

Every request needs `Authorization: Bearer <PC_AGENT_TOKEN>`; otherwise `401`.

| Path | Response |
|---|---|
| `GET /v1/manifest` | `{"roots":[{"name":"notes","kind":"docs","files":[{"path":"sub/a.md","size":123,"mtime":1700000000.0}]}]}` |
| `GET /v1/file?root=<name>&path=<relative path>` | Raw file bytes (`application/octet-stream`) |

Rules the agent enforces, in the manifest and again on every file request:

- only roots listed in the client config; `kind` is `code`, `docs` or `chat`;
- `path` is relative, uses `/`, and after resolving symlinks must still be inside the root (`403` otherwise);
- secret files and ignored directories are never listed or served (`403`);
- only allowed extensions for the root's kind, and nothing above the size limit;
- a path that is not a regular file gives `404`.

## 4. Avatar service (GPU container `avatar`, port 9004, compose network only)

The orchestrator calls `idle_frame()` on every 40 ms tick, so it keeps the looped
reference video itself (as JPEG, decoded on demand). The service only sends back the
lip-synced face region of each frame. This keeps traffic to roughly 5–10 MB/s
at 25 fps instead of about 70 MB/s for raw 1280×720 frames.

The **cycle** is the reference clip played forward then backward (ping-pong), so it loops with no
jump. Frame `c` of the call is cycle frame `c mod N`.

### `GET /healthz`
Always `200` while the process is up: `{"status": "ok", "ready": bool, "backend": "musetalk" | "fake"}`.
`ready` turns true once the reference video is prepared (face boxes, latents, masks).
The first preparation of a new video can take minutes; it is cached on disk by video hash.

### `GET /v1/reference`
`503 {"ready": false, "progress": 0.0–1.0}` while preparing. When ready, `200`:

```json
{"version": "<hash of video + settings>", "fps": 25, "width": 1280, "height": 720,
 "frames": N, "boxes": [[x1, y1, x2, y2], ...]}
```

- `boxes` has N entries, in output pixels, with `x2`/`y2` exclusive.
- Each box is the region that a rendered patch replaces in that cycle frame.
- Every box lies inside the frame and is non-empty.

### `GET /v1/reference/frames/{i}.jpg`
The untouched cycle frame `i` (0 ≤ i < N) as a JPEG of `width`×`height`.

### `POST /v1/render?start_cycle=K&stream=S`
- **Request body:** mono 16 kHz int16 little-endian PCM. The length must be a multiple of 640 samples (40 ms), with at most 50 frames per request.
- **Success:** `200 application/octet-stream`, with headers `X-Frames: n` and `X-Reference-Version: <version>`.
  - The body is n = samples/640 patches concatenated.
  - Patch `j` is RGB uint8, row-major, shaped `(y2-y1, x2-x1, 3)` for the box of cycle frame `(K+j) mod N`.
  - It is already blended (face-parsing mask), so the orchestrator just pastes it into the frame.
- **Errors:** `400` for a bad length or parameters; `503` when not ready.
- **Audio context:**
  - The service keeps up to 1 s of the previous audio for stream `S`, and uses it as left context when `K` directly follows the last frame it rendered for `S` (mod N). Otherwise it resets.
  - There is no right context: the tail of each request is padded. This is a known lip-sync limitation and can be tuned in M5.
- **Version mismatch:** if the version differs from the one the orchestrator loaded, the orchestrator reloads the reference in the background.
