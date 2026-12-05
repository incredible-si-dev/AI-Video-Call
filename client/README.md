# AI stand-in: Windows client

Thin client for the AI stand-in call bot. It runs on your Windows PC, captures the audio of your call
app, streams it to the GPU server (the orchestrator) over WebRTC, and feeds the avatar video and the
synthesized voice that come back into a virtual camera and a virtual microphone, so any call app
(Zoom, Teams, Meet, Telegram Desktop) can use them. It also pushes the PC folders you allow to the server
so the bot can use them as knowledge.

The bot always announces that it is an AI. There is no setting or hotkey to turn that off.

The client reaches the GPU server over its **public IP**: HTTPS on port 443 (Caddy in front of the
orchestrator) for signalling and the API, and WebRTC media over UDP (default range 50000-50100). No VPN or
overlay network is needed. See `docs/protocol.md` for the contract.

## Install

Requires Windows 10/11 and **Python 3.13** (`py -3.13`). All pinned dependencies have cp313 win_amd64
wheels (or are pure Python), so nothing needs a compiler.

```powershell
cd client
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy config.example.yaml config.yaml    # devices, hotkeys, folders to sync
copy .env.example .env                  # server address and token
```

(No activation is needed when you call `.venv\Scripts\python` directly. To activate anyway:
`.venv\Scripts\Activate.ps1`.)

## Server address and token (`.env`)

The address and the token are never in `config.yaml`; they come from `client\.env` (gitignored) and from
real environment variables, which win over the file. Edit `.env`:

| Variable | Meaning |
|---|---|
| `STANDIN_SERVER_URL` | Required. `https://203.0.113.7` or `https://standin.example.com`. Plain `http://` is accepted only for `127.0.0.1` / `localhost` (local development). |
| `STANDIN_API_TOKEN` | Required. Sent as `Authorization: Bearer ...` on every `/api` request. Never shown or logged. |
| `STANDIN_TLS_CA` | Optional. Path to the PEM CA certificate for a server with a self-signed certificate. Empty = the Windows trust store (use this with a real domain name). Certificate verification is always on. |
| `TURN_URL`, `TURN_USERNAME`, `TURN_PASSWORD` | Optional TURN relay, see "Astrill VPN". |
| `STANDIN_ICE_INTERFACES` | Optional. Restrict WebRTC to local IPv4 addresses (comma-separated), or `auto` (the address Windows uses to reach the server). Empty = all adapters. See "Astrill VPN". |
| `PC_AGENT_TOKEN` | Only for the optional pull-mode file agent. |

Where to get them: on the GPU server, `deploy/setup.sh` prints the API token (and the path of the CA
certificate, if it created a self-signed one) when it finishes. To see the token again run
`deploy/standin token` on the server. Copy the token into `STANDIN_API_TOKEN`, and copy the CA file to
this PC and put its path into `STANDIN_TLS_CA`.

The client refuses to start, with a message, when the URL or the token is missing or the URL is plain
http to a non-local host. The status window shows the server host only. If the server answers 401 the
window says "server rejected the token"; fix `.env` and restart (the client only retries every minute
meanwhile). `python -m standin_client --env path\to\.env` uses another file.

An old `config.yaml` with `server: url:` is rejected with an explanatory message: delete that section.

## Device setup (one time)

Already installed on this PC: OBS Studio + Virtual Camera, VB-Cable, Telegram Desktop.

1. **OBS Virtual Camera.** Start OBS once, click "Start Virtual Camera" and stop it (this registers the
   device), then close OBS. The client drives the virtual camera itself.
2. **VB-Cable.** The client plays the bot's voice into **CABLE Input**.
3. **In the call app, pick the virtual devices:**
   - **Telegram Desktop:** Settings > Advanced > Voice and Video (or in the call window, the settings
     gear): Camera = **OBS Virtual Camera**, Microphone = **CABLE Output**. Speakers = your normal
     speakers or headset, not CABLE.
   - **Zoom:** Settings > Video > Camera = **OBS Virtual Camera**; Settings > Audio > Microphone =
     **CABLE Output** (switch off "Automatically adjust microphone volume"), Speaker = your normal
     speakers or headset.
4. **Speaker.** The call app must play to the device named in `audio.capture_device` (empty = Windows
   default output). The client records what that device plays, so you hear the call as usual.
   Do not play the call into CABLE Input (that would feed the bot's voice back to itself).

## Daily use

```powershell
.venv\Scripts\python -m standin_client --config config.yaml
```

(`.env` is read from the client folder.)

Join your call in the call app (microphone CABLE Output, camera OBS Virtual Camera), then press
**Start bot**. The bot opens with its spoken AI notice. **Stop bot** ends the call and the server
produces the transcript and summary. If the connection drops, the client reconnects with backoff
(1, 2, 4, 8, then every 15 s) and re-attaches to the same call.

The window shows the connection, the bot state (listening / thinking / speaking), whether you are
muted or have taken over, any error, and the latency of the last turn plus median and p90 as measured
at this PC, together with the server's stage timings.

`python -m standin_client --no-ui` runs without the window (Ctrl+C quits).

## Hotkeys

| Default | Action |
|---|---|
| `Ctrl+Alt+M` | Mute / unmute the bot. Its audio is silenced locally at once, then the server is told. |
| `Ctrl+Alt+T` | Take over / hand back |
| `Ctrl+Alt+D` | Re-disclose: the bot repeats its AI notice |

Change them in `hotkeys:` (pynput syntax). Hotkeys are global, so they work while the call app has focus.

## Takeover

Press the takeover hotkey (or button) when you want to speak yourself. The bot pauses; the bot's voice
and avatar are no longer forwarded. If `takeover.mic_device` and `takeover.webcam_index` are set, your
real microphone and webcam are passed through to CABLE Input and the virtual camera, so the call app
needs no device changes. Hand back with the same hotkey; the bot resumes and re-announces itself.

If you leave them empty, the client outputs silence and a dark frame during takeover. Then switch the
call app's microphone and camera to your real devices when you take over, and back to CABLE Output and
OBS Virtual Camera when you hand back.

## PC folders sync

List the folders the bot may learn from under `pc_sync.roots` in `config.yaml` (name, path, kind =
`code`, `docs` or `chat`). The client **pushes** them to the server (docs/protocol.md section 3): it sends
a manifest, uploads only the files the server needs (one at a time, to be gentle on the uplink), then asks
the server to commit and re-index. It runs a few seconds after start-up, every
`pc_sync.interval_minutes` (default 30; `0` = only the button) and when you press **Sync PC folders** in
the status window. It runs in the background and does not touch the call audio or video. The window shows
the time, number of files sent and any errors of the last sync.

Secret files (keys, `.env`, credentials, ...), directories such as `.git` and `node_modules`, other file
types and files above `pc_sync.max_file_mb` are never sent; the client checks again before each upload,
even if the server asks for the file. `standin_client/fileagent/exclude.py` is a copy of
`orchestrator/standin/knowledge/secrets.py`; keep them in sync.

### Optional pull mode (file agent)

For when a private network (Tailscale or WireGuard) is back: set `file_agent.enabled: true` and `host` to
this PC's address on that network, and put `PC_AGENT_TOKEN` in `.env`. The server then pulls the same
`pc_sync.roots` folders from this read-only HTTP agent (`knowledge.pc_agent.url` on the server). It is off
by default, needs the bearer token, never serves secret files, and **refuses to start on anything except
loopback or a private address** (10/8, 172.16/12, 192.168/16, link-local, 100.64/10); `0.0.0.0` and public
addresses are rejected. Run it alone with:

```powershell
.venv\Scripts\python -m standin_client.fileagent --config config.yaml
```

## Astrill VPN

The client talks to the server's public IP, so the VPN is in the path. Test a call with Astrill **ON** and
again with it **OFF** (check the latency figures in the window). If the call connects but there is no
media, or WebRTC fails with the VPN ON, the server will get a TURN server (coturn); then add to `.env`
`TURN_URL=turn:<server>:3478`, `TURN_USERNAME` and `TURN_PASSWORD`. The server also lists TURN in its
answer and the client uses it on the next reconnect. If the VPN's own app has a split-tunnel option, you
can also exclude the client (`python.exe`) from it.

By default WebRTC uses every network adapter, including the VPN's virtual one. With Astrill ON, try both
variants: the default (all adapters), and `STANDIN_ICE_INTERFACES=<your physical NIC's IPv4 address>`
(`ipconfig` shows it; `auto` picks the adapter Windows routes to the server, which may be the VPN's).

## Troubleshooting

- **"loopback capture" error in the window:** `audio.capture_device` matched no device. Leave it empty
  or use part of the name shown in Windows sound settings (Output).
- **"audio output" error:** VB-Cable is not installed, or `audio.output_device` does not match.
- **"virtual camera" error:** OBS Virtual Camera is not registered (see device setup), or another
  program is using it.
- **Bot hears nothing:** the call app is not playing to the captured device.
- **Echo or the bot hears itself:** the call app plays to CABLE Input, or its speaker is the cable.
- **Hotkeys do nothing:** another program may own the combination; change it in `hotkeys:`.
- **Stuck on "reconnecting":** check `STANDIN_SERVER_URL` is reachable
  (`curl https://<server>/healthz`; add `--cacert <your CA file>` for a self-signed server).
- **"server rejected the token":** `STANDIN_API_TOKEN` in `.env` does not match the server's; see
  `deploy/standin token` on the server.
- **Certificate errors in the window:** with a self-signed server, set `STANDIN_TLS_CA` to its CA file.
- **Connects but no media:** UDP 50000-50100 is blocked on the way, or the VPN is interfering (see
  "Astrill VPN").
- **Tests:** `.venv\Scripts\python -m pytest -q` from this folder with the client venv (no hardware needed).
