# AI stand-in: Windows client

Thin client for the AI stand-in call bot. It runs on your Windows PC, captures the audio of your call
app, streams it to the GPU server (the orchestrator) over WebRTC, and feeds the avatar video and the
synthesized voice that come back into a virtual camera and a virtual microphone, so any call app
(Zoom, Teams, Meet, Telegram Desktop) can use them. It can also run a small read-only file server so the
orchestrator can index folders you allow.

The bot always announces that it is an AI. There is no setting or hotkey to turn that off.

## Install

Requires Windows 10/11 and Python 3.11 or newer.

```powershell
cd client
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy config.example.yaml config.yaml    # then edit config.yaml
```

## Device setup (one time)

1. **Tailscale.** Install it on this PC and on the GPU server and log in to the same tailnet. Use the
   server's Tailscale IP in `server.url`, for example `http://100.64.0.10:8080`.
2. **OBS Virtual Camera.** Install OBS Studio, start it once, click "Start Virtual Camera" once and stop
   it (this registers the device), then close OBS. The client drives the virtual camera itself. In the
   call app pick the camera **OBS Virtual Camera**.
3. **VB-Cable.** Install VB-Audio Virtual Cable and reboot. The client plays the bot's voice into
   **CABLE Input**. In the call app pick the microphone **CABLE Output**.
4. **Speaker.** The call app must play to the device named in `audio.capture_device` (empty = Windows
   default output). The client records what that device plays, so you hear the call as usual.
   Do not play the call into CABLE Input (that would feed the bot's voice back to itself).

## Daily use

```powershell
.venv\Scripts\python -m standin_client --config config.yaml
```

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

## File agent

Enable `file_agent` in `config.yaml`, set `host` to this PC's Tailscale IP (`tailscale ip -4`), set a
`token` (or the `PC_AGENT_TOKEN` environment variable), and list the folders under `roots`. It is
read-only (GET only), needs `Authorization: Bearer <token>`, never serves secret files (keys, `.env`,
credentials, ...) or directories such as `.git` and `node_modules`, and only serves allowed file types
up to `max_file_mb`. It refuses to start with an empty token. Run it alone with:

```powershell
.venv\Scripts\python -m standin_client.fileagent --config config.yaml
```

`standin_client/fileagent/exclude.py` is a copy of `orchestrator/standin/knowledge/secrets.py`; keep them in sync.

## Troubleshooting

- **"loopback capture" error in the window:** `audio.capture_device` matched no device. Leave it empty
  or use part of the name shown in Windows sound settings (Output).
- **"audio output" error:** VB-Cable is not installed, or `audio.output_device` does not match.
- **"virtual camera" error:** OBS Virtual Camera is not registered (see device setup), or another
  program is using it.
- **Bot hears nothing:** the call app is not playing to the captured device.
- **Echo or the bot hears itself:** the call app plays to CABLE Input, or its speaker is the cable.
- **Hotkeys do nothing:** another program may own the combination; change it in `hotkeys:`.
- **Stuck on "reconnecting":** check Tailscale is up and `server.url` is reachable
  (`curl http://<ip>:8080/healthz`).
- **Tests:** `..\.venv\Scripts\python.exe -m pytest -q` from this folder (no hardware needed).
