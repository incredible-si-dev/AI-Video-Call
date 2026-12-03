# AI stand-in call bot

A self-hosted AI that joins video calls in your place. It appears as a lip-synced avatar of your
face, speaks with a synthesized voice, and answers from your own code, documents and past
conversations. It always says it is an AI stand-in, and it never makes commitments for you.

It works with any call app (Zoom, Teams, Meet, Telegram Desktop) through a virtual camera and a
virtual microphone on your Windows PC. All AI runs on your own GPU server; nothing goes to cloud AI
services.

```
Windows PC (thin client)                         GPU server (all AI)
 call app ──speaker──► loopback capture ──audio──► VAD ► STT ► LLM (+ read-only tools) ► TTS ► avatar
 call app ◄─"CABLE Output" mic ◄── voice  ◄─┐                                               │
 call app ◄─"OBS Virtual Camera" ◄─ video ◄─┴──────────── WebRTC over Tailscale ◄────────────┘
```

## Repository

| Path | What it is |
|---|---|
| [orchestrator/](orchestrator/) | The server-side brain: call session, turn-taking, echo gate, conversation rules, tools, knowledge index, post-call summary, WebRTC server and the browser test page |
| [client/](client/) | Windows thin client: loopback capture, virtual camera and mic output, hotkeys, status window, read-only file agent |
| [config/](config/) | `bot.yaml` (behaviour), `system_prompt.md` (background), `style_examples.md` (tone) |
| [docs/protocol.md](docs/protocol.md) | Client ↔ server protocol, control messages, latency measurement, file agent API |
| [deploy/](deploy/) | GPU server stack: Docker Compose, idempotent `setup.sh`, pinned model manifest, `standin` control script, M1 acceptance checks (see [deploy/README.md](deploy/README.md)) |
| [services/](services/) | Model containers: speech-to-text (faster-whisper), text-to-speech (Kokoro, Piper fallback), embeddings (bge-m3), avatar (MuseTalk 1.5) |

## Rules that are enforced in code

These do not depend on the model behaving, and no configuration switches them off.

- **AI notice.** When the bot joins it speaks the greeting plus a fixed notice ("I'm …, an AI stand-in
  for …"). Nothing else is said before the notice finishes, and a participant cannot interrupt it. If
  mute or takeover cuts it short, it is spoken again in full. It is repeated when someone asks who or
  what they are talking to, when the re-disclose hotkey is pressed, and when the bot takes the call
  back after a takeover.
- **No commitments.** Every sentence is checked before it is spoken. Promises, agreements and
  deadlines are replaced with "I can't commit to that on …'s behalf, but I'll pass it on", and noted
  as a follow-up in the summary.
- **Privacy.** Secret files (`.env`, keys, credentials) are never indexed, and credential-looking
  text is redacted before it is indexed, shown to the model or spoken. Other people's chat messages
  are marked private, and the bot paraphrases them instead of quoting them. The call summary lists
  every file and page the bot opened.
- **Never silent.** If a lookup takes longer than 1.5 s, the bot says a short filler line. At 5 s it
  says the connection is fine. At 10 s it gives up and says you will follow up. The avatar keeps its
  idle animation the whole time.
- **Echo is not an interruption.** The bot learns the delay with which its own voice comes back
  through the call, and only real speech from someone else stops it mid-sentence.

## Running it locally (fake engines, no GPU)

Everything runs end to end with stand-in engines: an energy-based VAD, scripted speech-to-text, a
rule-based LLM, tone "speech" and a drawn face. This lets you try the conversation flow, rules,
tools and test page on any machine.

```powershell
py -3.11 -m venv .venv            # 3.11 or newer
.venv\Scripts\pip install -e "orchestrator[dev]"
cd orchestrator
..\.venv\Scripts\python -m standin.server --config ..\config\bot.yaml
# open http://127.0.0.1:8080, press "Connect and start", talk (with headphones) or type
```

Knowledge index (code, documents, chat exports):

```powershell
..\.venv\Scripts\python -m standin.knowledge sync   --config ..\config\bot.yaml
..\.venv\Scripts\python -m standin.knowledge search "how is the config loaded" --config ..\config\bot.yaml
```

Tests:

```powershell
cd orchestrator; ..\.venv\Scripts\python -m pytest -q
cd ..\client;    ..\.venv\Scripts\python -m pytest -q
```

The Windows client has its own setup guide in [client/README.md](client/README.md).

## Measuring latency

`python -m standin.bench` joins a running orchestrator over WebRTC, the same way the Windows
client does. It asks a list of spoken questions and reports, for each turn:

- the time from the end of the question to the first bot audio, as a participant hears it, with the median and p90 across turns
- the server's stage timings
- the video frame rate received

The call is marked as a test, so it is saved but never sent to Telegram or email and never added
to memory.

- **On the GPU server:** `deploy/standin bench` asks the questions in [config/bench_questions.txt](config/bench_questions.txt), spoken by the TTS service, and saves a JSON report under `DATA_DIR/bench/`.
- **Locally:** `..\.venv\Scripts\python -m standin.bench --wav-dir <folder of .wav questions>`

## Status

| Step | State |
|---|---|
| 1. Orchestrator, rules, tools, test page and Windows client on fake engines, with tests | Done. Hardware paths in the client (loopback, virtual camera, VB-Cable, hotkeys, window) are untested until run on a Windows PC with those devices. |
| M1. GPU server stack, setup script, models served | Written and statically checked (shell syntax, shellcheck, YAML, model downloader on a small subset). Not yet run on a GPU VM or in Docker. |
| M2. Real voice loop and knowledge tools | Code written and unit-tested against stand-ins (Silero, faster-whisper, vLLM, Kokoro/Piper, bge-m3 clients and services). Needs the GPU VM for real-model runs and latency numbers. |
| M3. MuseTalk avatar | Avatar service and orchestrator client written; contract checked end to end with the CPU test backend. MuseTalk itself has never run (needs the GPU VM and your reference video). |
| M4. End-to-end calls in Zoom and Telegram | Not started |
| M5. Tuning, documentation, handover | Not started |
