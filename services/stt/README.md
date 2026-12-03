# stt service

Speech-to-text for the stand-in bot: faster-whisper (CTranslate2) running `large-v3-turbo`.
Port 9001. aiohttp HTTP layer in `stt_service/server.py`; the only model-specific code is
`stt_service/backend.py`.

## API

- `GET /healthz` - 200 `{"status":"ok"}` once the model is loaded and warmed up; 503 while loading
  (`"loading"`) or if loading failed (`"failed"` plus the error).
- `POST /transcribe?language=en[&initial_prompt=...]` - body is raw little-endian int16 mono PCM at
  16 kHz. Returns `{"text", "language", "duration_s", "infer_ms"}`.
  400 for an odd byte count, bad language or over-long prompt; 413 over `STT_MAX_AUDIO_S`;
  503 before the model is loaded. An empty body returns empty text without touching the model.

Decoding: `beam_size=1`, `vad_filter=False` (the orchestrator already segmented the speech),
`condition_on_previous_text=False`. GPU calls are serialised with a lock.

## Environment

| Variable | Default | |
|---|---|---|
| `STT_MODEL_PATH` | `/models/stt/faster-whisper-large-v3-turbo` | CTranslate2 model directory (mounted read-only) |
| `STT_DEVICE` | `cuda` | `cpu` to run without a GPU |
| `STT_COMPUTE_TYPE` | `float16` | `int8_float16` or `int8` (use `int8` with `cpu`) |
| `STT_MAX_AUDIO_S` | `120` | request size cap |
| `STT_MAX_PROMPT_CHARS` | `500` | |
| `PORT` | `9001` | |
| `LOG_LEVEL` | `INFO` | logs are JSON, one object per line, on stdout |

## Tests

```
cd services/stt
python -m pytest -q
```

Needs only `aiohttp`, `numpy`, `pytest`, `pytest-asyncio`; the model is replaced by a stub.
