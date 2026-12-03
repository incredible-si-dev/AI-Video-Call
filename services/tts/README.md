# tts service

Streaming text-to-speech. Port 9002. Engines: `kokoro` (default, GPU) and `piper` (CPU).
aiohttp HTTP layer in `tts_service/server.py`; model-specific code is only
`tts_service/backend.py`; `tts_service/splitter.py` cuts text so the first audio is quick.

## API

- `GET /healthz` - 200 once the models are loaded and warmed up, 503 while loading or after a
  failed load.
- `GET /voices` - `{"default_engine", "engines": {name: {"sample_rate", "default_voice", "voices": [...]}}}`.
- `POST /synthesize` JSON `{"text": "...", "engine": optional, "voice": optional, "speed": optional}`
  returns a chunked `application/octet-stream` of raw little-endian int16 mono PCM, with the
  `X-Sample-Rate` header (Kokoro 24000; Piper from the voice's config, 22050 for lessac-medium).
  The response starts when the first audio exists. Long text is split at sentence boundaries,
  then at commas, so the first piece is short (about 120 characters). When the client
  disconnects, generation stops after the piece in progress and the model is released.
  400 for bad input (empty text, over `TTS_MAX_CHARS`, speed outside 0.5-2.0, unknown
  engine/voice), 500 if synthesis fails before any audio, 503 before the model is loaded.
  Requests are serialised on the GPU.

## Library versions and licences

- `kokoro` 0.9.4 (Apache-2.0), needs Python below 3.13 (the image uses the system Python 3.10).
  API used: `KModel(repo_id, config=<path>, model=<path>)`, `KPipeline(lang_code, repo_id, model=<KModel>)`,
  and calling the pipeline per piece with `voice=<path to voices/NAME.pt>`. Everything is loaded from
  `/models`, nothing is fetched at run time (the spaCy `en_core_web_sm` model misaki needs is
  installed at image build time).
- `piper-tts` 1.8.0 is the **GPL-3.0-or-later `piper1-gpl` fork** (OHF-Voice), not the archived MIT
  original `rhasspy/piper`. It is only used inside this container and reached over HTTP.
  API used: `PiperVoice.load(model_path, use_cuda=...)` and
  `voice.synthesize(text, syn_config=SynthesisConfig(length_scale=1/speed))`, one `AudioChunk`
  (`audio_int16_bytes`) per sentence. Piper runs on the CPU here (`use_cuda=False`), which
  avoids needing `onnxruntime-gpu`.

## Models layout (mounted read-only at /models)

```
/models/tts/kokoro/{config.json, kokoro-v1_0.pth, voices/*.pt}
/models/tts/piper/en/en_US/lessac/medium/en_US-lessac-medium.onnx (+ .onnx.json)
```

Piper voices are found by file name (any `*.onnx` under `TTS_PIPER_DIR`); the voice id is the name
without extension.

## Environment

| Variable | Default |
|---|---|
| `TTS_ENGINES` | `kokoro,piper` (drop one to skip loading it) |
| `TTS_DEFAULT_ENGINE` | `kokoro` |
| `TTS_KOKORO_DIR` / `TTS_KOKORO_VOICE` | `/models/tts/kokoro` / `af_heart` |
| `TTS_PIPER_DIR` / `TTS_PIPER_VOICE` | `/models/tts/piper` / `en_US-lessac-medium` |
| `TTS_DEVICE` | `cuda` (Kokoro; `cpu` works) |
| `TTS_MAX_CHARS` | `2000` |
| `PORT` | `9002` |
| `LOG_LEVEL` | `INFO` (JSON logs on stdout) |

## Tests

```
cd services/tts
python -m pytest -q
```

Needs only `aiohttp`, `numpy`, `pytest`, `pytest-asyncio`; the models are replaced by stubs.
