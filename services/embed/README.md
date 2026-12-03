# embed service

Dense embeddings with bge-m3 for the knowledge index. Port 9003. aiohttp HTTP layer in
`embed_service/server.py`; the only model-specific code is `embed_service/backend.py`.

**Library choice: sentence-transformers.** The knowledge index only needs the dense vector, and
sentence-transformers loads the bge-m3 checkpoint directory directly (CLS pooling + normalisation
come from the model's own config). FlagEmbedding would add the sparse and ColBERT outputs that
nothing here uses, and another dependency tree.

## API

- `GET /healthz` - 200 once loaded and warmed up, 503 while loading or after a failed load.
- `POST /embed` `{"texts": ["...", ...]}` returns
  `{"id": "bge-m3", "dim": 1024, "vectors": [[...], ...]}` with L2-normalised rows (the server
  re-normalises, so the property does not depend on the backend).
  400 for a malformed body, more than `EMBED_MAX_TEXTS` texts, or a text over `EMBED_MAX_CHARS`
  characters; 503 before the model is loaded. Requests are split into `EMBED_BATCH_SIZE` batches
  internally; model calls are serialised.

The orchestrator's knowledge index wipes itself when the embedder id changes, so switching from the
hash stand-in to `bge-m3` rebuilds the index (intended).

## Environment

| Variable | Default |
|---|---|
| `EMBED_MODEL_PATH` | `/models/embed/bge-m3` |
| `EMBED_DEVICE` | `cuda` (`cpu` works) |
| `EMBED_FP16` | `1` |
| `EMBED_BATCH_SIZE` | `32` |
| `EMBED_MAX_TEXTS` | `256` |
| `EMBED_MAX_CHARS` | `20000` |
| `EMBED_MAX_SEQ_LENGTH` | `512` (tokens; longer text is truncated by the tokenizer) |
| `PORT` | `9003` |
| `LOG_LEVEL` | `INFO` (JSON logs on stdout) |

## Tests

```
cd services/embed
python -m pytest -q
```

Needs only `aiohttp`, `numpy`, `pytest`, `pytest-asyncio`; the model is replaced by a stub.
