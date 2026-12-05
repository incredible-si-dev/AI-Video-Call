# Third-party components and licences

Status of the components the GPU stack (`deploy/`, `services/`) pulls in. "Checked" means read from the
upstream repository metadata or model card on 2026-12-02 (GitHub API, Hugging Face API). That is a
pointer, not legal advice: confirm anything commercial yourself. Items marked **UNVERIFIED** could not be
confirmed from a primary source.

Nothing here is redistributed in this repository: code is installed from upstream packages and images,
and model weights are downloaded onto the server by `deploy/setup.sh`.

## Code and runtime

| Component | Version used | Licence | Status / notes |
|---|---|---|---|
| vLLM | image `vllm/vllm-openai:v0.32.0-cu129` | Apache-2.0 | Checked (GitHub). The image also contains NVIDIA CUDA components under NVIDIA's licences. |
| SearXNG | image `searxng/searxng:2026.12.1-21ec6283b` | **AGPL-3.0** | Checked (GitHub). Run **unmodified** as a separate container; only `deploy/searxng/settings.yml` (configuration) is mounted. The orchestrator talks to it over HTTP. If the SearXNG source is ever modified and users interact with it over a network, AGPL section 13 requires offering them the modified source. |
| faster-whisper | pip, in `services/stt` | MIT | Checked (GitHub). |
| Silero VAD (code) | tag `v6.3` | MIT | Checked (GitHub). |
| Kokoro (`kokoro` pip package) | 0.9.4 per `services/tts/README.md` | Apache-2.0 | Package licence checked (GitHub, `hexgrad/kokoro`); version taken from the service README. |
| Piper runtime (`piper-tts`) | 1.8.0 per `services/tts/README.md` | **GPL-3.0-or-later** (the `OHF-Voice/piper1-gpl` fork) | Repo licence checked (GitHub). The archived original `rhasspy/piper` was MIT; the stack uses the GPL fork, per the TTS service README. It runs only inside its own container and is reached over HTTP, and it is not distributed by this project. If the container image is ever handed to a third party, the GPL source obligations apply to that image. |
| aiortc | orchestrator dependency | BSD-3-Clause | **UNVERIFIED** (indicative per the SOW, not re-checked). |
| MuseTalk (code) | 1.5, commit `c7513c27150a86d8c11222a5058940269fd06196` of `TMElyralab/MuseTalk`, cloned onto `PYTHONPATH` in `services/avatar/Dockerfile` (not modified, not redistributed) | MIT | Checked (GitHub licence API reports MIT, and `LICENSE.txt` on the Hub). `services/avatar/avatar_service/backend.py` calls its functions and mirrors the structure of `scripts/realtime_inference.py`; that is derived from MIT code and keeps the upstream attribution in its docstring. |
| mmpose 1.1.0, mmdet 3.1.0, mmcv 2.0.1, mmengine 0.10.4 (DWPose runtime for MuseTalk) | pip, in `services/avatar` | Apache-2.0 | Checked (PyPI metadata of the pinned versions). |
| torch 2.0.1, torchvision 0.15.2 (avatar image) | pip (CUDA 11.8 wheels) | BSD-3-Clause | Torch checked (PyPI metadata); the wheels also bundle NVIDIA CUDA/cuDNN libraries under NVIDIA's licences. |
| diffusers 0.30.2, transformers 4.39.2 (avatar image) | pip | Apache-2.0 | Checked (PyPI metadata). |
| librosa 0.11.0, chumpy 0.70 (avatar image) | pip | ISC, MIT | Checked (PyPI metadata). |
| S3FD face-detector weights `s3fd-619a316812.pth` | `https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth`, baked into the avatar image at build time (sha256 `619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543`) | **UNVERIFIED** | MuseTalk loads it for face detection (its README acknowledgements credit S3FD). The `face-alignment` code that hosts the link is BSD-3-Clause (GitHub), but no licence statement for this weight file was found and the terms of its training data were not reviewed. See flag 3 below. |
| Docker Engine, NVIDIA Container Toolkit | installed on the VM from vendor apt repos | Apache-2.0 / Apache-2.0 | **UNVERIFIED** here (well known, not re-checked). Not redistributed. |
| Caddy (HTTPS reverse proxy) | `caddy:2.11.9-alpine` image | Apache-2.0 | **UNVERIFIED** here (well known, not re-checked). Not redistributed. |

## Model weights

| Model | Source | Licence | Status / notes |
|---|---|---|---|
| Qwen3-32B-AWQ | `Qwen/Qwen3-32B-AWQ` | Apache-2.0 | Checked: the AWQ repository's own card and `LICENSE` file say Apache-2.0. |
| faster-whisper large-v3-turbo (CTranslate2) | `dropbox-dash/faster-whisper-large-v3-turbo` (renamed from `mobiuslabsgmbh/...`; this is the repo faster-whisper's `large-v3-turbo` alias resolves to) | MIT | Checked: card of the conversion says MIT; the upstream `openai/whisper-large-v3-turbo` card also says MIT. |
| Kokoro-82M | `hexgrad/Kokoro-82M` | Apache-2.0 | Checked: card says Apache-2.0. The model's training data and the voices are described on the card (`VOICES.md`, `DONATE.md`); not audited beyond that. |
| Piper voice `en_US-lessac-medium` | `rhasspy/piper-voices` | Repo tagged MIT; **voice data licence is separate** | The model card points to the Blizzard 2013 Lessac dataset licence (cstr.ed.ac.uk), which is a bespoke licence granted per user, with its own terms on the "materials". Whether it permits the Client's use of a voice trained on that data **must be checked by the Client before commercial use**. Other piper voices carry different licences. |
| bge-m3 | `BAAI/bge-m3` | MIT | Checked (Hub). |
| Silero VAD model | `snakers4/silero-vad` `v6.3` `silero_vad.onnx` | MIT | Checked (repo licence). |
| MuseTalk 1.5 (`musetalkV15`) | `TMElyralab/MuseTalk` | MIT | Checked: `NOTICE` says the 1.5 model is MIT, **and** that the weights were trained on HDTF and private data: "communicate with the HDTF owner about commercialization issues". Treat commercial use as open until cleared. |
| sd-vae-ft-mse | `stabilityai/sd-vae-ft-mse` | MIT per the card and MuseTalk's `NOTICE` | Checked. |
| whisper-tiny (MuseTalk audio features) | `openai/whisper-tiny` | Apache-2.0 per the Hub card (MuseTalk's `NOTICE` lists whisper as MIT) | Card checked; the two sources differ in naming, both permissive. |
| DWPose (`dw-ll_ucoco_384.pth`) | `yzd-v/DWPose` | Apache-2.0 per the Hub card | Card checked; the checkpoint was trained on COCO-derived data (COCO terms not reviewed). |
| SyncNet (`latentsync_syncnet.pt`) | `ByteDance/LatentSync` | CreativeML OpenRAIL++ | Checked: the card says `openrail++`. This licence carries **use-based restrictions** that must be passed on, including limits on impersonation and deceptive use; review them against the SOW's acceptable-use section. |
| face-parse-bisent (`79999_iter.pth`) | Google Drive file linked from the MuseTalk README (originates from `zllrunning/face-parsing.PyTorch`) | MIT for the project per MuseTalk's `NOTICE` | **UNVERIFIED** for the file itself: it is hosted on Google Drive, no checksum available, and the training data (CelebAMask-HQ) has its own non-commercial research terms that were not reviewed. |
| resnet18 (`resnet18-5c106cde.pth`) | torchvision weights, download.pytorch.org | BSD-3-Clause (torchvision); trained on ImageNet | **UNVERIFIED** for ImageNet-derived weight terms. |

## Flags to raise with the Client

1. **SearXNG (AGPL-3.0)**: fine while unmodified and run as its own service.
2. **Piper**: the GPL-3.0 fork is in use, and the lessac voice depends on a separate dataset licence.
3. **MuseTalk bundle**: MIT headline licence, but HDTF training-data caveat, OpenRAIL++ SyncNet, and a face-parsing
   checkpoint of unclear provenance. Decide on commercial use before M3 goes live. The S3FD face-detector weights
   (fetched at avatar image build time) have no licence statement either.
4. XTTS-v2 (Coqui Public Model License) and F5-TTS weights (likely non-commercial) are **not** part of M1 and not fetched.
