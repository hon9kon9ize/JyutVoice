# JyutVoice TTS API (CPU or GPU)

HTTP API of JyutVoice (Cantonese, with English words inside it): the text encoder, duration sampler and ProsodyCFM run in ONNX Runtime; the CosyVoice2 flow decoder and the HiFT
vocoder run in PyTorch, on the CPU (default) or a GPU (`DEVICE=cuda`, `PRECISION=bf16`; `docker/docker-compose.gpu.yml`), or in ONNX Runtime on the CPU (`DECODER_BACKEND=onnx`).
The voice is a preset voice named in `voice`, a custom voice registered through the API, or a reference clip sent with the request.

The API follows OpenAI's audio API (speech, custom voices, consents, models, errors, streaming); `/v1/audio/speech` also takes the fields of the SoulX-Podcast API.

**Calling the API? Read [API.md](API.md)**: the client-facing reference (every field, Jyutping input, streaming, errors, limits, examples). This page is for running it.

## Run it

```bash
python scripts/download_models.py                   # onnx_models/ and pretrained_models/ from Hugging Face
cp docker/.env.example docker/.env                  # set API_KEY (openssl rand -hex 32)
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml logs -f # "API started successfully!" once the models are loaded and warmed up (about a minute)
```

The weights are mounted, not baked into the image. Without Docker: `pip install -r api/requirements.txt` (plus torch, torchaudio and the WeTextProcessing fork, see `docker/Dockerfile`),
then `API_KEY=... uvicorn api.main:app` from the repository root.

## Endpoints

| | | |
|---|---|---|
| `GET /` | no key | name, version, status |
| `GET /health` | no key | `200` with the model facts, `503` while the models are not loaded |
| `GET /v1/models`, `/v1/models/{id}` | Bearer key | the one model |
| `POST /v1/audio/speech` | Bearer key | JSON in, audio out (mp3 streamed by default) |
| `POST`, `GET /v1/audio/voices`; `GET`, `DELETE /v1/audio/voices/{id}` | Bearer key | custom voices (and the list of preset ones) |
| `POST`, `GET /v1/audio/voice_consents`; `GET`, `POST`, `DELETE .../{id}` | Bearer key | consent recordings |
| `POST /v1/text/jyutping` | Bearer key | JSON in (text), JSON out (the Jyutping of every character) |

`Authorization: Bearer <API_KEY>`. The server refuses to start without a real `API_KEY` (not empty, not `changeme`/`dev`/`test`/`change-me*`/`*-dev-key`) unless
`REQUIRE_API_KEY=false`. Interactive docs: `/docs`.

## Settings

Environment variables, read in [config.py](config.py) (the defaults and the comments are there); `docker/.env.example` lists the ones docker compose passes on. The ones to set first:
`API_KEY`, `TORCH_NUM_THREADS` (the CPUs the container may use), `LENGTH_SCALE` (pace, default 1.15), `FLOW_STEPS` (10), `MAX_CHUNK_CHARS` (100), `CORS_ALLOWED_ORIGINS`.

`DECODER_BACKEND=onnx` runs the flow decoder and the vocoder in ONNX Runtime (CPU and fp32 only; `TORCH_NUM_THREADS` sets its threads too). It needs three graphs in `PRETRAINED_DIR`:
`python scripts/download_models.py --onnx-decoder`, or `pip install onnx && python scripts/export_onnx.py`.

## Preset voices

The names `voice` accepts come from folders laid out like `playground/voices`: a `voices.json` list beside the clips,

```json
[{"id": "narrator", "name": "Narrator", "file": "narrator.wav", "aliases": ["alloy"]}]
```

`VOICES_DIRS` (default `playground/voices,playground/voices.local`; a later folder replaces a voice with the same id). Put your own clips in `playground/voices.local/` (git-ignored): the API and the playground both read it. OpenAI's voice names stand for the shipped presets; `aliases` points a name at a voice of yours instead. The files are read at start (a speaker vector is computed on first use): **restart after changing them**. In Docker the compose files mount the checkout's `playground/` into the container; the image alone has `playground/voices`.

## Custom voices

`POST /v1/audio/voices` keeps one small JSON file per voice (its speaker vector and name, not the recording) in `VOICE_STORE_DIR`; consent recordings are kept there too, files readable by the server's user only. The compose files put it in the volume `voice-store`, which survives rebuilds; `docker compose down -v` **deletes it**. Back it up with:

```bash
docker cp jyutvoice-api:/app/voice_store ./voice_store.backup      # jyutvoice-api-gpu for the GPU container
```

There is one API key: everyone who has it can use and delete every custom voice. A consent recording is stored but not verified. `REQUIRE_VOICE_CONSENT=true` makes a consent compulsory for a new voice and refuses reference clips in speech requests; the playground sends reference clips, so its voices stop working on such a server.

## Files

`main.py` (routes, auth, CORS), `service.py` (model loading, request planning, chunking, synthesis, prompt cache, voices), `models.py` (request schema), `config.py` (settings),
`errors.py` (OpenAI-style error bodies), `formats.py` (mp3 / opus / aac / flac with ffmpeg), `voices.py` (preset voices, the custom voice and consent store), `audio.py` (WAV / PCM,
loudness), `text_split.py` (sentence and chunk splitting), `test_client.py` (a small client), `requirements.txt`. ffmpeg must be on the path. Tests:
`python -m pytest tests/test_api.py tests/test_openai_api.py`.
