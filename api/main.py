"""FastAPI application of the JyutVoice TTS API. The /v1 endpoints follow OpenAI's audio API (request fields, voices, errors, streaming); `/v1/audio/speech` also takes
the fields of the SoulX-Podcast API.

    GET  /                                  name, version, status
    GET  /health                            503 until the models are loaded
    GET  /v1/models[/{model}]               the one model
    POST /v1/audio/speech                   JSON in (text, Jyutping or SSML; a voice by name or a reference clip), audio out, streamed unless stream=false
    POST /v1/audio/voices                   a custom voice from a recording; GET lists presets and custom voices, GET / DELETE /{voice_id}
    POST /v1/audio/voice_consents           a consent recording; GET lists, GET / POST (rename) / DELETE /{consent_id}
    POST /v1/text/jyutping                  JSON in (text), JSON out: the Jyutping reading of every character, as the TTS would read it
"""
import logging
import time
from contextlib import asynccontextmanager

import anyio
from fastapi import Depends, FastAPI, File, Form, Header, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPBearer
from starlette.concurrency import run_in_threadpool

from api.config import config
from api.errors import ApiError, error_response, install_error_handlers
from api.formats import media_type
from api.models import ConsentUpdate, HealthResponse, JyutpingRequest, JyutpingResponse, SpeechRequest
from api.service import PromptCacheMiss, get_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

VERSION = "1.0.0"
MODEL = {"id": "jyutvoice", "object": "model", "created": 1795996800, "owned_by": "hon9kon9ize"}  # created: 2026-11-30


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting JyutVoice TTS API...")
    config.validate_runtime_security()
    logger.info("Loading models (%s)...", config.device)
    service = await run_in_threadpool(get_service)
    if not service.is_loaded():
        raise RuntimeError("Failed to load model")
    logger.info("API started successfully!")
    yield
    logger.info("API shutdown completed")


app = FastAPI(
    title="JyutVoice TTS API",
    description="Cantonese (and Cantonese-English code-mixed) text-to-speech with an OpenAI-compatible audio API.",
    version=VERSION,
    lifespan=lifespan,
)
install_error_handlers(app)

# CORS is off unless configured, as in the SoulX-Podcast API.
if config.cors_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.cors_allowed_origins),
        allow_credentials=config.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Prompt-Cache-Id", "X-Audio-Duration", "X-TTS-Model"],
    )


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    """A base64 reference clip makes the body large: refuse what is over MAX_REQUEST_BYTES before it is read."""
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > config.max_request_bytes:
        return error_response(413, f"request body is larger than {config.max_request_bytes} bytes", code="request_too_large")
    return await call_next(request)


# Declares the bearer scheme so /docs has an Authorize button; the check below reads the raw header (auto_error=False: documentation only).
_bearer_scheme = HTTPBearer(
    auto_error=False,
    description="API key as `Authorization: Bearer <key>`. Enforced when REQUIRE_API_KEY is true (the default); the key is API_KEY.",
)


def require_api_key(
    authorization: str | None = Header(default=None, include_in_schema=False),
    _bearer=Depends(_bearer_scheme),
) -> None:
    """Bearer-token guard of the /v1 endpoints."""
    if not config.require_api_key:
        return
    if not config.api_key:
        raise ApiError(500, "API_KEY is required but not configured")
    if authorization != f"Bearer {config.api_key}":
        raise ApiError(401, "Incorrect API key provided.", code="invalid_api_key")


@app.get("/", tags=["Health"])
async def root():
    return {"name": "JyutVoice TTS API", "version": VERSION, "status": "running", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    service = get_service()
    loaded = service.is_loaded()
    response = HealthResponse(status="healthy" if loaded else "unhealthy", model_loaded=loaded, version=VERSION, **(service.info() if loaded else {}))
    if not loaded:
        return JSONResponse(status_code=503, content=response.model_dump())
    return response


class ClosingStreamingResponse(StreamingResponse):
    """A streamed response that closes its generator when it is over, also when the client goes away in the middle: Starlette only stops reading it, and what it holds (an
    ffmpeg process blocked on a full pipe, and the thread feeding it) would stay until the garbage collector came across it."""

    def __init__(self, source, **kwargs):
        super().__init__(source, **kwargs)
        self._source = source

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):  # the request may be cancelled by now: the clean-up still runs
                await run_in_threadpool(self._source.close)


async def run_service(call, *args):
    """A call of the service off the event loop (blocking work called inline would hang /health while a stream holds the lock); its failures as API errors."""
    try:
        return await run_in_threadpool(call, *args)
    except ApiError:
        raise
    except PromptCacheMiss as e:
        raise ApiError(404, str(e), "prompt_cache_id", "prompt_cache_not_found")
    except ValueError as e:
        raise ApiError(400, str(e))
    except Exception as e:
        logger.error("request failed: %s", e, exc_info=True)
        raise ApiError(500, str(e))


@app.get("/v1/models", tags=["Models"])
async def list_models(_: None = Depends(require_api_key)):
    return {"object": "list", "data": [MODEL]}


@app.get("/v1/models/{model}", tags=["Models"])
async def retrieve_model(model: str, _: None = Depends(require_api_key)):
    if model != MODEL["id"]:
        raise ApiError(404, f"the model {model!r} does not exist (this server has {MODEL['id']!r}; /v1/audio/speech accepts any model name)", "model", "model_not_found")
    return MODEL


@app.post("/v1/audio/speech", tags=["Speech"])
async def openai_audio_speech(request: SpeechRequest, _: None = Depends(require_api_key)):
    """Text to speech.

    JSON in, audio bytes out. The voice is `voice` (a preset name or a custom voice), or a reference clip sent as base64 in `prompt_audio`; a clip's response carries a
    `Prompt-Cache-Id` header, which later requests may send as `prompt_cache_id` instead of the clip. The audio (mp3 unless `response_format` says otherwise) is streamed
    chunk by chunk while later chunks are still being synthesised; `stream=false` gives one complete file, `stream_format="sse"` server-sent events.
    Authentication: `Authorization: Bearer <key>` when REQUIRE_API_KEY is true.
    """
    service = get_service()
    context = await run_service(service.prepare_speech_context, request)
    plan = context["prepared"]
    fmt = request.output_format
    headers = {"X-TTS-Model": request.model}
    if context["prompt_cache_id"]:
        headers["Prompt-Cache-Id"] = context["prompt_cache_id"]
    if request.stream_format == "sse":
        return ClosingStreamingResponse(service.stream_speech_events(request, plan), media_type="text/event-stream", headers={**headers, "Cache-Control": "no-cache"})
    headers["Content-Disposition"] = f'attachment; filename="speech.{fmt}"'
    if request.streaming:
        return ClosingStreamingResponse(service.stream_speech_bytes(request, plan), media_type=media_type(fmt), headers=headers)
    t0 = time.time()
    content, seconds = await run_service(service.generate_speech, request, plan)
    headers["X-Audio-Duration"] = f"{seconds:.3f}"
    headers["X-Synthesis-Time"] = f"{time.time() - t0:.3f}"
    return Response(content=content, media_type=media_type(fmt), headers=headers)


async def read_upload(upload: UploadFile, field: str) -> bytes:
    limit = get_service().cfg.max_upload_bytes
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise ApiError(413, f"{field} is larger than {limit} bytes", field, "file_too_large")
    return data


@app.post("/v1/audio/voices", tags=["Voices"])
async def create_voice(
    name: str = Form(...), audio_sample: UploadFile = File(...), consent: str | None = Form(None), voice_type: str = Form("audio_sample", alias="type"),
    _: None = Depends(require_api_key),
):
    """A custom voice from a recording of at least 0.5 s (the first 30 s are used). Only its speaker vector is stored."""
    if voice_type != "audio_sample":
        raise ApiError(400, f"type {voice_type!r} is not supported: only audio_sample (a voice from a recording)", "type")
    sample = await read_upload(audio_sample, "audio_sample")
    return await run_service(get_service().create_voice, name, sample, consent)


@app.get("/v1/audio/voices", tags=["Voices"])
async def list_voices(_: None = Depends(require_api_key)):
    return {"object": "list", "data": await run_service(get_service().list_voices)}


@app.get("/v1/audio/voices/{voice_id}", tags=["Voices"])
async def retrieve_voice(voice_id: str, _: None = Depends(require_api_key)):
    return await run_service(get_service().get_voice, voice_id)


@app.delete("/v1/audio/voices/{voice_id}", tags=["Voices"])
async def delete_voice(voice_id: str, _: None = Depends(require_api_key)):
    return await run_service(get_service().delete_voice, voice_id)


@app.post("/v1/audio/voice_consents", tags=["Voices"])
async def create_voice_consent(name: str = Form(...), language: str = Form(...), recording: UploadFile = File(...), _: None = Depends(require_api_key)):
    data = await read_upload(recording, "recording")
    return await run_service(get_service().create_consent, name, language, data)


@app.get("/v1/audio/voice_consents", tags=["Voices"])
async def list_voice_consents(after: str | None = None, limit: int = Query(20, ge=1, le=100), _: None = Depends(require_api_key)):
    return await run_service(get_service().list_consents, after, limit)


@app.get("/v1/audio/voice_consents/{consent_id}", tags=["Voices"])
async def retrieve_voice_consent(consent_id: str, _: None = Depends(require_api_key)):
    return await run_service(get_service().get_consent, consent_id)


@app.post("/v1/audio/voice_consents/{consent_id}", tags=["Voices"])
async def update_voice_consent(consent_id: str, request: ConsentUpdate, _: None = Depends(require_api_key)):
    return await run_service(get_service().rename_consent, consent_id, request.name)


@app.delete("/v1/audio/voice_consents/{consent_id}", tags=["Voices"])
async def delete_voice_consent(consent_id: str, _: None = Depends(require_api_key)):
    return await run_service(get_service().delete_consent, consent_id)


@app.post("/v1/text/jyutping", response_model=JyutpingResponse, tags=["Text"])
async def text_to_jyutping(request: JyutpingRequest, _: None = Depends(require_api_key)):
    """Text to Jyutping: the readings of the TTS front end (number and date reading-out, word segmentation for polyphones, colloquial corrections).

    Returns one token per Chinese character (`kind` zh, with its `jyutping`), English word (`en`, no Jyutping), typed syllable (`jyutping`) and mark, and the whole as one line
    (`jyutping`) that can be sent back as the `input` of /v1/audio/speech to say exactly that. Authentication as for the speech endpoint.
    """
    return await run_service(get_service().to_jyutping, request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host=config.host, port=config.port, log_level="info")
