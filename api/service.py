"""The TTS service behind the API: the exported ONNX acoustic model (CPU), the CosyVoice2 flow decoder and HiFT vocoder (PyTorch on the CPU or a GPU: DEVICE, PRECISION;
or ONNX Runtime on the CPU: DECODER_BACKEND=onnx), and the CAMPPlus speaker model (CPU).

Same division of work as the SoulX-Podcast service: `prepare_speech_context` does what can fail on bad input (voice, text front end) so that the HTTP layer can answer
400/404 before any audio is sent, `generate_speech` returns the whole file, `stream_speech_bytes` / `stream_speech_events` yield it as it is made. One synthesis at a time (a
lock): the decoder and the vocoder already use all the cores (or the whole GPU) they are given.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cached_property
from typing import Dict, Iterator, List, Optional, Tuple, Union
from urllib.parse import unquote, urlparse

import numpy as np
import torch  # before onnxruntime (see infer.py)

from api.audio import CEILING, SAMPLE_RATE, apply_level, decode_audio, level_gain, tensor_to_pcm16_bytes
from api.config import APIConfig, config
from api.errors import ApiError, error_body
from api.formats import encode, encode_stream
from api.models import JyutpingRequest, SpeechRequest, VoiceRef
from api.text_split import split_text
from api.voices import PresetVoices, VoiceStore, consent_object, voice_object
from jyutvoice.text.events import EVENT_RE, Event, has_events, split_events
from jyutvoice.text.jyutping_input import first_foreign_token, only_jyutping, split_runs
from jyutvoice.text.jyutping_output import jyutping_string, text_readings
from jyutvoice.text.ssml import MAX_RATE, MIN_RATE, Pause, Speech, is_ssml, parse_ssml, plain_text
from jyutvoice.text.symbols import symbol_to_id
from jyutvoice.utils.compiled_decoder import DEFAULT_BUCKETS, CompiledCFMDecoder
from jyutvoice.utils.event_library import EventLibrary
from jyutvoice.utils.onnx_infer import extract_spk_embedding, load_decoder_and_vocoder, prepare_text, synthesise_wave, to_16k_mono
from jyutvoice.utils.onnx_synth import OnnxAcousticModel, load_session, text_tokens

logger = logging.getLogger(__name__)

_DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}  # PRECISION -> the autocast dtype (None: no autocast)

# The text front end (WeTextProcessing, the pydips segmenter, g2p) runs in the request thread pool and is not thread-safe: pydips's native segmenter segfaults (exit 139, the
# whole server) when two threads segment at once. It takes ~10 ms, so taking turns costs nothing; the synthesis has its own lock.
_FRONTEND_LOCK = threading.Lock()

_VOCODER_UNLIMITED = 100.0  # HiFT clamps its output to +-audio_limit (0.99); for some voices it would be 1.2-1.3 x full scale, which that clamp flattens

_DATA_URI = re.compile(r"^data:[^,;]*(?:;[^,;=]+=[^,;]*)*;base64,", re.IGNORECASE)


def _in_phrase(text: str, i: int) -> bool:
    """The space at `i` is inside an English phrase (ASCII letters or digits on both sides): not a place to cut."""
    return 0 < i < len(text) - 1 and text[i - 1].isascii() and text[i - 1].isalnum() and text[i + 1].isascii() and text[i + 1].isalnum()


class PromptCacheMiss(LookupError):
    """prompt_cache_id names no voice in the cache (never sent, or evicted): the client sends prompt_audio again."""


_CACHE_KEY = re.compile(r"^pc_[0-9a-f]{32}$")  # what _voice mints: anything else can never name a file


@dataclass
class Chunk:
    text: str  # the prepared (normalised, word-segmented) text
    tokens: Dict[str, np.ndarray]
    length_scale: Optional[float] = None  # from SSML <prosody rate>; None: the plan's
    volume_db: float = 0.0  # from SSML <prosody volume>: a gain applied after the levelling
    pause_ms: int = 0  # silence after this chunk's speech (SSML <break>)
    events_before: List[str] = field(default_factory=list)  # event tags (<laugh> ...) put ahead of the chunk's first sound
    events_after: List[str] = field(default_factory=list)  # event tags put behind the chunk's last sound (where the tag stood in the text)


@dataclass
class SpeechPlan:
    chunks: List[Chunk]
    spk_embed: torch.Tensor  # (1, 192), L2-normalised x-vector, on the CPU
    c: torch.Tensor  # the flow decoder's speaker conditioning, on the decoder's device
    seed: int
    flow_steps: int
    length_scale: float
    dp_temperature: float
    dp_pause_temperature: float
    prosody_temperature: float
    use_prosody: bool = True
    prosody_strength: float = 0.75
    min_e_nucleus: int = 0  # 0 = off: floor (frames) for the nucleus of `e` before ng / k (onnx_synth.e_nucleus_indices)
    trim_edges: bool = True  # silence the decoder's noise floor in the pad frames at both ends of every chunk (jyutvoice.utils.edge_trim)
    level_dbfs: Optional[float] = None  # speech RMS to level the output to; None leaves the vocoder's own level (limited at CEILING)
    gain: Optional[float] = None  # set by the first chunk, used by all of them
    lead_ms: int = 0  # silence before the first chunk (an SSML <break> that comes first)


def _split_prepared(text: str, tokens_of, max_tokens: int) -> List[Tuple[str, Dict[str, np.ndarray]]]:
    """`text` (word-segmented) as pieces whose token arrays fit the text encoder: cut at the word break nearest to the middle, recursively. English phrases stay whole."""
    tokens = tokens_of(text)
    if tokens["x"].shape[1] <= max_tokens:
        return [(text, tokens)]
    breaks = [m.start() for m in re.finditer(" ", text) if not _in_phrase(text, m.start())]
    if not breaks:
        raise ValueError(f"a stretch of text without any word break gives {tokens['x'].shape[1]} tokens, more than the model takes ({max_tokens}); add punctuation or spaces")
    cut = min(breaks, key=lambda i: abs(i - len(text) / 2))
    return _split_prepared(text[:cut].strip(), tokens_of, max_tokens) + _split_prepared(text[cut:].strip(), tokens_of, max_tokens)


class TTSService:
    events: Optional[EventLibrary] = None  # real event sounds for <laugh> <throat> ...; set by _load when the model directory has them

    def __init__(self, cfg: APIConfig = config):
        self.cfg = cfg
        if cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"DEVICE={cfg.device} but CUDA is not available here (run the GPU image with --gpus, docker/docker-compose.gpu.yml, or set DEVICE=cpu)")
        self.device = torch.device(cfg.device)
        self._lock = threading.Lock()  # one synthesis at a time
        self._cache: "OrderedDict[str, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._loaded = False
        self._load()

    # ---- loading ------------------------------------------------------------------------------------------------------------------------------------

    def _load(self) -> None:
        cfg = self.cfg
        if cfg.torch_threads > 0:
            torch.set_num_threads(cfg.torch_threads)
        t0 = time.time()
        self.acoustic = OnnxAcousticModel(cfg.onnx_dir, threads=cfg.onnx_threads)
        self.events = EventLibrary.maybe_load(cfg.events_dir or os.path.join(cfg.onnx_dir, "events"))
        logger.info("event library: %s", ", ".join(f"{t} x{len(self.events.events[t])}" for t in self.events.tags) if self.events else "none (event tags are rejected)")
        m = self.acoustic.manifest
        logger.info(
            "acoustic model: %s duration model, ProsodyCFM %s, max %d tokens, exported from %s",
            self.acoustic.dp_kind, "yes" if self.acoustic.has_prosody else "no", self.acoustic.max_tokens, m.get("name"),
        )  # fmt: skip
        self.decoder, self.spk_affine, self.hift = load_decoder_and_vocoder(cfg.decoder_config, cfg.decoder_backend, cfg.pretrained_dir, self.device, threads=cfg.torch_threads)
        self.compiled_decoder = self.device.type == "cuda" and cfg.decoder_backend == "torch" and cfg.compile_decoder
        if self.compiled_decoder:
            buckets = tuple(int(b) for b in cfg.compile_buckets.split(",") if b.strip()) or DEFAULT_BUCKETS
            self.decoder = CompiledCFMDecoder(self.decoder, _DTYPES[cfg.precision], buckets=buckets)
        self.hift.audio_limit = _VOCODER_UNLIMITED  # `_level` limits and levels the audio instead, from its true level
        self.spk_model = load_session(os.path.join(cfg.pretrained_dir, "campplus.onnx"), threads=1)
        logger.info(
            "models loaded in %.1f s; flow decoder and vocoder (%s) on %s (%s), flow decoder %s, vocoder %s",
            time.time() - t0, cfg.decoder_backend, self.device, torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU", cfg.precision, cfg.vocoder_precision,
        )  # fmt: skip
        if cfg.warmup:
            self._warmup()
        self._loaded = True

    def _warmup(self) -> None:
        """One short synthesis: loads the pydips model and the WeTextProcessing graphs, and warms ONNX Runtime and PyTorch, so the first request is not slow."""
        t0 = time.time()
        g = torch.Generator().manual_seed(0)
        spk = torch.nn.functional.normalize(torch.randn(1, 192, generator=g), dim=1)
        with torch.no_grad():
            c = self.spk_affine(spk.to(self.device))
        if self.compiled_decoder:
            logger.info("compiling the flow decoder for %d length buckets (%s frames) ...", len(self.decoder.buckets), ",".join(map(str, self.decoder.buckets)))
            logger.info("compiled flow decoder ready in %.1f s", self.decoder.warmup(c))
        plan = self._plan_text("你好，我係 JyutVoice。今日係2026年10月21日。", spk, c, self._defaults(), normalize=self.cfg.text_normalize)
        synthesise_wave(
            self.acoustic, self.decoder, self.hift, spk, c, plan.chunks[0].tokens, device=self.device, seed=0, n_timesteps=2, decoder_dtype=_DTYPES[self.cfg.precision],
            vocoder_dtype=_DTYPES[self.cfg.vocoder_precision],
        )  # fmt: skip
        logger.info("warm-up done in %.1f s", time.time() - t0)

    def is_loaded(self) -> bool:
        return self._loaded

    def info(self) -> dict:
        with self._cache_lock:
            cached = len(self._cache)
        return {
            "device": str(self.device), "decoder_backend": self.cfg.decoder_backend, "precision": self.cfg.precision, "vocoder_precision": self.cfg.vocoder_precision,
            "duration_model": self.acoustic.dp_kind, "prosody": self.acoustic.has_prosody, "compiled_decoder": getattr(self, "compiled_decoder", False), "cached_prompts": cached,
        }  # fmt: skip

    # ---- the reference voice ------------------------------------------------------------------------------------------------------------------------

    def _read_prompt_bytes(self, prompt_audio: str) -> bytes:
        """prompt_audio -> the audio file's bytes: a file:// URI under PROMPT_AUDIO_ROOT, a data: URI, or raw base64."""
        limit = self.cfg.max_prompt_bytes
        value = prompt_audio.strip()
        if value.lower().startswith("file://"):
            root = self.cfg.prompt_audio_root
            if not root:
                raise ValueError("file:// prompt_audio is not enabled on this server (PROMPT_AUDIO_ROOT is not set); send the clip as base64")
            path = os.path.realpath(unquote(urlparse(value).path))
            root = os.path.realpath(root)
            if os.path.commonpath([path, root]) != root:
                raise ValueError("prompt_audio file is outside PROMPT_AUDIO_ROOT")
            if not os.path.isfile(path):
                raise ValueError("prompt_audio file does not exist")
            if os.path.getsize(path) > limit:
                raise ValueError(f"prompt_audio is larger than {limit} bytes")
            with open(path, "rb") as f:
                return f.read()
        match = _DATA_URI.match(value)
        if match:
            value = value[match.end() :]
        value = re.sub(r"\s+", "", value)
        if len(value) * 3 // 4 > limit:
            raise ValueError(f"prompt_audio is larger than {limit} bytes")
        try:
            value += "=" * (-len(value) % 4)
            data = base64.urlsafe_b64decode(value) if ("-" in value or "_" in value) else base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("prompt_audio is not valid base64 (send the audio file's bytes, base64-encoded, or a data:audio/...;base64, URI)") from None
        if not data:
            raise ValueError("prompt_audio is empty")
        return data

    def _speaker(self, payload: bytes) -> Tuple[torch.Tensor, torch.Tensor]:
        """Audio file bytes -> (L2-normalised x-vector (1, 192) on the CPU, the decoder's conditioning from it on the decoder's device)."""
        waveform, sr = decode_audio(payload)
        seconds = waveform.shape[1] / sr
        if seconds < self.cfg.prompt_min_seconds:
            raise ValueError(f"prompt_audio is {seconds:.2f} s long, at least {self.cfg.prompt_min_seconds:g} s is needed")
        waveform = waveform[:, : int(self.cfg.prompt_max_seconds * sr)]
        speech = to_16k_mono(waveform, sr)
        spk_embed = torch.nn.functional.normalize(extract_spk_embedding(self.spk_model, speech), dim=1)  # the model normalises it first
        return spk_embed, self._conditioning(spk_embed)

    def _conditioning(self, spk_embed: torch.Tensor) -> torch.Tensor:
        """The flow decoder's speaker conditioning from an x-vector."""
        with torch.no_grad():
            return self.spk_affine(spk_embed.to(self.device))

    def _cache_path(self, key: str) -> Optional[str]:
        """Where the reference clip of a cache id lives (None: the id is malformed, or file backing is off). The key is hex-only, so no path can escape the directory."""
        if not _CACHE_KEY.match(key):
            return None
        directory = self.cfg.prompt_cache_dir
        if not directory:
            return None
        return os.path.join(directory, key)

    def _store_memory(self, key: str, voice: Tuple[torch.Tensor, torch.Tensor]) -> None:
        """Voice into the memory LRU; entries evicted here lose their files too."""
        with self._cache_lock:
            self._cache[key] = voice
            while len(self._cache) > max(self.cfg.prompt_cache_size, 1):
                old, _ = self._cache.popitem(last=False)
                old_path = self._cache_path(old)
                if old_path is not None:
                    try:
                        os.remove(old_path)
                    except OSError:
                        pass

    def _remember(self, key: str, payload: bytes, voice: Tuple[torch.Tensor, torch.Tensor]) -> None:
        """New voice into the memory LRU and its clip into the file cache (best-effort: the cache must never break synthesis)."""
        path = self._cache_path(key)
        if path is not None:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path + f".{os.getpid()}.tmp"
                with open(tmp, "wb") as f:
                    f.write(payload)
                os.chmod(tmp, 0o600)
                os.replace(tmp, path)
            except OSError:
                logger.warning("prompt cache: cannot store %s", key, exc_info=True)
        self._store_memory(key, voice)

    def _voice(self, request: SpeechRequest) -> Tuple[Optional[str], torch.Tensor, torch.Tensor]:
        """(prompt cache id, x-vector, conditioning) of the request's voice: its clip or cache id, else the voice it names (no cache id then)."""
        if request.prompt_audio and request.prompt_cache_id:
            raise ValueError("send either prompt_audio or prompt_cache_id, not both")
        if self.cfg.require_voice_consent and (request.prompt_audio or request.prompt_cache_id):
            field_name = "prompt_audio" if request.prompt_audio else "prompt_cache_id"
            raise ApiError(400, f"this server requires consent (REQUIRE_VOICE_CONSENT) and does not take {field_name}: register the voice with POST /v1/audio/voices and name it in `voice`", field_name)
        if request.prompt_cache_id:
            key = request.prompt_cache_id
            with self._cache_lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    spk_embed, c = self._cache[key]
                    return key, spk_embed, c
            path = self._cache_path(key)
            if path is not None:
                try:
                    with open(path, "rb") as f:
                        payload = f.read()
                except OSError:
                    payload = b""
                if payload:
                    voice = self._speaker(payload)
                    self._store_memory(key, voice)
                    return key, voice[0], voice[1]
            raise PromptCacheMiss(f"prompt_cache_id {key!r} is not in the cache; send prompt_audio again")
        if not request.prompt_audio:
            name = request.voice.id if isinstance(request.voice, VoiceRef) else request.voice
            if not name:
                raise ApiError(400, "a voice is required: `voice` (a preset name or a custom voice id), prompt_audio (base64 of a reference clip) or prompt_cache_id", "voice")
            return (None, *self._named_voice(name))
        payload = self._read_prompt_bytes(request.prompt_audio)
        key = "pc_" + hashlib.sha256(payload).hexdigest()[:32]
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
        if hit is None:
            hit = self._speaker(payload)
            self._remember(key, payload, hit)
        return key, hit[0], hit[1]

    # ---- voices by name -----------------------------------------------------------------------------------------------------------------------------

    @cached_property
    def presets(self) -> PresetVoices:
        return PresetVoices(self.cfg.voices_dirs)

    @cached_property
    def store(self) -> VoiceStore:
        return VoiceStore(self.cfg.voice_store_dir)

    @cached_property
    def _preset_cache(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        return {}

    def _named_voice(self, name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        preset = self.presets.find(name)
        if preset is not None:
            voice = self._preset_cache.get(preset["id"])
            if voice is None:
                with open(preset["path"], "rb") as f:
                    voice = self._preset_cache[preset["id"]] = self._speaker(f.read())
            return voice
        record = self.store.voice(name)
        if record is not None:
            spk_embed = torch.tensor(record["embedding"], dtype=torch.float32).unsqueeze(0)
            return spk_embed, self._conditioning(spk_embed)
        presets = ", ".join(self.presets.voices) or "none"
        aliases = ", ".join(self.presets.aliases) or "none"
        raise ApiError(400, f"unknown voice {name!r}. Preset voices: {presets}; also accepted: {aliases}; or the id of a custom voice (GET /v1/audio/voices)", "voice", "voice_not_found")

    def _preset_object(self, preset: dict) -> dict:
        return {"id": preset["id"], "object": "audio.voice", "type": "preset", "name": preset["name"], "created_at": 0, "aliases": self.presets.aliases_of(preset["id"])}

    def list_voices(self) -> List[dict]:
        return [self._preset_object(p) for p in self.presets.voices.values()] + [voice_object(r) for r in self.store.voices()]

    def get_voice(self, voice_id: str) -> dict:
        preset = self.presets.find(voice_id)
        if preset is not None:
            return self._preset_object(preset)
        record = self.store.voice(voice_id)
        if record is None:
            raise ApiError(404, f"voice {voice_id!r} not found", "voice_id", "voice_not_found")
        return voice_object(record)

    def create_voice(self, name: str, sample: bytes, consent: Optional[str]) -> dict:
        """A custom voice from a recording: only its speaker vector is kept."""
        if not 0 < len(name) <= 256:
            raise ApiError(400, "name is required, 1 to 256 characters", "name")
        if consent and self.store.consent(consent) is None:
            raise ApiError(400, f"consent {consent!r} not found: upload it with POST /v1/audio/voice_consents", "consent", "consent_not_found")
        if not consent and self.cfg.require_voice_consent:
            raise ApiError(400, "this server requires consent (REQUIRE_VOICE_CONSENT): upload it with POST /v1/audio/voice_consents and send its id as `consent`", "consent")
        if len(self.store.voices()) >= self.cfg.max_custom_voices:
            raise ApiError(400, f"this server holds at most {self.cfg.max_custom_voices} custom voices: delete one first", None, "voice_limit_reached")
        try:
            spk_embed, _ = self._speaker(sample)
        except ValueError as e:
            raise ApiError(400, str(e).replace("prompt_audio", "audio_sample"), "audio_sample") from None
        return voice_object(self.store.create_voice(name, spk_embed[0].tolist(), consent or None))

    def delete_voice(self, voice_id: str) -> dict:
        if self.presets.find(voice_id) is not None:
            raise ApiError(400, f"{voice_id!r} is a preset voice (a file on the server): it cannot be deleted through the API", "voice_id")
        if not self.store.delete_voice(voice_id):
            raise ApiError(404, f"voice {voice_id!r} not found", "voice_id", "voice_not_found")
        return {"id": voice_id, "object": "audio.voice.deleted", "deleted": True}

    # ---- consent recordings --------------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _no_consent(consent_id: str) -> ApiError:
        return ApiError(404, f"voice consent {consent_id!r} not found", "consent_id", "consent_not_found")

    def create_consent(self, name: str, language: str, recording: bytes) -> dict:
        """The recording is stored as it came; that it is audio is all that is checked (not what is said, nor who says it)."""
        if not 0 < len(name) <= 256:
            raise ApiError(400, "name is required, 1 to 256 characters", "name")
        if not 0 < len(language) <= 35:
            raise ApiError(400, "language is required (a language tag such as zh-HK)", "language")
        try:
            decode_audio(recording)
        except ValueError:
            raise ApiError(400, "recording is not an audio file this server can decode", "recording") from None
        return consent_object(self.store.create_consent(name, language, recording))

    def list_consents(self, after: Optional[str], limit: int) -> dict:
        records = self.store.consents()
        start = 0
        if after is not None:
            ids = [r["id"] for r in records]
            if after not in ids:
                raise ApiError(400, f"after: no voice consent {after!r}", "after")
            start = ids.index(after) + 1
        page = [consent_object(r) for r in records[start : start + limit]]
        return {"object": "list", "data": page, "first_id": page[0]["id"] if page else None, "last_id": page[-1]["id"] if page else None, "has_more": start + limit < len(records)}

    def get_consent(self, consent_id: str) -> dict:
        record = self.store.consent(consent_id)
        if record is None:
            raise self._no_consent(consent_id)
        return consent_object(record)

    def rename_consent(self, consent_id: str, name: str) -> dict:
        record = self.store.rename_consent(consent_id, name)
        if record is None:
            raise self._no_consent(consent_id)
        return consent_object(record)

    def delete_consent(self, consent_id: str) -> dict:
        if not self.store.delete_consent(consent_id):
            raise self._no_consent(consent_id)
        return {"id": consent_id, "object": "audio.voice_consent", "deleted": True}

    # ---- the text -----------------------------------------------------------------------------------------------------------------------------------

    def _defaults(self) -> dict:
        cfg = self.cfg
        return {
            "flow_steps": cfg.flow_steps, "length_scale": cfg.length_scale, "dp_temperature": cfg.dp_temperature,
            "dp_pause_temperature": cfg.dp_pause_temperature, "prosody_temperature": cfg.prosody_temperature, "prosody_strength": cfg.prosody_strength, "min_e_nucleus": cfg.min_e_nucleus,
            "use_prosody": self.acoustic.has_prosody, "seed": 0, "trim_edges": cfg.trim_edges,
            "level_dbfs": cfg.output_level_dbfs if cfg.normalize_loudness else None,
        }  # fmt: skip

    def _parse_ssml(self, text: str) -> List[Union[Speech, Pause]]:
        """SSML -> its runs of speech and pauses (jyutvoice.text.ssml), with the server's limits on breaks. Bad SSML is an SSMLError, which is a ValueError (a 400)."""
        return parse_ssml(text, round(self.cfg.max_break_seconds * 1000), round(self.cfg.max_total_break_seconds * 1000))

    def _plan_text(self, text: str, spk_embed: torch.Tensor, c: torch.Tensor, settings: dict, normalize: bool, input_type: str = "auto") -> SpeechPlan:
        """`input_type`: see SpeechRequest. "text" never looks for typed Jyutping or SSML; "jyutping" checks that the whole input is syllables and marks first; SSML (found by
        "auto", asked for by "ssml") is cut into runs of speech, each planned like a plain text, and pauses, which become silence after the chunk before them."""
        jyutping = input_type != "text"
        if input_type == "jyutping":
            foreign = first_foreign_token(split_runs(text))
            if foreign is not None:
                raise ValueError(f"input_type is jyutping but {foreign!r} is not a Jyutping syllable (a lower-case syllable with its tone digit 1-6, such as nei5)")
        ssml = input_type == "ssml" or (input_type == "auto" and is_ssml(text))
        if ssml:
            items = self._parse_ssml(text)
        elif has_events(text):  # <laugh> <throat> ...: the text is cut at every tag; the tag is put back as a real sound between the runs
            items = [Speech(run) if isinstance(run, str) else run for run in split_events(text)]
        else:
            items = [Speech(text)]
        add_blank = self.acoustic.add_blank
        tokens_of = lambda t: text_tokens(t, lang="yue", add_blank=add_blank, jyutping=jyutping)  # noqa: E731
        chunks: List[Chunk] = []
        lead_ms = 0
        lead_events: List[str] = []  # event tags before any speech: they go ahead of the first chunk
        with _FRONTEND_LOCK:
            for item in items:
                if isinstance(item, Event):
                    if self.events is None or item.tag not in self.events.tags:
                        if not self.events:
                            raise ValueError(f"<{item.tag}> is not available: this server has no event sound library (the public release ships none; see api/API.md, Event tags)")
                        have = ", ".join(f"<{t}>" for t in self.events.tags)
                        raise ValueError(f"<{item.tag}> is not available: this server's event sounds are {have}")
                    (chunks[-1].events_after if chunks else lead_events).append(item.tag)
                    continue
                if isinstance(item, Pause):
                    if chunks:
                        chunks[-1].pause_ms += item.ms
                    else:
                        lead_ms += item.ms
                    continue
                length_scale = None
                if item.rate != 1.0:
                    speed = self.cfg.length_scale / settings["length_scale"] * item.rate  # the request's speed times the markup's rate
                    if not MIN_RATE - 1e-9 <= speed <= MAX_RATE + 1e-9:
                        raise ValueError(f"speed {speed:g} (the speed of the request times the prosody rate {item.rate:g}) has to stay between {MIN_RATE:g} and {MAX_RATE:g}")
                    length_scale = settings["length_scale"] / item.rate
                for piece in split_text(item.text, self.cfg.max_chunk_chars):
                    prepared = prepare_text(piece, "yue", "pydips", normalize, jyutping=jyutping).strip()
                    if not any(ch.isalnum() for ch in prepared):  # nothing but marks (or nothing): it would be a pause, not speech
                        continue
                    for part, tokens in _split_prepared(prepared, tokens_of, self.acoustic.max_tokens):
                        chunks.append(Chunk(part, tokens, length_scale, item.volume_db, events_before=lead_events))
                        lead_events = []
        if not chunks:
            raise ValueError("input has nothing to read" + (" (an event tag needs speech next to it)" if lead_events else ""))
        return SpeechPlan(chunks=chunks, spk_embed=spk_embed, c=c, lead_ms=lead_ms, **settings)

    def prepare_speech_context(self, request: SpeechRequest) -> dict:
        """Everything that can be wrong with the request: the voice, the text. Returns {"prompt_cache_id" (None for a voice by name), "prepared"}."""
        if len(request.input) > self.cfg.max_input_chars:
            raise ValueError(f"input is {len(request.input)} characters, the limit is {self.cfg.max_input_chars}")
        cache_id, spk_embed, c = self._voice(request)
        settings = self._defaults()
        if request.flow_steps is not None:
            settings["flow_steps"] = request.flow_steps
        if request.speed is not None:
            settings["length_scale"] = self.cfg.length_scale / request.speed
        if request.dp_temperature is not None:
            settings["dp_temperature"] = request.dp_temperature
        if request.prosody_temperature is not None:
            settings["prosody_temperature"] = request.prosody_temperature
        if request.prosody_strength is not None:
            settings["prosody_strength"] = request.prosody_strength
        if request.min_e_nucleus is not None:
            settings["min_e_nucleus"] = request.min_e_nucleus
        if request.prosody is not None:
            if request.prosody and not self.acoustic.has_prosody:
                raise ValueError("this model was exported without ProsodyCFM: prosody=true is not available")
            settings["use_prosody"] = request.prosody
        if request.normalize_loudness is not None:
            settings["level_dbfs"] = self.cfg.output_level_dbfs if request.normalize_loudness else None
        if request.trim_edges is not None:
            settings["trim_edges"] = request.trim_edges
        settings["seed"] = request.seed if request.seed is not None else secrets.randbelow(2**31)
        normalize = request.normalize_text if request.normalize_text is not None else self.cfg.text_normalize
        plan = self._plan_text(request.input, spk_embed, c, settings, normalize, request.input_type)
        return {"prompt_cache_id": cache_id, "prepared": plan}

    def to_jyutping(self, request: JyutpingRequest) -> dict:
        """The readings the TTS would use for `request.input` (see jyutvoice.text.jyutping_output): normalised and segmented like a speech request's text, typed syllables kept."""
        if len(request.input) > self.cfg.max_input_chars:
            raise ValueError(f"input is {len(request.input)} characters, the limit is {self.cfg.max_input_chars}")
        normalize = request.normalize_text if request.normalize_text is not None else self.cfg.text_normalize
        text = plain_text(self._parse_ssml(request.input)) if is_ssml(request.input) else EVENT_RE.sub(" ", request.input)  # event tags are sounds, not readings
        with _FRONTEND_LOCK:
            prepared = prepare_text(text, "yue", "pydips", normalize, jyutping=True).strip()
            tokens = text_readings(prepared)
        return {"input": request.input, "normalized_text": prepared, "jyutping": jyutping_string(tokens), "tokens": tokens}

    # ---- synthesis ----------------------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _level(plan: SpeechPlan, wav: torch.Tensor) -> torch.Tensor:
        """The vocoder's waveform (limiter off) as it is sent: levelled by the request's one gain (taken from its first chunk, so chunks keep their level relative to
        each other), or, with levelling off, limited at CEILING as HiFT used to."""
        if plan.level_dbfs is None:
            return torch.clamp(wav, -CEILING, CEILING)
        if plan.gain is None:
            plan.gain = level_gain(wav, plan.level_dbfs)
            logger.info("level: speech RMS of the first chunk brought to %.1f dBFS with a gain of %+.1f dB", plan.level_dbfs, 20 * float(np.log10(plan.gain)))
        return apply_level(wav, plan.gain)

    def _synthesise(self, plan: SpeechPlan, index: int) -> torch.Tensor:
        """Chunk `index` of the plan -> waveform (1, T), 24 kHz. Chunk i is drawn with seed + i, so a one-chunk request equals `infer_onnx.py --seed N` on that text,
        up to the level (`normalize_loudness=false` gives that audio exactly)."""
        chunk = plan.chunks[index]
        events = None
        if chunk.events_before or chunk.events_after:
            rng = np.random.default_rng(plan.seed + 7919 * (index + 1))  # which laugh / throat clear: fixed by the request's seed
            events = [(w, self.events.pick(t, rng), symbol_to_id["<%s>" % t]) for w, tags in (("before", chunk.events_before), ("after", chunk.events_after)) for t in tags]
        with self._lock:
            t0 = time.time()
            wav, info = synthesise_wave(
                self.acoustic, self.decoder, self.hift, plan.spk_embed, plan.c, chunk.tokens, device=self.device, seed=plan.seed + index,
                n_timesteps=plan.flow_steps,
                length_scale=plan.length_scale if chunk.length_scale is None else chunk.length_scale, dp_temperature=plan.dp_temperature, dp_pause_temperature=plan.dp_pause_temperature,
                prosody_temperature=plan.prosody_temperature, prosody_strength=plan.prosody_strength, use_prosody=plan.use_prosody, min_e_nucleus=plan.min_e_nucleus, decoder_dtype=_DTYPES[self.cfg.precision],
                vocoder_dtype=_DTYPES[self.cfg.vocoder_precision], trim_edges=plan.trim_edges, events=events,
            )  # fmt: skip
        wav = self._level(plan, wav.float().cpu())
        if chunk.volume_db:  # after the levelling (whose gain comes from the first chunk, volume included, would undo it); lowered, never flattened, at the ceiling
            wav = apply_level(wav, 10 ** (chunk.volume_db / 20))
        seconds = wav.shape[1] / 24000
        logger.info(
            "chunk %d/%d: %d tokens -> %.2f s of audio in %.2f s (acoustic %.2f s, decoder+vocoder %.2f s, RTF %.2f)",
            index + 1, len(plan.chunks), chunk.tokens["x"].shape[1], seconds, time.time() - t0, info["t_acoustic"], info["t_vocoder"], (time.time() - t0) / max(seconds, 1e-6),
        )  # fmt: skip
        return wav

    @staticmethod
    def _silence(ms: int) -> bytes:
        return b"\x00\x00" * (ms * SAMPLE_RATE // 1000)

    def _pcm_parts(self, plan: SpeechPlan) -> Iterator[bytes]:
        """The audio of the plan in order, each part as soon as it is ready: the silence before the speech, then every chunk and the silence (SSML break) after it."""
        if plan.lead_ms:
            yield self._silence(plan.lead_ms)
        for i, chunk in enumerate(plan.chunks):
            yield tensor_to_pcm16_bytes(self._synthesise(plan, i))
            if chunk.pause_ms:
                yield self._silence(chunk.pause_ms)

    def generate_pcm(self, plan: SpeechPlan) -> bytes:
        return b"".join(self._pcm_parts(plan))

    def generate_speech(self, request: SpeechRequest, plan: SpeechPlan) -> Tuple[bytes, float]:
        """(the whole file in the asked format, seconds of audio)."""
        pcm = self.generate_pcm(plan)
        return encode(pcm, request.output_format), len(pcm) / 2 / SAMPLE_RATE

    def stream_speech_bytes(self, request: SpeechRequest, plan: SpeechPlan) -> Iterator[bytes]:
        """The audio in the asked format, each chunk as soon as it is synthesised (a wav starts with the placeholder-length header)."""
        try:
            yield from encode_stream(self._pcm_parts(plan), request.output_format)
        except Exception:  # the status line is long sent: all that is left is to end the stream
            logger.error("streaming synthesis failed", exc_info=True)

    def stream_speech_events(self, request: SpeechRequest, plan: SpeechPlan) -> Iterator[bytes]:
        """The same audio as server-sent events (OpenAI's stream_format="sse"): speech.audio.delta per block, then speech.audio.done; an error event if synthesis fails.
        usage counts the characters of the input and the 20 ms frames of audio made."""
        samples = 0

        def counted() -> Iterator[bytes]:
            nonlocal samples
            for part in self._pcm_parts(plan):
                samples += len(part) // 2
                yield part

        def event(body: dict) -> bytes:
            return f"data: {json.dumps(body)}\n\n".encode()

        try:
            for block in encode_stream(counted(), request.output_format):
                yield event({"type": "speech.audio.delta", "audio": base64.b64encode(block).decode("ascii")})
        except Exception as e:
            logger.error("streaming synthesis failed", exc_info=True)
            yield event({"type": "error", **error_body(500, str(e))})
            return
        characters, frames = len(request.input), samples * 50 // SAMPLE_RATE
        yield event({"type": "speech.audio.done", "usage": {"input_tokens": characters, "output_tokens": frames, "total_tokens": characters + frames}})


_service: Optional[TTSService] = None
_service_lock = threading.Lock()


def get_service() -> TTSService:
    global _service
    with _service_lock:
        if _service is None:
            _service = TTSService()
        return _service
