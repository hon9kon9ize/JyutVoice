"""The OpenAI-compatible side of the API: error bodies, audio formats, streaming (audio and server-sent events), preset voice names, custom voices and their consent
recordings, and the model list. No model weights are needed: the speaker model, the front end and the synthesis are stubbed, everything between the HTTP request and
them is real."""
import base64
import contextlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import threading
import time
from types import SimpleNamespace

import anyio
import numpy as np
import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

import api.main as api_main
from api import formats
from api.config import APIConfig
from api.models import SpeechRequest
from test_api import CLIP, KEY, b64, make_service, sine_wav

AUTH = {"Authorization": f"Bearer {KEY}"}
FFMPEG = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
ALL_FORMATS = ("mp3", "opus", "aac", "flac", "wav", "pcm")
MEDIA_TYPES = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac", "wav": "audio/wav", "pcm": "audio/pcm"}


def tone(seconds=1.0, hz=440, amplitude=0.4) -> bytes:
    t = np.arange(int(seconds * 24000)) / 24000
    return np.rint(amplitude * 32767 * np.sin(2 * np.pi * hz * t)).astype("<i2").tobytes()


def decode(data: bytes, fmt: str) -> np.ndarray:
    """Encoded audio -> float samples at 24 kHz, by ffmpeg."""
    source = ["-f", "s16le", "-ar", "24000", "-ac", "1"] if fmt == "pcm" else []
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *source, "-i", "pipe:0", "-f", "s16le", "-ar", "24000", "-ac", "1", "pipe:1"], input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, "<i2").astype(float) / 32768


def assert_is_the_tone(samples: np.ndarray, seconds: float, hz=440):
    assert abs(len(samples) / 24000 - seconds) < 0.15
    spectrum = np.abs(np.fft.rfft(samples))
    assert abs(np.argmax(spectrum) * 24000 / len(samples) - hz) < 5 and np.abs(samples).max() == pytest.approx(0.4, abs=0.08)


def looks_like(data: bytes, fmt: str) -> bool:
    return {
        "mp3": data[:3] == b"ID3" or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0),
        "opus": data[:4] == b"OggS" and b"OpusHead" in data[:100],
        "aac": data[0] == 0xFF and data[1] & 0xF6 == 0xF0,
        "flac": data[:4] == b"fLaC",
        "wav": data[:4] == b"RIFF",
        "pcm": True,
    }[fmt]


# ---- the encoders -------------------------------------------------------------------------------------------------------------------------------------


@FFMPEG
@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_a_whole_file_in_every_format_holds_the_audio(fmt):
    data = formats.encode(tone(), fmt)
    assert looks_like(data, fmt) and formats.media_type(fmt) == MEDIA_TYPES[fmt]
    assert_is_the_tone(decode(data, fmt), 1.0)


@FFMPEG
def test_a_whole_file_states_its_length():
    import soundfile as sf

    assert sf.info(io.BytesIO(formats.encode(tone(1.5), "flac"))).frames == 36000
    assert struct.unpack("<I", formats.encode(tone(), "wav")[40:44])[0] == 48000


@FFMPEG
@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_a_stream_in_every_format_holds_all_the_audio(fmt):
    parts = [tone()[i : i + 12000] for i in range(0, 48000, 12000)]
    data = b"".join(formats.encode_stream(iter(parts), fmt))
    assert looks_like(data, fmt)
    assert_is_the_tone(decode(data, fmt), 1.0)


@FFMPEG
@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_a_stream_gives_audio_out_before_the_last_part_goes_in(fmt):
    """The second part is only produced after audio has come out: with an encoder that waits for the end of its input, this never happens."""
    heard = threading.Event()
    waited = []

    def parts():
        yield tone(1.0)
        waited.append(heard.wait(20))
        yield tone(1.0)

    received = 0
    for block in formats.encode_stream(parts(), fmt):
        received += len(block)
        if received > 1000:  # more than any header
            heard.set()
    assert waited == [True]


@FFMPEG
def test_a_failure_while_producing_the_audio_reaches_the_reader():
    def parts():
        yield tone(0.2)
        raise RuntimeError("model exploded")

    with pytest.raises(RuntimeError, match="model exploded"):
        list(formats.encode_stream(parts(), "mp3"))


@FFMPEG
def test_closing_a_stream_early_stops_the_encoder_and_the_producer():
    produced, closed = [], threading.Event()

    def parts():
        try:
            for i in range(10_000):
                produced.append(i)
                yield tone(1.0)
        finally:
            closed.set()

    source = parts()  # held here, so that only an explicit close can end it
    stream = formats.encode_stream(source, "mp3")
    next(stream)
    stream.close()
    assert closed.wait(20) and len(produced) < 1000
    assert subprocess.run(["pgrep", "-P", str(os.getpid()), "ffmpeg"], capture_output=True).returncode != 0 if shutil.which("pgrep") else True


@FFMPEG
def test_closing_a_stream_nobody_reads_does_not_hang():
    """The encoder is stuck writing (its output pipe is full) when the reader goes away."""
    def parts():
        for _ in range(100):
            yield tone(30.0)

    stream = formats.encode_stream(parts(), "mp3")
    next(stream)
    time.sleep(1.0)
    closer = threading.Thread(target=stream.close, daemon=True)
    closer.start()
    closer.join(20)
    assert not closer.is_alive()


@FFMPEG
def test_an_encoder_that_fails_is_reported(monkeypatch):
    monkeypatch.setitem(formats._ENCODERS, "mp3", ["-c:a", "no-such-codec", "-f", "mp3"])
    with pytest.raises(RuntimeError, match="could not encode mp3"):
        formats.encode(tone(), "mp3")
    with pytest.raises(RuntimeError, match="could not encode mp3"):
        list(formats.encode_stream(iter([tone()]), "mp3"))


@FFMPEG
def test_a_streamed_mp3_has_no_header_that_states_a_length():
    data = b"".join(formats.encode_stream(iter([tone()]), "mp3"))
    assert data[0] == 0xFF and b"Xing" not in data[:400] and b"Info" not in data[:400]


# ---- the application with the real service around stubbed models --------------------------------------------------------------------------------------


def write_voices(directory, entries):
    """`entries`: id -> (clip bytes, extra fields). The layout of playground/voices."""
    os.makedirs(directory, exist_ok=True)
    index = []
    for name, (clip, extra) in entries.items():
        with open(os.path.join(directory, name + ".wav"), "wb") as f:
            f.write(clip)
        index.append({"id": name, "name": name.upper(), "file": name + ".wav", **extra})
    with open(os.path.join(directory, "voices.json"), "w", encoding="utf-8") as f:
        json.dump(index, f)
    return str(directory)


CLIP_OF = {name: name.encode() * 50 for name in ("yue-low-1", "yue-high-1", "yue-low-2", "yue-high-2", "zoeng")}
SHIPPED = ("yue-low-1", "yue-high-1", "yue-low-2", "yue-high-2")


def make_app(tmp_path, monkeypatch, **cfg):
    """(client, service): real routes, request handling, voices and storage; the speaker "model" gives a vector full of the clip's length, the "synthesis" 0.3 s of tone."""
    presets = write_voices(tmp_path / "voices", {n: (CLIP_OF[n], {}) for n in SHIPPED})
    cfg.setdefault("voices_dirs", (presets,))
    cfg.setdefault("voice_store_dir", str(tmp_path / "store"))
    svc = make_service(tmp_path / "prompts", **cfg)
    svc.acoustic = SimpleNamespace(has_prosody=True)
    svc._conditioning = lambda spk: spk[:, :80] * 2
    svc.planned = []

    def plan_text(text, spk_embed, c, settings, normalize, input_type="auto"):
        svc.planned.append(SimpleNamespace(text=text, spk_embed=spk_embed, c=c, settings=settings))
        if text == "crash":
            return SimpleNamespace(fail=True)
        return SimpleNamespace(fail=False)

    def pcm_parts(plan):
        yield tone(0.2)
        if plan.fail:
            raise RuntimeError("model exploded")
        yield tone(0.1)

    svc._plan_text = plan_text
    svc._pcm_parts = pcm_parts
    monkeypatch.setattr(api_main, "get_service", lambda: svc)
    monkeypatch.setattr(api_main.config, "api_key", KEY)
    monkeypatch.setattr(api_main.config, "require_api_key", True)
    return TestClient(api_main.app, raise_server_exceptions=False), svc


@pytest.fixture
def app(tmp_path, monkeypatch):
    return make_app(tmp_path, monkeypatch)


def speak(client, **body):
    return client.post("/v1/audio/speech", json={"model": "tts-1", "input": "你好。", **body}, headers=AUTH)


# ---- the plain OpenAI request -------------------------------------------------------------------------------------------------------------------------


@FFMPEG
def test_a_plain_openai_request_streams_mp3_in_a_preset_voice(app):
    client, svc = app
    r = speak(client, voice="alloy")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg"
    assert "x-audio-duration" not in r.headers and "prompt-cache-id" not in r.headers
    assert r.headers["content-disposition"] == 'attachment; filename="speech.mp3"'
    assert_is_the_tone(decode(r.content, "mp3"), 0.3)


@FFMPEG
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_every_response_format(app, fmt, stream):
    client, _ = app
    r = speak(client, voice="alloy", response_format=fmt, stream=stream)
    assert r.status_code == 200 and r.headers["content-type"] == MEDIA_TYPES[fmt] and looks_like(r.content, fmt)
    assert_is_the_tone(decode(r.content, fmt), 0.3)
    assert r.headers.get("x-audio-duration") == (None if stream else "0.300")


def test_response_format_wins_over_format_and_unknown_formats_are_refused(app):
    client, _ = app
    assert speak(client, voice="alloy", format="wav", response_format="pcm").headers["content-type"] == "audio/pcm"
    assert speak(client, voice="alloy", format="pcm").headers["content-type"] == "audio/pcm"
    r = speak(client, voice="alloy", response_format="wma")
    assert r.status_code == 400 and r.json()["error"]["param"] == "response_format"


@pytest.mark.parametrize("fields, streaming", [
    ({}, True), ({"stream": True}, True), ({"stream": False}, False), ({"stream_format": "audio"}, True), ({"stream_format": "audio", "stream": False}, False),
    ({"stream_format": "sse"}, True), ({"stream_format": "sse", "stream": False}, True),
])  # fmt: skip
def test_audio_is_streamed_unless_a_whole_file_is_asked_for(fields, streaming):
    assert SpeechRequest(input="x", **fields).streaming is streaming


def test_instructions_are_accepted(app):
    client, _ = app
    assert speak(client, voice="alloy", response_format="pcm", instructions="speak happily").status_code == 200


def events_of(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    blocks = [b for b in response.text.split("\n\n") if b]
    assert all(b.startswith("data: ") and "\n" not in b for b in blocks), blocks
    return [json.loads(b[len("data: "):]) for b in blocks]


def test_server_sent_events_carry_the_audio_and_end_with_the_usage(app):
    client, _ = app
    r = speak(client, voice="alloy", response_format="pcm", stream_format="sse")
    events = events_of(r)
    assert [e["type"] for e in events] == ["speech.audio.delta", "speech.audio.delta", "speech.audio.done"]
    assert b"".join(base64.b64decode(e["audio"]) for e in events[:-1]) == tone(0.2) + tone(0.1)
    # input_tokens: characters of the input; output_tokens: 20 ms frames of audio
    assert events[-1]["usage"] == {"input_tokens": 3, "output_tokens": 15, "total_tokens": 18}


@FFMPEG
def test_server_sent_events_in_a_compressed_format(app):
    client, _ = app
    events = events_of(speak(client, voice="alloy", stream_format="sse"))
    assert_is_the_tone(decode(b"".join(base64.b64decode(e["audio"]) for e in events[:-1]), "mp3"), 0.3)
    assert events[-1]["usage"]["output_tokens"] == 15


@pytest.mark.parametrize("fmt", ["pcm", "mp3"])
def test_a_failure_during_server_sent_events_is_an_error_event_and_no_done(app, fmt):
    if fmt == "mp3" and shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    client, _ = app
    events = events_of(client.post("/v1/audio/speech", json={"input": "crash", "voice": "alloy", "stream_format": "sse", "response_format": fmt}, headers=AUTH))
    assert events[-1]["type"] == "error" and events[-1]["error"]["type"] == "server_error" and "model exploded" in events[-1]["error"]["message"]
    assert "speech.audio.done" not in [e["type"] for e in events]


@pytest.mark.parametrize("fmt", ["pcm", "mp3"])
def test_a_failure_during_a_streamed_response_ends_the_audio(app, fmt):
    if fmt == "mp3" and shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    client, _ = app
    r = client.post("/v1/audio/speech", json={"input": "crash", "voice": "alloy", "response_format": fmt}, headers=AUTH)
    assert r.status_code == 200 and (fmt != "pcm" or r.content == tone(0.2))


async def hang_up_after_the_first_audio(body: dict, spec_version: str):
    """Call the application as a server does (ASGI) for a client that disconnects once the first audio has arrived."""
    data = json.dumps(body).encode()
    headers = [(b"host", b"test"), (b"authorization", f"Bearer {KEY}".encode()), (b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": spec_version}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/v1/audio/speech",
        "raw_path": b"/v1/audio/speech", "query_string": b"", "root_path": "", "headers": headers, "client": ("127.0.0.1", 1), "server": ("test", 80),
    }  # fmt: skip
    heard, asked = anyio.Event(), []

    async def receive():
        if not asked:
            asked.append(True)
            return {"type": "http.request", "body": data, "more_body": False}
        await heard.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            if spec_version >= "2.4" and heard.is_set():  # newer servers report the disconnect by failing the send
                raise OSError("client went away")
            heard.set()

    with anyio.fail_after(60):
        with contextlib.suppress(Exception):
            await api_main.app(scope, receive, send)


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("fields", [{"response_format": "pcm"}, {"response_format": "mp3"}, {"stream_format": "sse", "response_format": "pcm"}, {"stream_format": "sse"}])
def test_a_client_that_goes_away_ends_the_stream(app, monkeypatch, fields, spec_version):
    if fields.get("response_format", "mp3") == "mp3" and shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    _, svc = app
    held, ended = [], threading.Event()

    def pcm_parts(plan):
        try:
            for _ in range(2000):
                yield tone(1.0)
        finally:
            ended.set()

    svc._pcm_parts = pcm_parts
    for method in ("stream_speech_bytes", "stream_speech_events"):

        def keep(request, plan, real=getattr(svc, method)):
            held.append(real(request, plan))  # held here, so that only an explicit close can end it
            return held[-1]

        monkeypatch.setattr(svc, method, keep)
    anyio.run(hang_up_after_the_first_audio, {"input": "你好。", "voice": "alloy", **fields}, spec_version)
    assert len(held) == 1 and held[0].gi_frame is None  # closed by the time the request is over
    assert ended.wait(20)


# ---- error bodies -------------------------------------------------------------------------------------------------------------------------------------


def error_of(response, status):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"message", "type", "param", "code"}
    return body["error"]


def test_a_wrong_key(app):
    client, _ = app
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        e = error_of(client.post("/v1/audio/speech", json={"input": "x", "voice": "alloy"}, headers=headers), 401)
        assert (e["type"], e["code"]) == ("invalid_request_error", "invalid_api_key") and "API key" in e["message"]


@pytest.mark.parametrize("body, param", [
    ({"voice": "alloy"}, "input"), ({"input": "x", "voice": "alloy", "speed": 9}, "speed"), ({"input": "x", "voice": 7}, "voice"), ({"input": "x", "voice": {"name": "a"}}, "voice"),
    ({"input": "x", "voice": {"id": ""}}, "voice"),
    ({"input": "x", "voice": "alloy", "stream_format": "websocket"}, "stream_format"),
])  # fmt: skip
def test_a_bad_field_is_a_400_that_names_it(app, body, param):
    client, _ = app
    e = error_of(client.post("/v1/audio/speech", json=body, headers=AUTH), 400)
    assert e["type"] == "invalid_request_error" and e["param"] == param and param in e["message"]


def test_a_body_that_is_not_json(app):
    client, _ = app
    e = error_of(client.post("/v1/audio/speech", content=b"{", headers={**AUTH, "Content-Type": "application/json"}), 400)
    assert e["type"] == "invalid_request_error"


def test_an_unknown_route_a_wrong_method_and_a_server_fault(app, monkeypatch):
    client, svc = app
    assert error_of(client.get("/v1/nothing", headers=AUTH), 404)["type"] == "invalid_request_error"
    wrong = client.get("/v1/audio/speech", headers=AUTH)
    assert error_of(wrong, 405)["type"] == "invalid_request_error" and wrong.headers["allow"] == "POST"
    e = error_of(speak(client, voice="alloy", input="crash", response_format="pcm", stream=False), 500)
    assert e["type"] == "server_error" and "model exploded" in e["message"]


def test_a_request_that_is_too_large(app, monkeypatch):
    client, _ = app
    monkeypatch.setattr(api_main.config, "max_request_bytes", 50)
    e = error_of(speak(client, voice="alloy", input="x" * 100), 413)
    assert e["type"] == "invalid_request_error" and "50 bytes" in e["message"]


def test_health_while_loading_keeps_its_own_body(app, monkeypatch):
    client, svc = app
    svc._loaded = False
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "unhealthy" and r.json()["model_loaded"] is False


# ---- voices by name -----------------------------------------------------------------------------------------------------------------------------------


OPENAI_VOICES = ("alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse", "marin", "cedar")
HIGHER = {"alloy", "coral", "nova", "sage", "shimmer", "marin"}


def used_voice(svc):
    """Which clip the last request's speaker vector came from (the stub speaker model records the clips it reads, and its vector holds the clip's length)."""
    length = int(svc.planned[-1].spk_embed[0, 0])
    return next(n for n, clip in CLIP_OF.items() if len(clip) == length)


@pytest.mark.parametrize("name", SHIPPED)
def test_a_preset_voice_by_its_own_name(app, name):
    client, svc = app
    assert speak(client, voice=name, response_format="pcm").status_code == 200
    assert svc.calls[-1] == CLIP_OF[name]


@pytest.mark.parametrize("name", OPENAI_VOICES)
def test_every_openai_voice_name_works_with_the_shipped_presets(app, name):
    client, svc = app
    assert speak(client, voice=name, response_format="pcm").status_code == 200
    assert ("high" in svc.calls[-1].decode()) is (name in HIGHER)


def test_a_preset_is_read_once(app):
    client, svc = app
    for _ in range(3):
        speak(client, voice="alloy", response_format="pcm")
    speak(client, voice="yue-high-1", response_format="pcm")  # the voice alloy stands for
    assert len(svc.calls) == 1


def test_your_own_voices_add_to_the_presets_replace_them_and_take_openai_names(tmp_path, monkeypatch):
    local = write_voices(tmp_path / "local", {"zoeng": (CLIP_OF["zoeng"], {"aliases": ["alloy", "storyteller"]}), "yue-low-1": (b"mine" * 40, {})})
    client, svc = make_app(tmp_path, monkeypatch, voices_dirs=(str(tmp_path / "voices"), local, str(tmp_path / "missing")))
    for name, clip in (("zoeng", CLIP_OF["zoeng"]), ("alloy", CLIP_OF["zoeng"]), ("storyteller", CLIP_OF["zoeng"]), ("yue-low-1", b"mine" * 40), ("echo", b"mine" * 40)):
        assert speak(client, voice=name, response_format="pcm").status_code == 200
        assert svc.planned[-1].spk_embed[0, 0] == len(clip), name


def test_a_voice_of_your_own_called_like_an_openai_voice_is_that_voice(tmp_path, monkeypatch):
    local = write_voices(tmp_path / "local", {"echo": (b"my echo" * 30, {})})
    client, svc = make_app(tmp_path, monkeypatch, voices_dirs=(str(tmp_path / "voices"), local))
    assert speak(client, voice="echo", response_format="pcm").status_code == 200 and svc.calls == [b"my echo" * 30]
    echo = client.get("/v1/audio/voices/echo", headers=AUTH).json()
    assert echo["id"] == "echo" and echo["aliases"] == []
    assert client.get("/v1/audio/voices/nova", headers=AUTH).json()["id"] == "yue-high-1"


def test_a_broken_voice_entry_is_left_out(tmp_path, monkeypatch):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "voices.json").write_text('[{"id": "ghost", "file": "nothing.wav"}, {"file": "x.wav"}, {"id": "ok", "file": "ok.wav"}, 5]')
    (broken / "ok.wav").write_bytes(b"ok" * 40)
    garbage = tmp_path / "garbage"
    garbage.mkdir()
    (garbage / "voices.json").write_text("not json")
    client, _ = make_app(tmp_path, monkeypatch, voices_dirs=(str(broken), str(garbage)))
    assert speak(client, voice="ok", response_format="pcm").status_code == 200
    assert error_of(speak(client, voice="ghost"), 400)["code"] == "voice_not_found"
    assert error_of(speak(client, voice="alloy"), 400)["code"] == "voice_not_found"  # the name it stands for is not there
    assert "also accepted: none;" in error_of(speak(client, voice="nobody"), 400)["message"]


def test_a_voice_file_outside_its_folder_is_not_read(tmp_path, monkeypatch):
    (tmp_path / "secret.wav").write_bytes(b"secret" * 40)
    inside = tmp_path / "inside"
    inside.mkdir()
    (inside / "voices.json").write_text('[{"id": "escape", "file": "../secret.wav"}]')
    client, svc = make_app(tmp_path, monkeypatch, voices_dirs=(str(inside),))
    assert speak(client, voice="escape").status_code == 400 and svc.calls == []


def test_an_unknown_voice_names_the_ones_there_are(app):
    client, _ = app
    e = error_of(speak(client, voice="nobody"), 400)
    assert (e["param"], e["code"]) == ("voice", "voice_not_found") and "nobody" in e["message"] and "yue-low-1" in e["message"] and "alloy" in e["message"]


def test_without_a_voice_or_a_clip(app):
    client, _ = app
    for body in ({}, {"voice": ""}):
        e = error_of(speak(client, **body), 400)
        assert "voice" in e["message"] and "prompt_audio" in e["message"] and e["param"] == "voice"


def test_a_clip_or_cache_id_sent_with_a_voice_name_wins(app):
    client, svc = app
    r = speak(client, voice="nobody", prompt_audio=b64(CLIP), response_format="pcm")
    assert r.status_code == 200 and svc.calls[-1] == CLIP and r.headers["prompt-cache-id"].startswith("pc_")
    r = speak(client, voice="alloy", prompt_cache_id=r.headers["prompt-cache-id"], response_format="pcm")
    assert r.status_code == 200 and svc.planned[-1].spk_embed[0, 0] == len(CLIP)


def test_an_unknown_prompt_cache_id(app):
    client, _ = app
    e = error_of(speak(client, prompt_cache_id="pc_" + "0" * 32), 404)
    assert (e["param"], e["code"]) == ("prompt_cache_id", "prompt_cache_not_found")


# ---- custom voices ------------------------------------------------------------------------------------------------------------------------------------


def add_voice(client, clip=b"custom-voice-clip" * 9, name="My voice", headers=AUTH, **data):
    return client.post("/v1/audio/voices", headers=headers, data={"name": name, **data}, files={"audio_sample": ("me.wav", clip, "audio/wav")})


def test_a_custom_voice_is_registered_and_speaks_by_its_id(app):
    client, svc = app
    clip = b"custom-voice-clip" * 9
    r = add_voice(client, clip)
    voice = r.json()
    assert r.status_code == 200 and set(voice) == {"id", "object", "type", "name", "created_at"}
    assert voice["id"].startswith("voice_") and (voice["object"], voice["type"], voice["name"]) == ("audio.voice", "audio_sample", "My voice") and voice["created_at"] > 1_700_000_000
    for reference in ({"id": voice["id"]}, voice["id"]):
        r = speak(client, voice=reference, response_format="pcm")
        assert r.status_code == 200 and "prompt-cache-id" not in r.headers
        assert torch.equal(svc.planned[-1].spk_embed, torch.full((1, 192), float(len(clip))))
        assert torch.equal(svc.planned[-1].c, torch.full((1, 80), 2.0 * len(clip)))
    assert svc.calls == [clip]  # the clip is read when the voice is made, not when it speaks


def test_a_preset_can_be_named_by_a_voice_object_too(app):
    client, svc = app
    assert speak(client, voice={"id": "yue-low-2"}, response_format="pcm").status_code == 200 and svc.calls[-1] == CLIP_OF["yue-low-2"]


def test_only_the_speaker_vector_is_kept_and_it_survives_a_restart(tmp_path, monkeypatch):
    client, _ = make_app(tmp_path, monkeypatch)
    clip = b"custom-voice-clip" * 9
    voice = add_voice(client, clip).json()
    stored = [os.path.join(d, f) for d, _, files in os.walk(tmp_path / "store") for f in files]
    assert len(stored) == 1 and clip not in open(stored[0], "rb").read() and os.stat(stored[0]).st_mode & 0o077 == 0
    assert os.stat(tmp_path / "store").st_mode & 0o077 == 0
    client, svc = make_app(tmp_path, monkeypatch)
    assert speak(client, voice={"id": voice["id"]}, response_format="pcm").status_code == 200
    assert svc.calls == [] and svc.planned[-1].spk_embed[0, 0] == len(clip)


def test_the_voice_list_has_presets_and_custom_voices(tmp_path, monkeypatch):
    local = write_voices(tmp_path / "local", {"zoeng": (CLIP_OF["zoeng"], {"aliases": ["alloy"]})})
    client, _ = make_app(tmp_path, monkeypatch, voices_dirs=(str(tmp_path / "voices"), local))
    first = add_voice(client, name="one").json()
    listed = client.get("/v1/audio/voices", headers=AUTH).json()
    assert listed["object"] == "list"
    by_id = {v["id"]: v for v in listed["data"]}
    assert set(by_id) == {*SHIPPED, "zoeng", first["id"]}
    assert by_id["zoeng"] == {"id": "zoeng", "object": "audio.voice", "type": "preset", "name": "ZOENG", "created_at": 0, "aliases": ["alloy"]}
    assert "alloy" not in by_id["yue-high-1"]["aliases"] and "nova" in by_id["yue-high-1"]["aliases"]
    assert by_id[first["id"]] == first
    assert client.get(f"/v1/audio/voices/{first['id']}", headers=AUTH).json() == first
    assert client.get("/v1/audio/voices/zoeng", headers=AUTH).json() == by_id["zoeng"]


def test_a_custom_voice_is_deleted(app):
    client, _ = app
    voice, other = add_voice(client, name="a").json(), add_voice(client, name="b").json()
    speak(client, voice={"id": voice["id"]}, response_format="pcm")  # known to the service before it goes
    r = client.delete(f"/v1/audio/voices/{voice['id']}", headers=AUTH)
    assert r.status_code == 200 and r.json() == {"id": voice["id"], "object": "audio.voice.deleted", "deleted": True}
    assert error_of(speak(client, voice={"id": voice["id"]}), 400)["code"] == "voice_not_found"
    assert error_of(client.delete(f"/v1/audio/voices/{voice['id']}", headers=AUTH), 404)["code"] == "voice_not_found"
    assert error_of(client.get(f"/v1/audio/voices/{voice['id']}", headers=AUTH), 404)["code"] == "voice_not_found"
    assert speak(client, voice={"id": other["id"]}, response_format="pcm").status_code == 200


def test_a_preset_cannot_be_deleted_and_an_id_cannot_leave_the_store(app, tmp_path):
    client, _ = app
    assert "preset" in error_of(client.delete("/v1/audio/voices/yue-low-1", headers=AUTH), 400)["message"]
    assert "preset" in error_of(client.delete("/v1/audio/voices/alloy", headers=AUTH), 400)["message"]
    (tmp_path / "store").mkdir(exist_ok=True)
    victim = tmp_path / "store" / "victim.json"
    victim.write_text('{"id": "x", "embedding": [], "name": "x", "created_at": 1}')
    assert client.delete("/v1/audio/voices/..%2Fvictim", headers=AUTH).status_code == 404 and victim.exists()
    assert error_of(speak(client, voice="voice_../victim"), 400)["code"] == "voice_not_found"
    assert error_of(speak(client, voice="voice_" + "0" * 32), 400)["code"] == "voice_not_found"
    outside = tmp_path / "outside.json"  # a well-formed record one folder up from the store: only the ids the server makes may name a file
    outside.write_text(json.dumps({"id": "voice_" + "1" * 32, "embedding": [0.0] * 192, "name": "x", "language": "en", "created_at": 1}))
    assert error_of(speak(client, voice="../outside"), 400)["code"] == "voice_not_found"
    assert error_of(add_voice(client, consent="../outside"), 400)["code"] == "consent_not_found"
    assert outside.exists()


@pytest.mark.parametrize("kwargs, param, text", [
    ({"name": ""}, "name", "name"), ({"consent": "cons_x"}, "consent", "not found"), ({"name": "x" * 257}, "name", "256"), ({"type": "prompt"}, "type", "audio_sample"), ({"consent": "cons_" + "0" * 32}, "consent", "consent"),
])  # fmt: skip
def test_a_voice_that_cannot_be_made(app, kwargs, param, text):
    client, svc = app
    e = error_of(add_voice(client, **kwargs), 400)
    assert e["param"] == param and text in e["message"] and svc.calls == []


def test_the_longest_name_a_voice_and_a_consent_may_have(app):
    client, _ = app
    assert add_voice(client, name="名" * 256).status_code == 200
    assert add_consent(client, name="名" * 256, language="x" * 35).status_code == 200
    assert error_of(add_consent(client, name="x" * 257), 400)["param"] == "name"
    assert error_of(add_consent(client, language="x" * 36), 400)["param"] == "language"


def test_voice_creation_needs_the_sample_the_name_and_the_key(app):
    client, _ = app
    assert error_of(client.post("/v1/audio/voices", headers=AUTH, data={"name": "x"}), 400)["param"] == "audio_sample"
    assert error_of(client.post("/v1/audio/voices", headers=AUTH, files={"audio_sample": ("a.wav", b"1234", "audio/wav")}), 400)["param"] == "name"
    error_of(add_voice(client, headers={}), 401)
    error_of(client.get("/v1/audio/voices"), 401)
    error_of(client.delete("/v1/audio/voices/voice_" + "0" * 32), 401)


def test_a_bad_sample_is_reported_by_its_field_name(tmp_path, monkeypatch):
    client, svc = make_app(tmp_path, monkeypatch)

    def speaker(payload):
        raise ValueError("prompt_audio is 0.10 s long, at least 0.5 s is needed")

    svc._speaker = speaker
    e = error_of(add_voice(client), 400)
    assert e["param"] == "audio_sample" and e["message"] == "audio_sample is 0.10 s long, at least 0.5 s is needed"
    assert not (tmp_path / "store").exists() or not any(files for _, _, files in os.walk(tmp_path / "store"))


def test_a_sample_over_the_upload_limit(tmp_path, monkeypatch):
    client, svc = make_app(tmp_path, monkeypatch, max_upload_bytes=100)
    e = error_of(add_voice(client, b"x" * 101), 413)
    assert e["param"] == "audio_sample" and "100 bytes" in e["message"] and svc.calls == []
    assert add_voice(client, b"x" * 100).status_code == 200


def test_the_number_of_custom_voices_is_limited(tmp_path, monkeypatch):
    client, _ = make_app(tmp_path, monkeypatch, max_custom_voices=2)
    first = add_voice(client, name="1").json()
    assert add_voice(client, name="2").status_code == 200
    assert "2 custom voices" in error_of(add_voice(client, name="3"), 400)["message"]
    client.delete(f"/v1/audio/voices/{first['id']}", headers=AUTH)
    assert add_voice(client, name="3").status_code == 200


# ---- consent recordings -------------------------------------------------------------------------------------------------------------------------------


def add_consent(client, name="Joseph", language="zh-HK", recording=None, headers=AUTH):
    return client.post("/v1/audio/voice_consents", headers=headers, data={"name": name, "language": language}, files={"recording": ("c.wav", recording or sine_wav(1.0), "audio/wav")})


def test_a_consent_recording_is_kept_listed_renamed_and_deleted(app, tmp_path):
    client, _ = app
    recording = sine_wav(1.2)
    r = add_consent(client, recording=recording)
    consent = r.json()
    assert r.status_code == 200 and set(consent) == {"id", "object", "name", "language", "created_at"}
    assert consent["id"].startswith("cons_") and (consent["object"], consent["name"], consent["language"]) == ("audio.voice_consent", "Joseph", "zh-HK")
    stored = [os.path.join(d, f) for d, _, files in os.walk(tmp_path / "store") for f in files]
    assert recording in [open(p, "rb").read() for p in stored] and all(os.stat(p).st_mode & 0o077 == 0 for p in stored)
    url = f"/v1/audio/voice_consents/{consent['id']}"
    assert client.get(url, headers=AUTH).json() == consent
    assert client.get("/v1/audio/voice_consents", headers=AUTH).json() == {"object": "list", "data": [consent], "first_id": consent["id"], "last_id": consent["id"], "has_more": False}
    renamed = client.post(url, json={"name": "J"}, headers=AUTH).json()
    assert renamed == {**consent, "name": "J"} and client.get(url, headers=AUTH).json() == renamed
    assert client.delete(url, headers=AUTH).json() == {"id": consent["id"], "object": "audio.voice_consent", "deleted": True}
    assert error_of(client.get(url, headers=AUTH), 404)["code"] == "consent_not_found"
    assert error_of(client.delete(url, headers=AUTH), 404)["code"] == "consent_not_found"
    assert error_of(client.post(url, json={"name": "J"}, headers=AUTH), 404)["code"] == "consent_not_found"
    assert not any(files for _, _, files in os.walk(tmp_path / "store"))
    assert client.get("/v1/audio/voice_consents", headers=AUTH).json() == {"object": "list", "data": [], "first_id": None, "last_id": None, "has_more": False}


def test_consent_recordings_are_listed_in_pages(app):
    client, _ = app
    ids = {add_consent(client, name=str(i)).json()["id"] for i in range(3)}
    page = client.get("/v1/audio/voice_consents?limit=2", headers=AUTH).json()
    assert len(page["data"]) == 2 and page["has_more"] is True and page["first_id"] == page["data"][0]["id"] and page["last_id"] == page["data"][1]["id"]
    rest = client.get(f"/v1/audio/voice_consents?limit=2&after={page['last_id']}", headers=AUTH).json()
    assert len(rest["data"]) == 1 and rest["has_more"] is False
    assert {c["id"] for c in page["data"] + rest["data"]} == ids
    assert client.get("/v1/audio/voice_consents", headers=AUTH).json()["has_more"] is False
    assert client.get("/v1/audio/voice_consents?limit=3", headers=AUTH).json()["has_more"] is False
    assert len(client.get("/v1/audio/voice_consents?limit=1", headers=AUTH).json()["data"]) == 1
    assert client.get("/v1/audio/voice_consents?limit=100", headers=AUTH).status_code == 200
    assert error_of(client.get("/v1/audio/voice_consents?limit=0", headers=AUTH), 400)["param"] == "limit"
    assert error_of(client.get("/v1/audio/voice_consents?limit=101", headers=AUTH), 400)["param"] == "limit"
    assert error_of(client.get("/v1/audio/voice_consents?after=cons_" + "0" * 32, headers=AUTH), 400)["param"] == "after"


def test_the_newest_consent_is_listed_first(app, monkeypatch):
    import api.voices

    client, _ = app
    clock = iter([1000, 3000, 2000])
    monkeypatch.setattr(api.voices, "time", SimpleNamespace(time=lambda: next(clock)))
    for name in ("old", "new", "middle"):
        add_consent(client, name=name)
    assert [c["name"] for c in client.get("/v1/audio/voice_consents", headers=AUTH).json()["data"]] == ["new", "middle", "old"]


def test_a_consent_recording_that_cannot_be_kept(app):
    client, _ = app
    assert error_of(add_consent(client, recording=b"not audio"), 400)["param"] == "recording"
    assert error_of(add_consent(client, name=""), 400)["param"] == "name"
    assert error_of(add_consent(client, language=""), 400)["param"] == "language"
    assert error_of(client.post("/v1/audio/voice_consents", headers=AUTH, data={"name": "x", "language": "en"}), 400)["param"] == "recording"
    error_of(add_consent(client, headers={}), 401)
    error_of(client.get("/v1/audio/voice_consents"), 401)
    assert client.get("/v1/audio/voice_consents", headers=AUTH).json()["data"] == []
    error_of(client.get("/v1/audio/voice_consents/..%2Fvoices", headers=AUTH), 404)


def test_a_consent_recording_over_the_upload_limit(tmp_path, monkeypatch):
    client, _ = make_app(tmp_path, monkeypatch, max_upload_bytes=1000)
    assert error_of(add_consent(client), 413)["param"] == "recording"


def test_a_voice_can_name_its_consent(app):
    client, _ = app
    consent = add_consent(client).json()
    r = add_voice(client, consent=consent["id"])
    assert r.status_code == 200 and "consent" not in r.json()


def test_a_server_can_require_consent(tmp_path, monkeypatch):
    client, svc = make_app(tmp_path, monkeypatch, require_voice_consent=True)
    e = error_of(add_voice(client), 400)
    assert e["param"] == "consent" and "REQUIRE_VOICE_CONSENT" in e["message"] and svc.calls == []
    consent = add_consent(client).json()
    assert add_voice(client, consent=consent["id"]).status_code == 200
    # clips sent with a request are a voice without registration: refused too
    e = error_of(speak(client, prompt_audio=b64(CLIP)), 400)
    assert e["param"] == "prompt_audio" and "REQUIRE_VOICE_CONSENT" in e["message"]
    e = error_of(speak(client, prompt_cache_id="pc_" + "0" * 32), 400)
    assert e["param"] == "prompt_cache_id" and "REQUIRE_VOICE_CONSENT" in e["message"]
    assert speak(client, voice="alloy", response_format="pcm").status_code == 200


# ---- models -------------------------------------------------------------------------------------------------------------------------------------------


def test_the_model_list(app):
    client, _ = app
    listed = client.get("/v1/models", headers=AUTH).json()
    assert listed["object"] == "list" and [m["id"] for m in listed["data"]] == ["jyutvoice"]
    model = listed["data"][0]
    assert set(model) == {"id", "object", "created", "owned_by"} and (model["object"], model["owned_by"]) == ("model", "hon9kon9ize")
    assert client.get("/v1/models/jyutvoice", headers=AUTH).json() == model
    e = error_of(client.get("/v1/models/tts-1", headers=AUTH), 404)
    assert e["code"] == "model_not_found"
    error_of(client.get("/v1/models"), 401)


# ---- settings -----------------------------------------------------------------------------------------------------------------------------------------


def test_voice_settings_by_default_and_from_the_environment(monkeypatch):
    import importlib

    import api.config

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cfg = APIConfig()
    assert cfg.voices_dirs == (os.path.join("playground", "voices"), os.path.join("playground", "voices.local"))
    assert (cfg.voice_store_dir, cfg.require_voice_consent, cfg.max_custom_voices, cfg.max_upload_bytes) == ("voice_store", False, 1000, 10 * 1024 * 1024)
    for entry in ("yue-low-1", "yue-high-1", "yue-low-2", "yue-high-2"):
        assert os.path.isfile(os.path.join(root, cfg.voices_dirs[0], entry + ".wav"))
    for name, value in (("VOICES_DIRS", "a, b"), ("VOICE_STORE_DIR", "/data/v"), ("REQUIRE_VOICE_CONSENT", "true"), ("MAX_CUSTOM_VOICES", "5"), ("MAX_UPLOAD_BYTES", "9")):
        monkeypatch.setenv(name, value)
    fresh = importlib.reload(api.config).APIConfig()
    assert (fresh.voices_dirs, fresh.voice_store_dir, fresh.require_voice_consent, fresh.max_custom_voices, fresh.max_upload_bytes) == (("a", "b"), "/data/v", True, 5, 9)
    monkeypatch.undo()
    importlib.reload(api.config)


# ---- the command-line client --------------------------------------------------------------------------------------------------------------------------


def run_client(tmp_path, *args, reply=tone(0.5)):
    """api/test_client.py against a server that records the request and answers `reply`: (request body, output file, printed text)."""
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(path=self.path, body=json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    out = tmp_path / "out.bin"
    script = os.path.join(os.path.dirname(__file__), "..", "api", "test_client.py")
    done = subprocess.run([sys.executable, script, "--url", f"http://127.0.0.1:{server.server_port}", "--text", "你好", "--output", str(out), *args], capture_output=True, text=True, timeout=60)
    server.server_close()
    assert done.returncode == 0, done.stderr
    return seen["body"], out.read_bytes(), done.stdout


def test_the_client_asks_for_a_voice_by_name_and_a_whole_wav_by_default(tmp_path):
    from api.audio import wav_bytes_from_pcm

    body, saved, printed = run_client(tmp_path, "--voice", "alloy", reply=wav_bytes_from_pcm(tone(0.5)))
    assert body == {"model": "jyutvoice", "input": "你好", "format": "wav", "stream": False, "voice": "alloy"}
    assert saved == wav_bytes_from_pcm(tone(0.5)) and "0.50 s of audio" in printed


@pytest.mark.parametrize("fmt", ["mp3", "opus", "aac", "flac"])
def test_the_client_saves_compressed_formats_untouched(tmp_path, fmt):
    reply = b"\x01\x02\x03" * 100
    body, saved, printed = run_client(tmp_path, "--voice", "alloy", "--format", fmt, "--stream", reply=reply)
    assert (body["format"], body["stream"]) == (fmt, True) and saved == reply
    assert "300 bytes" in printed and "s of audio" not in printed


def test_the_client_writes_the_real_sizes_into_a_streamed_wav(tmp_path):
    from api.audio import wav_header

    _, saved, printed = run_client(tmp_path, "--voice", "alloy", "--stream", reply=wav_header(None) + tone(0.5))
    assert struct.unpack("<I", saved[4:8])[0] == len(saved) - 8 and struct.unpack("<I", saved[40:44])[0] == len(saved) - 44 and "0.50 s of audio" in printed
