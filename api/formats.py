"""The audio formats of /v1/audio/speech (OpenAI's `response_format`), made from the service's 24 kHz mono PCM16: wav and pcm here, mp3 / opus / aac / flac by ffmpeg."""
import os
import subprocess
import tempfile
import threading
from typing import Iterable, Iterator

from api.audio import SAMPLE_RATE, wav_bytes_from_pcm, wav_header

MEDIA_TYPES = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac", "wav": "audio/wav", "pcm": "audio/pcm"}

_ENCODERS = {  # ffmpeg's output arguments
    "mp3": ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"],
    "opus": ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg"],
    "aac": ["-c:a", "aac", "-b:a", "96k", "-f", "adts"],
    "flac": ["-c:a", "flac", "-f", "flac"],
}
# Added for a stream: no header that wants the length known, and ogg pages sent every 20 ms instead of every second
_STREAMING = {"mp3": ["-write_xing", "0", "-id3v2_version", "0"], "opus": ["-page_duration", "20000"]}
_FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
_PCM_INPUT = ["-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0"]


def media_type(fmt: str) -> str:
    return MEDIA_TYPES[fmt]


def encode(pcm: bytes, fmt: str) -> bytes:
    """A whole file. ffmpeg writes to a real file, so that it can go back and put the length into the header."""
    if fmt == "pcm":
        return pcm
    if fmt == "wav":
        return wav_bytes_from_pcm(pcm)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "speech")
        done = subprocess.run([*_FFMPEG, *_PCM_INPUT, *_ENCODERS[fmt], out], input=pcm, capture_output=True, timeout=600)
        if done.returncode != 0:
            raise RuntimeError(f"ffmpeg could not encode {fmt}: {done.stderr.decode(errors='replace').strip()[-300:]}")
        with open(out, "rb") as f:
            return f.read()


def encode_stream(parts: Iterable[bytes], fmt: str) -> Iterator[bytes]:
    """The audio as it is made: `parts` (PCM, each as soon as it is synthesised) go in, encoded blocks come out. An error raised by `parts` is raised here; closing this
    generator stops the encoder and `parts`."""
    if fmt in ("pcm", "wav"):
        if fmt == "wav":
            yield wav_header(None)
        yield from parts
        return
    command = [*_FFMPEG, "-probesize", "32", "-analyzeduration", "0", *_PCM_INPUT, *_ENCODERS[fmt], *_STREAMING.get(fmt, []), "-flush_packets", "1", "pipe:1"]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    failure: list = []

    def feed() -> None:  # its own thread: writing and reading one pipe pair from a single thread can deadlock
        source = iter(parts)
        try:
            for part in source:
                try:
                    process.stdin.write(part)
                    process.stdin.flush()
                except (OSError, ValueError):  # the encoder is gone
                    break
        except BaseException as e:  # handed to the reader
            failure.append(e)
        finally:
            if hasattr(source, "close"):
                source.close()
            try:
                process.stdin.close()
            except OSError:
                pass

    feeder = threading.Thread(target=feed, name="audio-encoder-feed", daemon=True)
    feeder.start()
    try:
        while True:
            block = process.stdout.read1(65536)
            if not block:
                break
            yield block
        feeder.join()
        code = process.wait()
        if failure:
            raise failure[0]
        if code != 0:
            raise RuntimeError(f"ffmpeg could not encode {fmt}: {process.stderr.read().decode(errors='replace').strip()[-300:]}")
    finally:  # reached early when the client goes away: the feeder's next write then fails and it closes `parts`
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()
        process.stderr.close()
