"""Voices by name, for `voice` of /v1/audio/speech.

Preset voices are reference clips in folders laid out like playground/voices (voices.json: [{"id", "name", "file", "aliases"?}] beside the clips); a later folder's voice
replaces an earlier one with the same id. OpenAI's voice names stand for presets (OPENAI_ALIASES, or the `aliases` of an entry).

Custom voices are made through the API, as OpenAI's are. Of a custom voice only the speaker vector is kept, not the clip; of a consent, the recording and its facts.
"""
import json
import logging
import os
import re
import secrets
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# OpenAI's voice names -> the shipped presets, by pitch
OPENAI_ALIASES = {
    "alloy": "yue-high-1", "ash": "yue-low-1", "ballad": "yue-low-2", "coral": "yue-high-2", "echo": "yue-low-1", "fable": "yue-low-2", "nova": "yue-high-1",
    "onyx": "yue-low-2", "sage": "yue-high-2", "shimmer": "yue-high-1", "verse": "yue-low-1", "marin": "yue-high-2", "cedar": "yue-low-2",
}  # fmt: skip


class PresetVoices:
    def __init__(self, directories):
        self.voices: Dict[str, dict] = {}  # id -> {"id", "name", "path"}
        own_aliases: Dict[str, str] = {}
        for directory in directories:
            index = os.path.join(directory, "voices.json")
            if not os.path.isfile(index):
                continue
            try:
                with open(index, encoding="utf-8") as f:
                    entries = list(json.load(f))
            except (OSError, ValueError, TypeError):
                logger.warning("preset voices: cannot read %s", index, exc_info=True)
                continue
            root = os.path.realpath(directory)
            for entry in entries:
                name = entry.get("id") if isinstance(entry, dict) else None
                file = entry.get("file") if name else None
                path = os.path.realpath(os.path.join(root, file)) if isinstance(file, str) else ""
                if not isinstance(name, str) or os.path.commonpath([root, path or os.sep]) != root or not os.path.isfile(path):
                    logger.warning("preset voices: entry %r of %s is left out (it needs an id and a file in that folder)", entry, index)
                    continue
                self.voices[name] = {"id": name, "name": str(entry.get("name") or name), "path": path}
                own_aliases.update({alias: name for alias in entry.get("aliases") or [] if isinstance(alias, str)})
        self.aliases = {alias: name for alias, name in {**OPENAI_ALIASES, **own_aliases}.items() if name in self.voices and alias not in self.voices}

    def find(self, name: str) -> Optional[dict]:
        return self.voices.get(self.aliases.get(name, name))

    def aliases_of(self, name: str) -> List[str]:
        return [alias for alias, target in self.aliases.items() if target == name]


class VoiceStore:
    """Custom voices and consent recordings, one file each, read from disk on every use (so several servers can share the folder)."""

    _VOICE = re.compile(r"^voice_[0-9a-f]{32}$")  # the ids made here: nothing else can ever name a file
    _CONSENT = re.compile(r"^cons_[0-9a-f]{32}$")

    def __init__(self, directory: str):
        self.directory = directory

    def _path(self, record_id: str, suffix: str = ".json") -> str:
        return os.path.join(self.directory, record_id + suffix)

    def _write(self, path: str, data: bytes) -> None:
        os.makedirs(self.directory, mode=0o700, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def _read(self, pattern, record_id: str) -> Optional[dict]:
        if not pattern.match(record_id):
            return None
        try:
            with open(self._path(record_id), encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, NotADirectoryError):
            return None

    def _all(self, pattern) -> List[dict]:
        try:
            names = os.listdir(self.directory)
        except FileNotFoundError:
            return []
        records = (self._read(pattern, name[: -len(".json")]) for name in names if name.endswith(".json"))
        return sorted((r for r in records if r is not None), key=lambda r: (r["created_at"], r["id"]))

    def _save(self, record: dict) -> dict:
        self._write(self._path(record["id"]), json.dumps(record, ensure_ascii=False).encode())
        return record

    # ---- voices ----
    def create_voice(self, name: str, embedding: list, consent: Optional[str]) -> dict:
        return self._save({"id": "voice_" + secrets.token_hex(16), "name": name, "created_at": int(time.time()), "consent": consent, "embedding": embedding})

    def voice(self, voice_id: str) -> Optional[dict]:
        return self._read(self._VOICE, voice_id)

    def voices(self) -> List[dict]:
        return self._all(self._VOICE)

    def delete_voice(self, voice_id: str) -> bool:
        if self.voice(voice_id) is None:
            return False
        os.remove(self._path(voice_id))
        return True

    # ---- consents ----
    def create_consent(self, name: str, language: str, recording: bytes) -> dict:
        consent_id = "cons_" + secrets.token_hex(16)
        self._write(self._path(consent_id, ".audio"), recording)
        return self._save({"id": consent_id, "name": name, "language": language, "created_at": int(time.time())})

    def consent(self, consent_id: str) -> Optional[dict]:
        return self._read(self._CONSENT, consent_id)

    def consents(self) -> List[dict]:
        return self._all(self._CONSENT)[::-1]  # newest first

    def rename_consent(self, consent_id: str, name: str) -> Optional[dict]:
        record = self.consent(consent_id)
        return None if record is None else self._save({**record, "name": name})

    def delete_consent(self, consent_id: str) -> bool:
        if self.consent(consent_id) is None:
            return False
        for suffix in (".json", ".audio"):
            if os.path.exists(self._path(consent_id, suffix)):
                os.remove(self._path(consent_id, suffix))
        return True


def voice_object(record: dict) -> dict:
    """A custom voice as the API shows it."""
    return {"id": record["id"], "object": "audio.voice", "type": "audio_sample", "name": record["name"], "created_at": record["created_at"]}


def consent_object(record: dict) -> dict:
    return {"id": record["id"], "object": "audio.voice_consent", "name": record["name"], "language": record["language"], "created_at": record["created_at"]}
