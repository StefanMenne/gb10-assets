"""Saved voices for qwen-tts: <jobs_dir>/voices/<name>/voice.json plus the recording.

A saved voice is a short recording (3-20 s) with its exact transcript; a Speak job with ``voice`` gets both copied
in as reference_audio and reference_text (app.py), so the worker only ever sees a normal clone job. Job cleanup
touches only job directories, so the voices stay until they are deleted.
"""
from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from ..shared.schemas import Voice, check_file_name

AUDIO_EXTS = {"wav", "mp3", "flac", "ogg", "m4a", "aac", "opus"}
MAX_AUDIO_BYTES = 20 * 1024**2


class VoiceStore:
    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()

    def _dir(self, name: str) -> Path | None:
        """The directory of a voice, name compared case-insensitively."""
        if not self.root.is_dir():
            return None
        for d in self.root.iterdir():
            if d.is_dir() and d.name.casefold() == name.casefold() and (d / "voice.json").is_file():
                return d
        return None

    def list(self) -> list[Voice]:
        voices = []
        if self.root.is_dir():
            for f in self.root.glob("*/voice.json"):
                try:
                    voices.append(Voice.model_validate_json(f.read_text()))
                except ValueError:
                    continue
        return sorted(voices, key=lambda v: v.name.casefold())

    def get(self, name: str) -> Voice | None:
        d = self._dir(name)
        return Voice.model_validate_json((d / "voice.json").read_text()) if d else None

    def audio_path(self, name: str) -> Path | None:
        d = self._dir(name)
        if d is None:
            return None
        voice = Voice.model_validate_json((d / "voice.json").read_text())
        return d / voice.audio

    def save(self, voice: Voice, audio: BinaryIO, filename: str, replace: bool = False) -> Voice:
        ext = check_file_name(filename).rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in AUDIO_EXTS:
            raise ValueError(f"the recording must be one of {sorted(AUDIO_EXTS)}, not {filename!r}")
        voice = voice.model_copy(update={"audio": f"voice.{ext}", "created_at": datetime.now(timezone.utc)})
        with self._lock:
            old = self._dir(voice.name)
            if old and not replace:
                raise FileExistsError(f"a voice {old.name!r} exists already")
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.root / f".new-{voice.name}"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            try:
                size = 0
                with open(tmp / voice.audio, "wb") as out:
                    while chunk := audio.read(1024**2):
                        size += len(chunk)
                        if size > MAX_AUDIO_BYTES:
                            raise ValueError(f"the recording exceeds {MAX_AUDIO_BYTES // 1024**2} MB; 3-20 s are enough")
                        out.write(chunk)
                if not size:
                    raise ValueError("the recording is empty")
                (tmp / "voice.json").write_text(json.dumps(voice.model_dump(mode="json"), ensure_ascii=False, indent=1))
                if old:
                    shutil.rmtree(old)
                tmp.rename(self.root / voice.name)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        return voice

    def delete(self, name: str) -> bool:
        with self._lock:
            d = self._dir(name)
            if d is None:
                return False
            shutil.rmtree(d)
            return True
