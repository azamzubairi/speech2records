"""Durable capture of what was said, before anything tries to understand it.

Audio and its transcript hit disk *first*. Everything downstream — routing,
extraction, clarification — is a derived, retryable interpretation of a capture
that already exists.

Three reasons this ordering matters:

* A speaker in a greenhouse must never be asked to repeat themselves because a
  background service died. Losing an utterance is how a system stops being used.
* Old audio can be reprocessed with new models, so evaluation runs over a fixed,
  growing dataset instead of needing fresh recordings each time.
* The store *is* the corpus. Gold annotations attach to capture ids, so building
  the evaluation set is annotating what has already accumulated rather than a
  separate collection exercise.

Layout::

    data/
      audio/2026-09-07/<capture_id>.wav
      captures.jsonl                      append-only index, one JSON per line
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from s2r.audio import to_float_mono

log = logging.getLogger(__name__)


class Capture(BaseModel):
    """One recorded utterance and what has been derived from it so far."""

    id: str
    session_id: str
    created_at: dt.datetime
    audio_path: str | None = None
    sample_rate: int
    duration_s: float = 0.0

    transcript: str | None = None
    transcript_meta: dict[str, Any] = Field(default_factory=dict)

    domain: str | None = None
    turn: str = "initial"
    """`initial` for a new record, `clarification` for a fill-in answer. Kept so
    the corpus distinguishes the two, which have very different length and
    vocabulary profiles and should be reported separately."""

    record_type: str | None = None
    """The record type being filled in when this was recorded.

    `pending_fields` alone does not identify the ASR prior, because field names
    repeat across record types with different hints and units — `aufwandmenge`
    is kg/ha under one and l/ha under another. Without this, a clarification
    turn cannot be re-transcribed under the conditions it was recorded in."""

    pending_fields: list[str] = Field(default_factory=list)
    """Fields being asked for when this was recorded — the ASR prior in effect.
    Recorded so a field-conditioned-priming experiment can be reconstructed."""

    def with_transcript(self, text: str, meta: dict[str, Any]) -> Capture:
        return self.model_copy(update={"transcript": text, "transcript_meta": meta})


class CaptureStore:
    """Append-only store of captures. Safe to read while being written."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.audio_root = self.root / "audio"
        self.index_path = self.root / "captures.jsonl"

    def _ensure_dirs(self, day: dt.date) -> Path:
        directory = self.audio_root / day.isoformat()
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def save_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        session_id: str,
        domain: str | None = None,
        turn: str = "initial",
        record_type: str | None = None,
        pending_fields: list[str] | None = None,
    ) -> Capture:
        """Write the audio to disk and index it. Called before any model runs."""
        now = dt.datetime.now()
        capture_id = f"{now:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}"
        directory = self._ensure_dirs(now.date())
        path = directory / f"{capture_id}.wav"

        mono = _to_mono_int16(audio)
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(mono.tobytes())

        capture = Capture(
            id=capture_id,
            session_id=session_id,
            created_at=now,
            audio_path=str(path.relative_to(self.root)),
            sample_rate=sample_rate,
            duration_s=len(mono) / sample_rate if sample_rate else 0.0,
            domain=domain,
            turn=turn,
            record_type=record_type,
            pending_fields=pending_fields or [],
        )
        self.append(capture)
        log.info(
            "Captured %s (%.2fs, %d Hz, turn=%s) -> %s",
            capture_id,
            capture.duration_s,
            sample_rate,
            turn,
            path,
        )
        return capture

    def append(self, capture: Capture) -> None:
        """Append or replace a capture's index entry.

        Rewrites are appended rather than edited in place; `load_all` keeps the
        last entry per id. An append-only file cannot be corrupted by a crash
        midway through an update.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("a", encoding="utf-8") as handle:
            handle.write(capture.model_dump_json() + "\n")

    def load_all(self) -> list[Capture]:
        """Every capture, newest entry per id winning, in first-seen order."""
        if not self.index_path.is_file():
            return []
        captures: dict[str, Capture] = {}
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                captures[json.loads(line)["id"]] = Capture.model_validate_json(line)
            except (json.JSONDecodeError, KeyError, ValueError):
                log.warning("Skipping malformed capture index line: %.120s", line)
        return list(captures.values())

    def audio_file(self, capture: Capture) -> Path | None:
        if not capture.audio_path:
            return None
        return self.root / capture.audio_path


def _to_mono_int16(audio: np.ndarray) -> np.ndarray:
    """Downmix to mono 16-bit PCM, preserving the recorded level.

    The store keeps what the microphone delivered. Normalising here would
    make a silent recording indistinguishable from a loud one on disk.
    """
    data = np.asarray(audio)
    if data.dtype == np.int16 and data.ndim == 1:
        return data
    return np.round(to_float_mono(data) * 32767.0).astype(np.int16)
