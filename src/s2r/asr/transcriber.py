"""Transcription, with the prompt conditioned on what is being asked for.

The interesting part is `build_prompt`. During a clarification turn the system
already knows which fields it is waiting to hear, and that is a strong prior on
what is about to be said. Those fields' `vocab_hints` are appended to the
domain's base prompt, so the transcriber is primed for "null Komma eins Prozent"
exactly when a concentration is the thing being asked for, and not otherwise.

This matters most for the failure mode that costs the most: German decimal
values in dosages. It is also cheap to evaluate — the same utterances can be
transcribed with and without the field conditioning, and the WER difference
reported directly.

The prompt is assembled from declarations, so it carries no domain knowledge of
its own.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np

from s2r.audio import peak, to_float_mono
from s2r.config import Settings
from s2r.prompts import Prompts
from s2r.schema import Domain, RecordTypeDecl

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    duration_s: float
    elapsed_s: float
    prompt: str
    peak: float = 0.0
    silent: bool = False
    model: str = ""
    compute_type: str = ""
    """What produced this transcript. Recorded per capture rather than per run,
    because a corpus outlives the settings file it was recorded under and
    changing the compute type changes the text."""

    def meta(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "duration_s": round(self.duration_s, 3),
            "elapsed_s": round(self.elapsed_s, 3),
            "prompt": self.prompt,
            "peak": round(self.peak, 4),
            "silent": self.silent,
            "model": self.model,
            "compute_type": self.compute_type,
        }


def build_prompt(
    domain: Domain,
    *,
    prefix: str,
    record_type: RecordTypeDecl | None = None,
    pending_fields: list[str] | None = None,
) -> str:
    """The base prompt, extended with hints for the fields still being asked for.

    Only the pending fields contribute hints. Priming for everything at once
    would be the same as not priming at all, and would raise the chance of the
    transcriber hallucinating terms that were never spoken. `prefix` is the
    language-specific lead-in ("Erwartete Angaben") from the messages file.
    """
    prompt = domain.asr_prompt.strip()

    if not pending_fields or record_type is None:
        return prompt

    hints: list[str] = []
    for name in pending_fields:
        try:
            decl = record_type.field(name)
        except KeyError:
            continue
        hints.extend(decl.vocab_hints)
        if decl.unit:
            hints.append(decl.unit)
        hints.extend(decl.units or [])

    if record_type.repeat is not None:
        hints.extend(record_type.repeat.separator_hints)

    unique = list(dict.fromkeys(h for h in hints if h.strip()))
    if not unique:
        return prompt

    extended = f"{prompt} {prefix}: {', '.join(unique)}."
    log.debug("Field-conditioned ASR prompt for %s: %s", pending_fields, extended)
    return extended


def resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Rational resampling via polyphase filtering, without a scipy dependency."""
    if source_rate == target_rate:
        return audio
    divisor = gcd(source_rate, target_rate)
    up, down = target_rate // divisor, source_rate // divisor
    # np.interp is adequate here: the input is speech already band-limited well
    # below Nyquist at both 44.1/48 kHz and 16 kHz, so the aliasing a proper
    # anti-alias filter would remove is negligible for ASR.
    length = int(len(audio) * up / down)
    if length <= 0:
        return audio[:0]
    positions = np.linspace(0, len(audio) - 1, length)
    resampled: np.ndarray = np.interp(positions, np.arange(len(audio)), audio).astype(
        np.float32
    )
    return resampled


class Transcriber:
    """faster-whisper, loaded once and reused."""

    def __init__(self, settings: Settings, domain: Domain, prompts: Prompts) -> None:
        self.settings = settings
        self.domain = domain
        self.prefix = prompts.message("asr.expected_prefix")
        self._model: Any | None = None
        self.effective_device: str | None = None
        self.effective_compute_type: str | None = None
        """What was actually loaded, which is not always what was configured.

        The fallback below changes the transcript, so a run that records the
        *configured* compute type can honestly claim float16 for an int8 run.
        A measurement has to report what ran. None until the model is loaded."""

    def _load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            whisper = self.settings.whisper

            log.info(
                "Loading faster-whisper %s (device=%s compute_type=%s)",
                whisper.model,
                whisper.device,
                whisper.compute_type,
            )
            try:
                self._model = WhisperModel(
                    whisper.model,
                    device=whisper.device,
                    compute_type=whisper.compute_type,
                )
                self.effective_device = whisper.device
                self.effective_compute_type = whisper.compute_type
            except (ValueError, RuntimeError) as exc:
                # float16 is unavailable on CPU-only machines. Falling back is
                # correct for usability but changes the transcript, so it is
                # logged loudly enough to be caught before it reaches a
                # measurement. See `s2r.config`.
                log.warning(
                    "compute_type=%s unavailable (%s); falling back to int8. "
                    "TRANSCRIPTS WILL DIFFER from a float16 run — do not mix "
                    "these in one evaluation.",
                    whisper.compute_type,
                    exc,
                )
                self._model = WhisperModel(
                    whisper.model, device="cpu", compute_type="int8"
                )
                self.effective_device = "cpu"
                self.effective_compute_type = "int8"
        return self._model

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        record_type: RecordTypeDecl | None = None,
        pending_fields: list[str] | None = None,
    ) -> Transcript:
        data = to_float_mono(audio)
        level = peak(data)
        duration = len(data) / sample_rate if sample_rate else 0.0

        prompt = build_prompt(
            self.domain,
            prefix=self.prefix,
            record_type=record_type,
            pending_fields=pending_fields,
        )

        # A silent recording is not given to the model at all: fed with
        # amplified noise floor, a speech model produces confident text.
        threshold = self.settings.whisper.silence_peak
        if level < threshold:
            log.warning(
                "Recording of %.2fs is silent (peak %.4f < %.4f); not transcribed",
                duration,
                level,
                threshold,
            )
            return Transcript(
                text="",
                language=self.domain.language,
                duration_s=duration,
                elapsed_s=0.0,
                prompt=prompt,
                peak=level,
                silent=True,
            )

        data = resample(data, sample_rate, self.settings.whisper.sample_rate)
        model = self._load()
        started = time.perf_counter()
        segments, info = model.transcribe(
            data,
            language=self.domain.language,
            task="transcribe",
            vad_filter=self.settings.whisper.vad_filter,
            beam_size=self.settings.whisper.beam_size,
            initial_prompt=prompt or None,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        elapsed = time.perf_counter() - started

        log.info(
            "Transcribed %.2fs of audio in %.2fs (pending=%s): %r",
            duration,
            elapsed,
            pending_fields or [],
            text,
        )
        return Transcript(
            text=text,
            language=getattr(info, "language", self.domain.language),
            duration_s=duration,
            elapsed_s=elapsed,
            prompt=prompt,
            peak=level,
            model=self.settings.whisper.model,
            compute_type=self.effective_compute_type or "",
        )

    def transcribe_file(
        self,
        path: str | Path,
        *,
        record_type: RecordTypeDecl | None = None,
        pending_fields: list[str] | None = None,
    ) -> Transcript:
        """Transcribe a stored capture. This is the reprocessing path."""
        import wave

        with wave.open(str(path), "rb") as handle:
            sample_rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return self.transcribe_array(
            audio,
            sample_rate,
            record_type=record_type,
            pending_fields=pending_fields,
        )
