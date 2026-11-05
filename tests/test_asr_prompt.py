"""Field-conditioned ASR priming and the capture store.

`build_prompt` is the mechanism carried over from the prototype and generalised:
during a clarification turn the system knows which fields it is waiting for, and
primes the transcriber for exactly those. These tests pin the behaviour that
makes the priming experiment possible — no model is loaded.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from s2r.asr import Transcriber, build_prompt, resample
from s2r.capture import CaptureStore
from s2r.config import load_settings
from s2r.prompts import load_prompts
from s2r.schema import Domain, load_domain

PREFIX = "Erwartete Angaben"


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


def test_base_prompt_used_when_nothing_is_pending(domain: Domain) -> None:
    assert build_prompt(domain, prefix=PREFIX) == domain.asr_prompt.strip()


def test_pending_field_adds_its_hints(domain: Domain) -> None:
    record_type = domain.record_type("pflanzenschutz")
    prompt = build_prompt(
        domain, prefix=PREFIX, record_type=record_type, pending_fields=["konzentration"]
    )
    assert "Erwartete Angaben" in prompt
    assert "null Komma eins Prozent" in prompt


def test_priming_is_narrow(domain: Domain) -> None:
    """Only the pending field is primed.

    Priming for everything at once is the same as not priming, and raises the
    chance of hallucinating a term that was never spoken.
    """
    record_type = domain.record_type("pflanzenschutz")
    prompt = build_prompt(
        domain, prefix=PREFIX, record_type=record_type, pending_fields=["konzentration"]
    )
    assert "Previcur" not in prompt.split("Erwartete Angaben")[1]


def test_declared_unit_is_primed(domain: Domain) -> None:
    record_type = domain.record_type("pflanzenschutz")
    prompt = build_prompt(
        domain, prefix=PREFIX, record_type=record_type, pending_fields=["aufwandmenge"]
    )
    assert "l/ha" in prompt


def test_unknown_pending_field_is_ignored(domain: Domain) -> None:
    record_type = domain.record_type("ernte")
    assert (
        build_prompt(
            domain,
            prefix=PREFIX,
            record_type=record_type,
            pending_fields=["nicht_vorhanden"],
        )
        == domain.asr_prompt.strip()
    )


@pytest.mark.parametrize(("source", "target"), [(48_000, 16_000), (44_100, 16_000)])
def test_resample_length(source: int, target: int) -> None:
    audio = np.sin(np.linspace(0, 100, source)).astype(np.float32)
    out = resample(audio, source, target)
    assert abs(len(out) - target) <= 2


def test_resample_is_a_noop_at_target_rate() -> None:
    audio = np.zeros(10, dtype=np.float32)
    assert resample(audio, 16_000, 16_000) is audio


# --- capture store -------------------------------------------------------


def test_audio_is_durable_before_anything_interprets_it(tmp_path: Path) -> None:
    """The recording must survive whatever happens downstream."""
    store = CaptureStore(tmp_path)
    audio = (np.sin(np.linspace(0, 50, 16_000)) * 0.5).astype(np.float32)
    capture = store.save_audio(audio, 16_000, session_id="s1", turn="initial")

    assert store.audio_file(capture) is not None
    assert store.audio_file(capture).exists()  # type: ignore[union-attr]
    assert capture.duration_s == pytest.approx(1.0, abs=0.01)
    assert len(store.load_all()) == 1


def test_transcript_update_replaces_the_entry(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    audio = np.zeros(1600, dtype=np.float32)
    capture = store.save_audio(audio, 16_000, session_id="s1")
    store.append(capture.with_transcript("Beet drei gewässert.", {"language": "de"}))

    captures = store.load_all()
    assert len(captures) == 1, "an update must not create a second capture"
    assert captures[0].transcript == "Beet drei gewässert."


def test_capture_records_the_asr_prior(tmp_path: Path) -> None:
    """Needed to reconstruct a field-conditioned-priming experiment later."""
    store = CaptureStore(tmp_path)
    capture = store.save_audio(
        np.zeros(1600, dtype=np.float32),
        16_000,
        session_id="s1",
        turn="clarification",
        pending_fields=["konzentration"],
    )
    (loaded,) = store.load_all()
    assert loaded.turn == "clarification"
    assert loaded.pending_fields == ["konzentration"]
    assert capture.id == loaded.id


def test_malformed_index_lines_are_skipped(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    store.save_audio(np.zeros(1600, dtype=np.float32), 16_000, session_id="s1")
    with store.index_path.open("a", encoding="utf-8") as handle:
        handle.write("{ this is not json\n")
    assert len(store.load_all()) == 1


def test_store_preserves_the_recorded_level(tmp_path: Path) -> None:
    """A quiet stereo int16 recording must stay quiet on disk, not be normalised."""
    store = CaptureStore(tmp_path)
    quiet = (np.sin(np.linspace(0, 50, 16_000)) * 0.002 * 32767).astype(np.int16)
    amplitude = int(np.abs(quiet).max())
    capture = store.save_audio(
        np.stack([quiet, quiet], axis=1), 16_000, session_id="s1"
    )

    path = store.audio_file(capture)
    assert path is not None
    with wave.open(str(path)) as handle:
        frames = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    assert int(np.abs(frames).max()) == amplitude


# --- silence gate ---------------------------------------------------------


def test_silent_recording_is_not_transcribed(
    domain: Domain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Below the level threshold the model is never loaded; the transcript says why."""
    settings = load_settings()
    transcriber = Transcriber(settings, domain, load_prompts(settings, domain))

    def never() -> Any:
        raise AssertionError("model must not be loaded for a silent recording")

    monkeypatch.setattr(transcriber, "_load", never)
    noise = np.random.default_rng(0).standard_normal(16_000) * 0.001
    transcript = transcriber.transcribe_array(noise.astype(np.float32), 16_000)

    assert transcript.silent
    assert transcript.text == ""
    assert transcript.peak < settings.whisper.silence_peak
    assert transcript.meta()["silent"] is True
