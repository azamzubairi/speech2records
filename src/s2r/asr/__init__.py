"""Transcription stage (faster-whisper / CTranslate2)."""

from s2r.asr.transcriber import Transcriber, Transcript, build_prompt, resample

__all__ = ["Transcriber", "Transcript", "build_prompt", "resample"]
