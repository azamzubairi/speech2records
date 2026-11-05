"""Sample-format handling shared by the capture store and the transcriber.

Recordings arrive as whatever the source produced: int16 from a browser
microphone, float32 from a file, mono or interleaved stereo. Everything
downstream works on mono float32 in [-1, 1] at the recording's true level.

The level is deliberately preserved rather than normalised. A near-silent
recording must stay near-silent so it can be recognised as one; normalising
it turns the noise floor into full-scale hiss, which a speech model will then
try to read as speech.
"""

from __future__ import annotations

import numpy as np


def to_float_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix to mono float32 in [-1, 1] without changing the level."""
    data = np.asarray(audio)
    if np.issubdtype(data.dtype, np.integer):
        full_scale = float(np.iinfo(data.dtype).max) + 1.0  # int16 -> 32768
        data = data.astype(np.float32) / full_scale
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.clip(data, -1.0, 1.0).astype(np.float32)


def peak(audio: np.ndarray) -> float:
    """Largest absolute sample value; 0.0 for an empty array."""
    return float(np.max(np.abs(audio))) if audio.size else 0.0
