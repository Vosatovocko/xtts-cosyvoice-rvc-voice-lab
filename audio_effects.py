"""Lightweight post-processing effects for generated mono audio."""

from __future__ import annotations

import numpy as np


def apply_audio_effects(
    audio: np.ndarray,
    sample_rate: int,
    *,
    pitch_semitones: float = 0.0,
    tone: str = "neutral",
    distortion: float = 0.0,
) -> np.ndarray:
    """Apply pitch shifting, broad EQ tone, and soft-clipping distortion.

    Pitch shifting preserves duration. Tone presets are broad equalization,
    not a change to the speaker's identity. Distortion is a normalized tanh
    waveshaper, blended with the dry signal.
    """
    if not -12.0 <= pitch_semitones <= 12.0:
        raise ValueError("pitch_semitones must be in [-12, 12].")
    if tone not in {"neutral", "warm", "bright", "dark", "telephone"}:
        raise ValueError("tone must be neutral, warm, bright, dark, or telephone.")
    if not 0.0 <= distortion <= 1.0:
        raise ValueError("distortion must be in [0, 1].")

    result = np.asarray(audio, dtype=np.float32).copy()
    if result.ndim != 1:
        raise ValueError("Audio effects expect mono 1-D audio.")
    if result.size == 0:
        return result

    if pitch_semitones:
        import librosa

        result = librosa.effects.pitch_shift(
            y=result,
            sr=sample_rate,
            n_steps=pitch_semitones,
        ).astype(np.float32)

    if tone != "neutral":
        from scipy.signal import butter, sosfilt

        nyquist = sample_rate / 2.0
        low_cut = min(250.0, nyquist * 0.35)
        high_cut = min(3_500.0, nyquist * 0.85)
        low = sosfilt(butter(2, low_cut, fs=sample_rate, btype="lowpass", output="sos"), result)
        high = result - sosfilt(
            butter(2, high_cut, fs=sample_rate, btype="lowpass", output="sos"),
            result,
        )
        mid = result - low - high

        gains_db = {
            "warm": (2.5, 0.0, -2.5),
            "bright": (-1.5, 0.0, 3.0),
            "dark": (1.5, 0.0, -4.0),
            "telephone": (-8.0, 0.0, -8.0),
        }[tone]
        low_gain, mid_gain, high_gain = (10 ** (gain / 20.0) for gain in gains_db)
        result = (low * low_gain + mid * mid_gain + high * high_gain).astype(np.float32)

        if tone == "telephone":
            band = sosfilt(
                butter(2, [min(300.0, nyquist * 0.4), min(3_400.0, nyquist * 0.9)],
                       fs=sample_rate, btype="bandpass", output="sos"),
                result,
            )
            result = band.astype(np.float32)

    if distortion:
        drive = 1.0 + 19.0 * distortion
        shaped = np.tanh(result * drive) / np.tanh(drive)
        result = ((1.0 - distortion) * result + distortion * shaped).astype(np.float32)

    return np.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
