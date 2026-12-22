"""Low-pass filtering and additive noise."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .base import Edit, cut_index, register


@register
@dataclass(frozen=True)
class LowPass(Edit):
    """Zero-phase Butterworth low-pass: removes most words, keeps the melody."""

    name: ClassVar[str] = "low_pass"
    cutoff_hz: float = 400.0

    def _apply(self, x, sr, **_):
        if len(x) < 2 or self.cutoff_hz >= sr / 2:
            return x
        sos = butter(8, self.cutoff_hz, btype="lowpass", fs=sr, output="sos")
        # scipy's default padding is shorter than the filter's ringing and distorts the edges.
        padlen = min(sr // 20, len(x) - 1)
        return sosfiltfilt(sos, x.astype(np.float64), padlen=padlen)


def _noise(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    if kind == "white":
        return white
    spectrum = np.fft.rfft(white)
    spectrum[0] = 0.0
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))  # 1/f power
    return np.fft.irfft(spectrum, n)


@register
@dataclass(frozen=True)
class AddNoise(Edit):
    """Add white or pink noise at snr_db.

    SNR is measured before the pause onset, so trailing silence does not change the noise level.
    A passed rng overrides seed and is not part of key(). Clipping can raise the SNR slightly.
    """

    name: ClassVar[str] = "add_noise"
    snr_db: float = 20.0
    kind: str = "white"
    seed: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.kind not in ("white", "pink"):
            raise ValueError(f"unknown noise kind: {self.kind!r}")

    def _apply(self, x, sr, *, pause_onset_s, rng, **_):
        end = cut_index(len(x), sr, pause_onset_s) or len(x)
        if len(x) < 2 or not x[:end].any():
            return x
        power = np.mean(np.square(x[:end], dtype=np.float64))
        noise = _noise(self.kind, len(x), rng or np.random.default_rng(self.seed))
        noise *= np.sqrt(power / 10 ** (self.snr_db / 10) / np.mean(noise[:end] ** 2))
        return x + noise
