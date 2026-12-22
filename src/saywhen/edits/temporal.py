"""Edits that cut, extend or mask the clip in time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .base import Edit, cut_index, register

_TONE_S = 0.1
_FADE_S = 0.01


@register
@dataclass(frozen=True)
class Identity(Edit):
    name: ClassVar[str] = "identity"

    def _apply(self, x, sr, **_):
        return x


def _quietest_region(x: np.ndarray, length: int) -> np.ndarray:
    length = min(length, len(x))
    energy = np.concatenate([[0.0], np.cumsum(np.square(x, dtype=np.float64))])
    energy = energy[length:] - energy[:-length]
    # Digital zeros are padding, not room tone.
    nonzero = np.lib.stride_tricks.sliding_window_view(x != 0, length).all(axis=1)
    if nonzero.any():
        energy = np.where(nonzero, energy, np.inf)
    start = int(np.argmin(energy))
    return x[start : start + length]


def _loop(segment: np.ndarray, n: int, fade: int) -> np.ndarray:
    """Repeat segment to n samples with equal-power crossfades."""
    fade = min(fade, len(segment) // 2)
    theta = np.linspace(0, np.pi / 2, fade)
    out = np.zeros(n + len(segment))
    for start in range(0, n, len(segment) - fade):
        piece = segment.astype(np.float64)
        if fade:
            if start:
                piece[:fade] *= np.sin(theta)
            piece[-fade:] *= np.cos(theta)
        out[start : start + len(piece)] += piece
    return out[:n]


@register
@dataclass(frozen=True)
class AppendSilence(Edit):
    """Cut at the pause onset, then append digital zeros or the clip's own room tone.

    The speech before the cut stays bit-identical, so "zeros" can step at the join.
    """

    name: ClassVar[str] = "append_silence"
    duration_s: float = 0.5
    mode: str = "zeros"

    def __post_init__(self):
        super().__post_init__()
        if self.mode not in ("zeros", "room_tone"):
            raise ValueError(f"unknown mode: {self.mode!r}")
        if self.duration_s < 0:
            raise ValueError("duration_s must be >= 0")

    def _apply(self, x, sr, *, pause_onset_s, **_):
        prefix = x[: cut_index(len(x), sr, pause_onset_s)]
        n = round(self.duration_s * sr)
        tail = np.zeros(n, dtype=np.float32)
        if self.mode == "room_tone" and len(x) and n:
            fade = round(_FADE_S * sr)
            tone = _quietest_region(x, round(_TONE_S * sr))
            tail = _loop(tone, n, fade).astype(np.float32)
            if len(prefix):
                # Start the tail on the last speech sample to avoid a click.
                m = min(fade, n)
                ramp = 0.5 * (1 + np.cos(np.linspace(0, np.pi, m)))
                tail[:m] += (prefix[-1] - tail[0]) * ramp
        return np.concatenate([prefix, tail])


@register
@dataclass(frozen=True)
class TruncateAt(Edit):
    """Cut at pause onset + offset_s. Without an onset, offset_s is relative to the clip end."""

    name: ClassVar[str] = "truncate_at"
    offset_s: float = 0.0

    def _apply(self, x, sr, *, pause_onset_s, **_):
        anchor = len(x) / sr if pause_onset_s is None else pause_onset_s
        return x[: cut_index(len(x), sr, anchor + self.offset_s)]


@register
@dataclass(frozen=True)
class ContextMask(Edit):
    """Keep the last keep_last_s of the clip (not of the speech; truncate first for that).

    "drop" removes earlier audio, so the detector sees no artificial silence.
    "zero" silences it and keeps the timing.
    """

    name: ClassVar[str] = "context_mask"
    keep_last_s: float = 2.0
    mode: str = "drop"

    def __post_init__(self):
        super().__post_init__()
        if self.mode not in ("drop", "zero"):
            raise ValueError(f"unknown mode: {self.mode!r}")
        if self.keep_last_s < 0:
            raise ValueError("keep_last_s must be >= 0")

    def _apply(self, x, sr, **_):
        start = max(len(x) - round(self.keep_last_s * sr), 0)
        if self.mode == "drop":
            return x[start:]
        x[:start] = 0.0
        return x
