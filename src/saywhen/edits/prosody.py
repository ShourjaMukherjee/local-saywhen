"""Pitch and duration edits with Praat PSOLA.

All three resynthesise the whole clip the same way, so Resynth measures the artefact the other
two also carry. Clips too short for pitch analysis are returned unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import parselmouth
from parselmouth.praat import call, run

from .base import Edit, register

_TIME_STEP = 0.01
_PITCH_FLOOR = 75.0
_PITCH_CEILING = 600.0
_MIN_DURATION_S = 6.4 / _PITCH_FLOOR


class _PsolaEdit(Edit):
    def _apply(self, x, sr, *, pause_onset_s, **_):
        if len(x) / sr < _MIN_DURATION_S:
            return x
        sound = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
        manipulation = call(sound, "To Manipulation", _TIME_STEP, _PITCH_FLOOR, _PITCH_CEILING)
        self._modify(sound, manipulation, pause_onset_s)
        # Praat draws random numbers for unvoiced stretches.
        run("random_initializeWithSeedUnsafelyButPredictably (0)")
        out = call(manipulation, "Get resynthesis (overlap-add)").values[0]
        run("random_initializeSafelyAndUnpredictably ()")
        n = self._output_length(len(x), sr, pause_onset_s)
        return np.pad(out[:n], (0, max(n - len(out), 0)))

    def _modify(self, sound, manipulation, pause_onset_s) -> None:
        self._set_durations(sound, manipulation, [(sound.xmin, 1.0)])

    def _set_durations(self, sound, manipulation, points) -> None:
        # Praat switches to a different synthesis routine when the duration tier is empty,
        # so every edit sets one.
        tier = call("Create DurationTier", "durations", sound.xmin, sound.xmax)
        for t, factor in points:
            call(tier, "Add point", t, factor)
        call([tier, manipulation], "Replace duration tier")

    def _output_length(self, n: int, sr: int, pause_onset_s: float | None) -> int:
        return n


@register
@dataclass(frozen=True)
class Resynth(_PsolaEdit):
    """Control: pitch and duration unchanged."""

    name: ClassVar[str] = "resynth"


@register
@dataclass(frozen=True)
class FlattenPitch(_PsolaEdit):
    """Set F0 to the clip's median. Same as Resynth if nothing is voiced."""

    name: ClassVar[str] = "flatten_pitch"

    def _modify(self, sound, manipulation, pause_onset_s):
        super()._modify(sound, manipulation, pause_onset_s)
        pitch = sound.to_pitch(
            time_step=_TIME_STEP, pitch_floor=_PITCH_FLOOR, pitch_ceiling=_PITCH_CEILING
        )
        f0 = pitch.selected_array["frequency"]
        if not np.any(f0 > 0):
            return
        median = float(np.median(f0[f0 > 0]))
        tier = call(manipulation, "Extract pitch tier")
        n_points = call(tier, "Get number of points")
        times = [call(tier, "Get time from index", i) for i in range(1, n_points + 1)]
        call(tier, "Remove points between", sound.xmin, sound.xmax)
        for t in times:
            call(tier, "Add point", t, median)
        call([tier, manipulation], "Replace pitch tier")


@register
@dataclass(frozen=True)
class CompressFinal(_PsolaEdit):
    """Scale the last window_s before the pause onset by factor, removing final lengthening."""

    name: ClassVar[str] = "compress_final"
    window_s: float = 0.3
    factor: float = 0.7

    def __post_init__(self):
        super().__post_init__()
        if self.window_s < 0 or self.factor <= 0:
            raise ValueError("window_s must be >= 0 and factor > 0")

    def shifted_pause_onset(self, pause_onset_s: float, clip_duration_s: float) -> float:
        """Pause onset in the edited clip."""
        start, end = self._window(clip_duration_s, pause_onset_s)
        if clip_duration_s < _MIN_DURATION_S:
            return end
        return end - (end - start) * (1 - self.factor)

    def _window(self, duration_s: float, pause_onset_s: float | None) -> tuple[float, float]:
        end = duration_s if pause_onset_s is None else min(max(pause_onset_s, 0.0), duration_s)
        return max(end - self.window_s, 0.0), end

    def _modify(self, sound, manipulation, pause_onset_s):
        start, end = self._window(sound.duration, pause_onset_s)
        if end <= start:
            super()._modify(sound, manipulation, pause_onset_s)
            return
        ramp = min(0.001, (end - start) / 4)
        points = [
            (start - ramp, 1.0),
            (start + ramp, self.factor),
            (end - ramp, self.factor),
            (end + ramp, 1.0),
        ]
        self._set_durations(sound, manipulation, points)

    def _output_length(self, n, sr, pause_onset_s):
        start, end = self._window(n / sr, pause_onset_s)
        return n - round((end - start) * (1 - self.factor) * sr)
