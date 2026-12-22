"""Edit base class and registry. Edits are frozen dataclasses; their fields are the parameters."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, ClassVar

import numpy as np


@dataclass(frozen=True)
class Word:
    text: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Edit:
    name: ClassVar[str]

    def __post_init__(self) -> None:
        # So that 1 and 1.0 give the same key().
        for f in fields(self):
            if f.type == "float":
                object.__setattr__(self, f.name, float(getattr(self, f.name)))

    @property
    def params(self) -> dict[str, Any]:
        return asdict(self)

    def key(self) -> str:
        """Stable cache key."""
        return f"{self.name}:{json.dumps(self.params, sort_keys=True, separators=(',', ':'))}"

    def apply(
        self,
        audio: np.ndarray,
        sr: int,
        *,
        pause_onset_s: float | None = None,
        words: list[Word] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Edit mono audio. Returns new float32 audio hard-clipped to [-1, 1]."""
        x = np.array(audio, dtype=np.float32)  # copy, so edits may work in place
        if x.ndim != 1:
            raise ValueError(f"audio must be mono, got shape {x.shape}")
        out = self._apply(x, sr, pause_onset_s=pause_onset_s, words=words, rng=rng)
        return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)

    def _apply(
        self,
        x: np.ndarray,
        sr: int,
        *,
        pause_onset_s: float | None,
        words: list[Word] | None,
        rng: np.random.Generator | None,
    ) -> np.ndarray:
        raise NotImplementedError


def cut_index(n: int, sr: int, time_s: float | None) -> int:
    """Sample index of time_s, clamped to the clip. None means the end."""
    if time_s is None:
        return n
    return min(max(round(time_s * sr), 0), n)


REGISTRY: dict[str, type[Edit]] = {}


def register[E: type[Edit]](cls: E) -> E:
    REGISTRY[cls.name] = cls
    return cls


def make_edit(name: str, params: Mapping[str, Any] | None = None) -> Edit:
    if name not in REGISTRY:
        raise KeyError(f"unknown edit {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](**(params or {}))
