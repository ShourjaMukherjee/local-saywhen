"""Synthetic audio fixtures."""

import numpy as np
import pytest

SR = 16_000
SPEECH_S = 2.0
TAIL_S = 0.6
NOISE_FLOOR = 0.002


@pytest.fixture
def sr() -> int:
    return SR


@pytest.fixture
def pause_onset() -> float:
    return SPEECH_S


@pytest.fixture
def noise_floor() -> float:
    return NOISE_FLOOR


@pytest.fixture
def voiced() -> np.ndarray:
    """Harmonic "syllables" with a gliding vibrato F0, then room tone."""
    t = np.arange(int(SPEECH_S * SR)) / SR
    f0 = 120 + 60 * t / SPEECH_S + 4 * np.sin(2 * np.pi * 5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    speech = sum(np.sin(k * phase) / k for k in range(1, 16))
    syllables = 0.15 + 0.85 * np.sin(np.pi * 4 * t) ** 2
    edge = np.minimum(1.0, np.minimum(t, SPEECH_S - t) / 0.02)
    audio = np.concatenate([0.25 * speech * syllables * edge, np.zeros(int(TAIL_S * SR))])
    audio += NOISE_FLOOR * np.random.default_rng(0).standard_normal(len(audio))
    return audio.astype(np.float32)


@pytest.fixture
def noise() -> np.ndarray:
    return (0.1 * np.random.default_rng(1).standard_normal(SR)).astype(np.float32)


@pytest.fixture
def silent() -> np.ndarray:
    return np.zeros(SR, dtype=np.float32)
