from typing import Protocol

import numpy as np
from scipy.signal import resample_poly


class TurnDetector(Protocol):
    name: str
    sample_rate: int

    def score(self, audio: np.ndarray, sr: int) -> float:
        """P(end of turn) for mono float32 audio heard so far."""
        ...


def resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if sr == target:
        return audio
    return resample_poly(audio, target, sr).astype(np.float32)
