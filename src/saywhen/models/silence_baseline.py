"""Silence-timeout detector: Silero VAD measures how long the clip has been quiet."""

import numpy as np
import torch
from silero_vad import load_silero_vad

from .base import resample

CHUNK = 512


class SileroSilence:
    sample_rate = 16000

    def __init__(self, timeout: float = 0.7, speech_threshold: float = 0.5):
        self.name = f"silero-timeout-{round(timeout * 1000)}ms"
        self.timeout = timeout
        self.speech_threshold = speech_threshold
        self.vad = load_silero_vad(onnx=True)

    def trailing_silence(self, audio: np.ndarray, sr: int) -> float:
        """Seconds since the last speech chunk; the clip length if there was none."""
        audio = torch.from_numpy(resample(audio, sr, self.sample_rate).copy())
        self.vad.reset_states()
        speech_end = 0
        for start in range(0, len(audio) - CHUNK + 1, CHUNK):
            chunk = audio[start : start + CHUNK]
            if self.vad(chunk, self.sample_rate).item() >= self.speech_threshold:
                speech_end = start + CHUNK
        return (len(audio) - speech_end) / self.sample_rate

    def score(self, audio: np.ndarray, sr: int) -> float:
        return float(self.trailing_silence(audio, sr) >= self.timeout)
