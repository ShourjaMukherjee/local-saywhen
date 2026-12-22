"""Pipecat Smart Turn v3.2 on onnxruntime, preprocessing as in upstream inference.py."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import WhisperFeatureExtractor

from .base import resample

REPO = "pipecat-ai/smart-turn-v3"
REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "data" / "smart-turn"
SECONDS = 8


class SmartTurn:
    sample_rate = 16000

    def __init__(
        self, variant: str = "cpu", providers: tuple[str, ...] = ("CPUExecutionProvider",)
    ):
        """variant: "cpu" is int8 (8 MB), "gpu" is fp32 (32 MB), which eot-bench publishes."""
        self.name = f"smart-turn-v3.2-{variant}"
        path = hf_hub_download(
            REPO, f"{self.name}.onnx", revision=REVISION, local_dir=WEIGHTS_DIR, token=False
        )
        self.session = ort.InferenceSession(path, providers=list(providers))
        self.features = WhisperFeatureExtractor(chunk_length=SECONDS)

    def score(self, audio: np.ndarray, sr: int) -> float:
        window = SECONDS * self.sample_rate
        audio = resample(audio, sr, self.sample_rate)[-window:]
        audio = np.pad(audio, (window - len(audio), 0))
        inputs = self.features(
            audio,
            sampling_rate=self.sample_rate,
            return_tensors="np",
            padding="max_length",
            max_length=window,
            truncation=True,
            do_normalize=True,
        )
        features = inputs.input_features.astype(np.float32)
        return float(self.session.run(None, {"input_features": features})[0].item())
