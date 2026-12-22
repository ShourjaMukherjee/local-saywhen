"""Kyutai STT 1B on MLX: streaming text and pause-head probabilities, one 80 ms frame at a time."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import sentencepiece
from huggingface_hub import hf_hub_download
from mlx import nn
from moshi_mlx import models, utils

REPO = "kyutai/stt-1b-en_fr-candle"  # the -mlx repo has no pause heads
CACHE = Path(__file__).resolve().parents[3] / "data" / "kyutai" / "hf" / "hub"
SAMPLE_RATE = 24000
FRAME = 1920
TEXT_DELAY_S = 0.5
MAX_SECONDS = 30 * 60  # one stream; a longer limit costs nothing
PAUSE_HORIZONS_S = (0.5, 1.0, 2.0, 3.0)
_PADDING_TOKENS = (0, 3)


class KyutaiSTT:
    def __init__(self, quantize: int | None = None):
        def fetch(name):
            return hf_hub_download(REPO, name, cache_dir=CACHE, token=False)

        config = json.loads(Path(fetch("config.json")).read_text())
        lm_config = models.LmConfig.from_config_dict(config)
        self.model = models.Lm(lm_config)
        self.model.set_dtype(mx.bfloat16)
        self.model.load_pytorch_weights(fetch("model.safetensors"), lm_config, strict=True)
        if quantize:
            # Quantized pause heads give garbage while the transcript still looks fine.
            nn.quantize(
                self.model,
                bits=quantize,
                group_size=32 if quantize == 4 else 64,
                class_predicate=lambda path, m: (
                    hasattr(m, "to_quantized") and not path.startswith("extra_heads")
                ),
            )
        mx.eval(self.model.parameters())
        self.mimi = models.mimi.Mimi(models.mimi_202407(32))
        self.mimi.load_pytorch_weights(fetch(config["mimi_name"]), strict=True)
        self.tokenizer = sentencepiece.SentencePieceProcessor(fetch(config["tokenizer_name"]))
        self.model.warmup()
        self.reset()
        # The first stream after loading transcribes worse than later ones, so spend it here.
        for _ in range(12):
            self.step(np.zeros(FRAME, dtype=np.float32))
        self.reset()

    def reset(self) -> None:
        for cache in self.model.transformer_cache:
            cache.reset()
        self.mimi.reset_state()
        self.gen = models.LmGen(
            model=self.model,
            max_steps=MAX_SECONDS * SAMPLE_RATE // FRAME,
            text_sampler=utils.Sampler(top_k=25, temp=0),
            audio_sampler=utils.Sampler(top_k=250, temp=0.8),
            check=False,
        )

    def step(self, frame: np.ndarray) -> tuple[str, list[float]]:
        """Feed 1920 samples at 24 kHz. Returns the text piece (maybe empty) and P(pause) per horizon."""
        codes = self.mimi.encode_step(mx.array(frame, dtype=mx.float32)[None, None, :])
        token, heads = self.gen.step_with_extra_heads(codes.transpose(0, 2, 1)[0])
        token = token[0].item()
        text = "" if token in _PADDING_TOKENS else self.tokenizer.id_to_piece(token)
        return text.replace("▁", " "), [head[0, 0, 0].item() for head in heads]
