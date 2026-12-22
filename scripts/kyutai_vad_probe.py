"""Write Kyutai STT text tokens and all extra-head values, one CSV row per 80 ms frame.

third_party/kyutai-venv/bin/python scripts/kyutai_vad_probe.py a.wav b.wav [--quantize 8]
"""

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import mlx.core as mx
import sentencepiece
import sphn
from huggingface_hub import hf_hub_download
from mlx import nn
from moshi_mlx import models, utils

REPO = "kyutai/stt-1b-en_fr-candle"  # the -mlx repo has no extra heads
SAMPLE_RATE = 24000
FRAME = 1920


def load(quantize):
    def fetch(name):
        return hf_hub_download(REPO, name, token=False)

    config = json.loads(Path(fetch("config.json")).read_text())
    lm_config = models.LmConfig.from_config_dict(config)
    model = models.Lm(lm_config)
    model.set_dtype(mx.bfloat16)
    model.load_pytorch_weights(fetch("model.safetensors"), lm_config, strict=True)
    if quantize:
        # Quantizing the 6-output extra heads ruins their values, so leave them alone.
        nn.quantize(
            model,
            bits=quantize,
            group_size=32 if quantize == 4 else 64,
            class_predicate=lambda path, m: (
                hasattr(m, "to_quantized") and not path.startswith("extra_heads")
            ),
        )
    mx.eval(model.parameters())
    mimi = models.mimi.Mimi(models.mimi_202407(32))
    mimi.load_pytorch_weights(fetch(config["mimi_name"]), strict=True)
    tokenizer = sentencepiece.SentencePieceProcessor(fetch(config["tokenizer_name"]))
    model.warmup()
    return model, mimi, tokenizer


def transcribe(path, model, mimi, tokenizer):
    for cache in model.transformer_cache:
        cache.reset()
    mimi.reset_state()
    gen = models.LmGen(
        model=model,
        max_steps=4096,
        text_sampler=utils.Sampler(top_k=25, temp=0),
        audio_sampler=utils.Sampler(top_k=250, temp=0.8),
        check=False,
    )
    audio = mx.array(sphn.read(path, sample_rate=SAMPLE_RATE)[0][:1])
    rows = []
    for i in range(audio.shape[-1] // FRAME):
        start = time.perf_counter()
        codes = mimi.encode_step(audio[:, None, i * FRAME : (i + 1) * FRAME])
        token, heads = gen.step_with_extra_heads(codes.transpose(0, 2, 1)[0])
        token = token[0].item()
        values = [head[0, 0].astype(mx.float32).tolist() for head in heads]
        ms = (time.perf_counter() - start) * 1000
        # 0 and 3 are padding tokens
        text = "" if token in (0, 3) else tokenizer.id_to_piece(token)
        rows.append(((i + 1) * FRAME / SAMPLE_RATE, text, values, ms))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--quantize", type=int, choices=[4, 8])
    parser.add_argument("--out", default="data/kyutai/probe")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model, mimi, tokenizer = load(args.quantize)
    print(f"load {time.perf_counter() - start:.1f}s, extra heads {len(model.extra_heads)}")

    suffix = f".q{args.quantize}" if args.quantize else ""
    for path in args.files:
        rows = transcribe(path, model, mimi, tokenizer)
        dest = out / f"{Path(path).stem}{suffix}.csv"
        heads, classes = len(rows[0][2]), len(rows[0][2][0])
        with dest.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["time_s", "token", "step_ms"]
                + [f"h{h}_c{c}" for h in range(heads) for c in range(classes)]
            )
            for t, text, values, ms in rows:
                writer.writerow(
                    [f"{t:.2f}", text, f"{ms:.1f}"] + [f"{v:.5f}" for head in values for v in head]
                )
        text = "".join(r[1] for r in rows).replace("▁", " ").strip()
        busy = sum(r[3] for r in rows) / 1000
        slowest = max(r[3] for r in rows)
        print(f"{path}: {text}")
        print(f"  {dest}, RTF {busy / rows[-1][0]:.3f}, slowest frame {slowest:.0f} ms")

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
    print(f"peak MLX {mx.get_peak_memory() / 1e9:.2f} GB, max RSS {rss:.2f} GB")


if __name__ == "__main__":
    main()
