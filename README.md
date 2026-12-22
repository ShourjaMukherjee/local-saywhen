# saywhen

Talk into any text box on your Mac. Fully local.

The hard part of dictation is not the transcription. It is knowing when you have finished.
This repo studies what open end-of-turn models listen to, by editing the audio and watching the score move.

**Status:** setup and baseline done. No ablation results yet.

## What works today

| Piece | State |
|---|---|
| Smart Turn v3.2 (8 MB, ONNX, CPU) | Runs at about 17 ms per clip on an M3 |
| Baseline | Reproduces the published eot-bench numbers for English and Hindi exactly |
| Audio edits | Silence, truncation, context mask, low-pass, noise, flat pitch, final-syllable compression, resynthesis control |
| Kyutai STT 1B (MLX) | Runs about 2x real time; pause heads readable per frame |

## Run it

    make test            # 247 tests, no downloads, a few seconds
    make data            # English and Hindi eval data, about 0.85 GB
    make repro-baseline  # about 2.5 min; fails if we drift from the published numbers

Needs macOS on Apple Silicon and [uv](https://docs.astral.sh/uv/).

## Layout

| Path | Content |
|---|---|
| `src/saywhen/edits/` | Audio edits. Pure, seeded, each with unit tests |
| `src/saywhen/models/` | Turn detector wrappers |
| `src/saywhen/eval/` | Data loading, scoring, metrics |
| `scripts/` | Data download, baseline check, Kyutai probe |
| `docs/leads/` | What was verified about each model and dataset, with evidence |

## Credits

- [Smart Turn](https://github.com/pipecat-ai/smart-turn) by Pipecat, BSD-2.
- [eot-bench](https://github.com/livekit/eot-bench) code and data by LiveKit. The data licence is stated as CC-BY 4.0 on the dataset card.
- [Kyutai STT](https://github.com/kyutai-labs/delayed-streams-modeling), weights CC-BY 4.0.
