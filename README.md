# saywhen

Talk into any text box on your Mac. Fully local.

The hard part of dictation is not the transcription. It is knowing when you have finished.
This repo studies what open end-of-turn models listen to, by editing the audio and watching the score move.

**Status:** first dictation version works on audio files. Live use on a microphone is not yet confirmed. No ablation results yet.

## Dictate

    uv run saywhen

Press `ctrl+alt+space` and speak. The words appear in the focused text box as you talk.
A level meter shows while it records, and a sound marks the start and the end.
It stops when you finish: Smart Turn decides after 0.8 s of silence, and 2.5 s of silence always ends it.
Press the hotkey again to stop at once.

macOS asks for three permissions for your terminal app: Microphone, Accessibility and Input Monitoring.

    uv run saywhen --file clip.wav   # same pipeline on a file: prints text, the reason it ended, and each Smart Turn score
    uv run saywhen --quantize 4      # 4-bit speech model: less memory, faster

The speech model is English and French only.

## What works today

| Piece | State |
|---|---|
| Dictation | Kyutai STT types the text, Silero VAD finds silence, Smart Turn ends the turn |
| Smart Turn v3.2 (8 MB, ONNX, CPU) | About 17 ms per clip on an M3 |
| Baseline | Reproduces the published eot-bench numbers for English and Hindi exactly |
| Audio edits | Silence, truncation, context mask, low-pass, noise, flat pitch, final-syllable compression, resynthesis control |
| Kyutai STT 1B (MLX) | About 2x real time; pause heads readable per frame |

## Run it

    make test            # 252 tests, no downloads, a few seconds
    make data            # English and Hindi eval data, about 0.85 GB
    make repro-baseline  # about 2.5 min; fails if we drift from the published numbers

Needs macOS on Apple Silicon and [uv](https://docs.astral.sh/uv/).

## Layout

| Path | Content |
|---|---|
| `src/saywhen/edits/` | Audio edits. Pure, seeded, each with unit tests |
| `src/saywhen/app/` | The dictation tool: endpoint logic, typing, level meter, CLI |
| `src/saywhen/models/` | Turn detector and speech-to-text wrappers |
| `src/saywhen/eval/` | Data loading, scoring, metrics |
| `scripts/` | Data download, baseline check, Kyutai probe |
| `docs/leads/` | What was verified about each model and dataset, with evidence |

## Credits

- [Smart Turn](https://github.com/pipecat-ai/smart-turn) by Pipecat, BSD-2.
- [eot-bench](https://github.com/livekit/eot-bench) code and data by LiveKit. The data licence is stated as CC-BY 4.0 on the dataset card.
- [Silero VAD](https://github.com/snakers4/silero-vad), MIT.
- [Kyutai STT](https://github.com/kyutai-labs/delayed-streams-modeling), weights CC-BY 4.0.
