# saywhen

Talk into any text box on your Mac. Fully local.

**Status:** dictation works on a live microphone. Tested by one person on one Mac.

## Dictate

    uv run saywhen

Tap the right Option key and speak. The words appear in the focused text box as you talk.
Tap the key again to stop. A level meter shows while it records, and a sound marks the start and the end.

- The text runs about 0.6 s behind your voice. The speech model has a fixed 0.5 s delay.
- The microphone stays open while the app runs, so the first word is not cut. Audio is kept only during a dictation.
- A dictation stops by itself after 60 s without speech, or after 30 min.
- macOS asks for three permissions for your terminal app: Microphone, Accessibility and Input Monitoring.
- English and French only.

    uv run saywhen --file clip.wav   # same pipeline on a file
    uv run saywhen --quantize 4      # 4-bit speech model: less memory, faster
    uv run saywhen --mic MacBook     # pick the input device by part of its name

## A finding

Kyutai STT 1B gave no text at all when a stream opened with 0.5 s or more of quiet before speech from a quiet microphone.
With 0.32 s or less it transcribed everything. The upstream MLX script does the same.
So the app holds the audio until it hears speech, then feeds the model from 0.4 s before that.
Measured on one recording from one microphone.

## Talk to it

    uv run python -m saywhen.app.chat

Open http://127.0.0.1:8090 in Chrome or Safari. Click the wave button for voice mode: talk, and stop. Kyutai STT hears you, Smart Turn decides that you have finished, Qwen3.5 4B answers through a small agent loop with three tools, and Pocket TTS speaks the answer. Talk over the answer to interrupt it. The microphone button only dictates into the text box. The page lists what works and what does not.

Setup of the model and the voice: `docs/leads/pi.md`, `docs/leads/tts.md`.

## Speech model size

`scripts/stt_bench.py`, 120 English eot-bench turns per row, M3 with 16 GB.

| Weights | Word error, general | Word error, accented | Time per second of audio | MLX peak memory |
|---|---|---|---|---|
| 16-bit | 15.8% | 20.8% | 0.50 s | 2.49 GB |
| 8-bit | 16.1% | 20.4% | 0.51 s | 1.92 GB |
| 4-bit | 16.1% | 20.3% | 0.36 s | 1.55 GB |

- 4-bit costs no accuracy on this data and is the fastest: `uv run saywhen --quantize 4`.
- The error rates are too high as absolute values. The model writes "216-358" where the reference has "two sixteen three five eight", and each digit counts as an error. Number normalisation is not done yet.

## Next: turn detection

This repo also holds a study of end-of-turn models (Smart Turn, the Kyutai pause heads): audio edits, an evaluation path and a reproduced baseline.
Dictation does not use it. It is the base for a second project, a voice agent that must know when you have finished.

## What works today

| Piece | State |
|---|---|
| Dictation | Kyutai STT types the text; Silero VAD finds the first speech |
| Smart Turn v3.2 (8 MB, ONNX, CPU) | About 17 ms per clip on an M3 |
| Baseline | Reproduces the published eot-bench numbers for English and Hindi exactly |
| Audio edits | Silence, truncation, context mask, low-pass, noise, flat pitch, final-syllable compression, resynthesis control |
| Kyutai STT 1B (MLX) | About 2x real time; pause heads readable per frame |

## Run it

    make test            # 247 tests, no downloads, a few seconds
    make data            # English and Hindi eval data, about 0.85 GB
    make repro-baseline  # about 2.5 min; fails if we drift from the published numbers

Needs macOS on Apple Silicon and [uv](https://docs.astral.sh/uv/).

## Layout

| Path | Content |
|---|---|
| `src/saywhen/edits/` | Audio edits. Pure, seeded, each with unit tests |
| `src/saywhen/app/` | The dictation tool: pipeline, typing, level meter, CLI |
| `src/saywhen/models/` | Turn detector and speech-to-text wrappers |
| `src/saywhen/eval/` | Data loading, scoring, metrics |
| `scripts/` | Data download, baseline check, Kyutai probe |
| `docs/leads/` | What was verified about each model and dataset, with evidence |

## Credits

- [Smart Turn](https://github.com/pipecat-ai/smart-turn) by Pipecat, BSD-2.
- [eot-bench](https://github.com/livekit/eot-bench) code and data by LiveKit. The data licence is stated as CC-BY 4.0 on the dataset card.
- [Silero VAD](https://github.com/snakers4/silero-vad), MIT.
- [Kyutai STT](https://github.com/kyutai-labs/delayed-streams-modeling), weights CC-BY 4.0.
