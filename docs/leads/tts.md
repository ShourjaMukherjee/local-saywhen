# Kyutai Pocket TTS

Checked 2026-12-23 on an M3 MacBook, 16 GB. pocket-tts 4.0.1, English, voice `alba`.

**Verdict:** runs locally on CPU, fast enough to speak a reply sentence by sentence. Use the ungated weights; no voice cloning.

## Run

    uv venv third_party/tts-venv --python 3.12
    uv pip install --python third_party/tts-venv/bin/python pocket-tts "tokenizers<1"
    third_party/tts-venv/bin/python scripts/tts_probe.py            # 5 test sentences
    third_party/tts-venv/bin/python scripts/tts_probe.py "Hello."   # your text
    HF_HUB_OFFLINE=1 third_party/tts-venv/bin/python scripts/tts_probe.py   # after the first run

Output: `data/tts/s1.wav`, ... (24 kHz, mono, 16-bit). Each run overwrites them.

`tokenizers<1` is needed: 4.0.1 allows 1.0.0, then fails to load with `'Tokenizer' object has no attribute 'get_vocab_size'`. Tested with 0.23.3.

## Claims

| Claim | Status | Evidence |
|---|---|---|
| Code [kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts), PyPI `pocket-tts` | confirmed | installed 4.0.1 |
| Weights `kyutai/pocket-tts` are gated | confirmed | HF API `gated: auto`; page asks to log in and accept terms. Not used |
| Ungated `kyutai/pocket-tts-without-voice-cloning` exists | confirmed | HF API `gated: false`; anonymous download; the package falls back to it |
| Runs on CPU, locally | confirmed | timings below; a run with `HF_HUB_OFFLINE=1` works |
| Streaming API | confirmed | `generate_audio_stream()` yields chunks while generating |
| First chunk in about 200 ms | confirmed, faster here | 35 to 100 ms |
| About 6x real time on a MacBook Air M4 | confirmed on M3 | RTF 0.12 to 0.25 |
| Uses 2 CPU cores | not checked | code sets torch to 1 thread and decodes in a second thread |
| 100M parameters | not checked | |
| Can cancel mid-sentence | not checked | `stop=threading.Event()` in the signature; useful for interruption |
| English, French, German, Portuguese, Italian, Spanish, Dutch | English only tested | README (the model card omits Dutch) |

## Timings

Model loaded, one sentence at a time. RTF = synthesis time / audio time. Ranges over 3 runs.

| Sentence | First chunk (s) | Total (s) | Audio (s) | RTF |
|---|---|---|---|---|
| "Sure." | 0.05 to 0.10 | 0.16 to 0.24 | 1.0 | 0.16 to 0.25 |
| Date, time, room number | 0.04 | 0.63 to 0.74 | 5.0 to 5.4 | 0.12 to 0.15 |
| 32 words | 0.04 to 0.05 | 0.98 to 1.02 | 7.4 to 7.9 | 0.12 to 0.14 |
| Question, 11 words | 0.04 | 0.28 to 0.30 | 2.0 to 2.1 | 0.13 to 0.14 |
| Name and abbreviations | 0.04 | 0.40 to 0.43 | 3.0 to 3.4 | 0.13 to 0.14 |

| Cost | Value |
|---|---|
| Model load | 0.8 s (3.0 s on the first run) |
| Python import of the package | 2 to 6 s |
| Peak memory, whole process | 1.04 to 1.08 GB max RSS (0.94 GB footprint); about 0.4 GB of it is the import |
| Weights on disk | 231 MB (`data/tts/hf`): model 219 MB, voice 6 MB |
| Venv on disk | 788 MB |
| `--int8` | no gain: RTF 0.15 to 0.23, peak 1.15 GB (without `torchao`) |

Other work was running (load average 5 to 7), so treat these as upper-end figures.

## Intelligibility

The wav files of run 3, transcribed with `uv run saywhen --file` (Kyutai STT 1B). All words match; only punctuation and number format differ.

| Input | Transcript |
|---|---|
| Sure. | sure. |
| Your meeting is on March 14, 2027 at 3:45 PM, in room 208. | Your meeting is on March 14, 2027 at 3.45 p.m. in room 208. |
| I looked through the notes from last week, and it seems ... on Friday. | identical except one comma |
| Would you like me to read the rest of the message? | identical |
| Dr. Priya Raman from NASA will call you about the API. | identical |

Nobody has listened to them: naturalness is not checked.

## Voices and licences

- Code: MIT. Weights: CC BY 4.0.
- 26 preset voices, chosen by name: `get_state_for_audio_prompt("alba")`. Each has its own [licence](https://huggingface.co/kyutai/tts-voices):
  - `alba`: CC BY 4.0 (credit Alba MacKenna). `marius`, `javert`: CC0.
  - VCTK voices (`anna`, `vera`, ...): CC BY 4.0.
  - `cosette` (Expresso) and `jean` (EARS): **non-commercial only**.
- Cloning from a wav needs the gated weights. The ungated ones raise an error.
- Terms on both model cards: no "voice impersonation or cloning without explicit and lawful consent", no presenting generated audio as a real recording, no deceptive or harmful content.

## Project environment

**Conflicts on `sentencepiece`.** `moshi-mlx` requires `sentencepiece==0.2`; `pocket-tts` requires `>=0.2.1`.

| Package | `uv.lock` | TTS venv | Problem |
|---|---|---|---|
| sentencepiece | 0.2.0 | 0.2.3 | yes |
| tokenizers | 0.21.4 | 0.23.3 | none expected (`>=0.21`, `<1`) |
| torch | 2.16.0 | 2.16.0 | no |
| numpy | 2.2.6 | 2.5.5 | no (`>=2`) |
| huggingface-hub | 0.28.1 | 2.8.0 | no by range (`>=0.13`); not run with 0.28 |
| safetensors | 0.5.3 | 0.8.0 | no by range (`>=0.4`); not run with 0.5 |
| sounddevice | 0.5.0 | not a dependency | no |

Options: keep a separate venv and run TTS as its own process (works today), or override the `sentencepiece` pin with uv (not tested).

## Limits

- Long input is split into chunks of at most 50 tokens, generated one after another (read in code).
- Output length varies between runs (sampling, temperature 0.3).
- Memory with STT, TTS and a local LLM loaded together is not measured.
