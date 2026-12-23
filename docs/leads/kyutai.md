# Kyutai STT 1B on Apple M3 (16 GB)

It runs locally with MLX, and the pause heads are readable per frame from Python.

Upstream: `delayed-streams-modeling` @ `4c4f65e`, `moshi` @ `e6a55d2`, `unmute` @ `e348e56`, `moshi_mlx` 0.2.12, `mlx` 0.26.5.

## Leads

Paths are under `third_party/`.

- `--vad` calls `step_with_extra_heads` and prints at `vad_heads[2][0,0,0] > 0.5`: confirmed, `dsm/scripts/stt_from_file_mlx.py:47,96-101`.
- `--vad` switches to the `-candle` repo, which has the extra heads: confirmed, same file lines 48-52; safetensors headers show 4 `extra_heads.*` tensors in `-candle`, 0 in `-mlx` and the plain repo.
- Heads are pause predictions at 0.5, 1, 2, 3 s: confirmed, `dsm/scripts/stt_from_mic_rust_server.py:21-24`.
- Semantic VAD documented only for the Rust server: partly wrong. https://kyutai.org/stt says so, but the README (line 169) documents `--vad`, and MLX works.
- 1B model is about 1B parameters, 0.5 s delay, English and French: confirmed, model card and `config.json` `stt_config` (size is consistent: 1.98 GB in bf16).
- Unmute smooths head 2, pause above 0.6, interrupt below 0.4: confirmed, `unmute/unmute/stt/speech_to_text.py:87-89,213`, `unmute/unmute/unmute_handler.py:354,387`. The smoothing is 0.01 s attack and release, so close to none at 80 ms frames.

## Reproduce

Run from the repo root.

```sh
git clone https://github.com/kyutai-labs/delayed-streams-modeling third_party/dsm
git -C third_party/dsm checkout 4c4f65e
uv venv third_party/kyutai-venv --python 3.12
uv pip install --python third_party/kyutai-venv/bin/python moshi_mlx==0.2.12
export HF_HOME=$PWD/data/kyutai/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1

mkdir -p data/kyutai/audio
mk() { say -v Samantha -o data/kyutai/$1.aiff "$2" && ffmpeg -y -i data/kyutai/$1.aiff -af apad=pad_dur=$3 -ar 24000 -ac 1 data/kyutai/audio/$1.wav; }
mk pauses "The meeting is on Tuesday. [[slnc 700]] Please send me the notes [[slnc 1500]] before lunch. [[slnc 3000]] Thank you very much." 4
mk midstop "I would like to order a pizza with" 6
mk clean "I would like to order a pizza with mushrooms." 6
mk cont "I would like to order a pizza with [[slnc 6000]] mushrooms." 0

third_party/kyutai-venv/bin/python third_party/dsm/scripts/stt_from_file_mlx.py --vad data/kyutai/audio/pauses.wav
third_party/kyutai-venv/bin/python scripts/kyutai_vad_probe.py data/kyutai/audio/*.wav third_party/dsm/audio/bria.mp3
# repeat with --quantize 8 and --quantize 4; CSVs land in data/kyutai/probe/
```

`cont` is `midstop` with the intonation of an unfinished sentence: only the 6 s gap before "mushrooms" is analysed.

## Heads

- `step_with_extra_heads` returns a list of 4 arrays, each `(1, 1, 6)`, softmaxed. One step is 80 ms (12.5 Hz).
- Head 0/1/2/3 = pause of 0.5/1/2/3 s. Class 0 is the pause probability (`moshi-src/rust/moshi-core/src/asr.rs:197-201` keeps only class 0).
- Classes 1-5: meaning not documented. The CSV has all 24 values.
- The heads react before the text: in `midstop`, head 2 passes 0.6 at 2.16 s and "with" is emitted at 2.40 s. Unmute flushes the STT with silence to get the last words.
- Upstream `--vad` prints "end of turn" repeatedly, because each new token re-arms it while the head is still high.

## Unfinished vs finished sentence

Class 0, by time after the audio goes silent (ffmpeg `silencedetect` at -45 dB).

| clip, head | 0.3 s | 0.5 s | 0.8 s | 1 s | 1.5 s | 2 s | 3 s |
|---|---|---|---|---|---|---|---|
| cont ("...with"), h2 | .24 | .86 | .49 | .50 | .67 | .93 | 1.0 |
| midstop ("...with"), h2 | .29 | .77 | .62 | .63 | .82 | .96 | 1.0 |
| clean ("...mushrooms."), h2 | .80 | .76 | .75 | .85 | .92 | .99 | 1.0 |
| cont, h3 | .20 | .82 | .28 | .32 | .45 | .58 | .92 |
| midstop, h3 | .21 | .71 | .38 | .45 | .63 | .69 | .91 |
| clean, h3 | .76 | .56 | .57 | .68 | .74 | .72 | .97 |

- Useful as a pause signal: in `pauses`, head 2 goes above 0.6 only during inserted silences.
- Weak as an "are they finished" signal on these clips: head 2 passes 0.6 at 0.25 s (clean), 0.36 s (cont), 0.42 s (midstop). A plain `> 0.6` rule would cut off the unfinished sentence.
- After that the unfinished clips stay lower for 1-2 s, mostly on head 3, so a higher threshold, a hold time or a text model may separate them.
- Only 3 synthetic TTS comparison clips. Test on real speech before deciding.

## Speed and memory

Five clips in one process, other jobs running on the machine, so timings are rough.

| | bf16 | q8 | q4 |
|---|---|---|---|
| real-time factor | 0.46-0.64 | 0.43-0.56 | 0.35-0.42 |
| median / p99 step, ms (budget 80) | 47 / 92 | 34 / 74 | 28 / 50 |
| steps over 80 ms, of 1047 | 13 | 7 | 2 |
| peak MLX memory, GB | 2.49 | 1.98 | 1.55 |
| peak process footprint, GB (`/usr/bin/time -l`) | 2.9 | 3.3 | 2.8 |

- Quantization is `mlx.nn.quantize` at load time (the probe's `--quantize`). The upstream file script only quantizes for `*.q4/.q8.safetensors` file names.
- Exclude `extra_heads` from quantization. Quantizing them too gave useless values (e.g. exactly 0.5 in two classes), with the transcript still looking fine.
- With heads excluded, on five clips: q8 mean head difference under 0.004, 1 frame crossing 0.6 differently; q4 under 0.012, 6 frames. Token frames differ slightly (q8 6, q4 36 of 1047).
- The process footprint does not drop because bf16 weights are loaded first. Saving pre-quantized weights should fix that: not tried.

## Sizes

| repo | `model.safetensors` | note |
|---|---|---|
| `kyutai/stt-1b-en_fr` | 1.98 GB | no extra heads |
| `kyutai/stt-1b-en_fr-mlx` | 1.98 GB | no extra heads |
| `kyutai/stt-1b-en_fr-candle` | 1.98 GB | use this one |

- Each also needs the Mimi codec (385 MB) and tokenizer (0.1 MB).
- Kyutai publishes no q4/q8 STT 1B for MLX. Third party, not tested: `efficient-nlp/stt-1b-en_fr-quantized` (GGUF, q4 557 MB, q8 1.05 GB).

## Licences and limits

- Code: MIT for Python, Apache-2.0 for Rust (`dsm/README.md:312-317`). `moshi_mlx` is MIT.
- Weights: CC-BY 4.0 (model cards). Attribution required. Downloads are anonymous and ungated.
- English and French only. 24 kHz mono input, 1920 samples per step.
- Text lags audio by 0.5 s.
- `max_steps` sets the stream length: 4096 is about 5.5 minutes. A 30 minute limit costs no time or memory.
- No echo cancellation in the Python or MLX path; Unmute relies on the browser's (`unmute/frontend/src/app/useMicrophoneAccess.ts:16`).
- Not checked: French, noise, more than one speaker.

## Start of stream (live microphone)

One recording, external microphone, speech level 0.02 RMS (the TTS clips are 0.17).

| Quiet before the first speech | Text |
|---|---|
| 0 to 0.32 s | complete |
| 0.48 s or more (zeros or real room noise) | none, for the whole stream |

- Upstream `stt_from_file_mlx.py` fails the same way, so it is the model on MLX, not the wrapper.
- The TTS clips do not fail, even at 0.1x level. Gain alone did not fix the recording.
- A pause of up to 4 s in the middle of a stream is fine.
- The first stream after loading is worse than later ones.
- Fix in `app/dictate.py`: feed the model from 0.4 s before the first speech; `KyutaiSTT` runs one throwaway stream at load.
