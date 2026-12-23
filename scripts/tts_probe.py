"""Speak sentences with Kyutai Pocket TTS, write wav files, print timings.

    third_party/tts-venv/bin/python scripts/tts_probe.py ["A sentence." ...]

Needs its own venv: see docs/leads/tts.md. The first run downloads about 225 MB into data/tts/hf.
"""

import argparse
import os
import resource
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "tts"
# Set before huggingface_hub is imported: project-local cache, never send a saved token.
os.environ["HF_HOME"] = str(OUT / "hf")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)

import numpy as np
from pocket_tts import TTSModel
from scipy.io import wavfile

SENTENCES = [
    "Sure.",
    "Your meeting is on March 14, 2027 at 3:45 PM, in room 208.",
    (
        "I looked through the notes from last week, and it seems the main thing still open is the "
        "budget review, which someone needs to finish before the team meets again on Friday."
    ),
    "Would you like me to read the rest of the message?",
    "Dr. Priya Raman from NASA will call you about the API.",
]


def speak(model, voice, text, path):
    """Return seconds to first chunk, total seconds and seconds of audio."""
    start = time.perf_counter()
    chunks, first = [], None
    for chunk in model.generate_audio_stream(voice, text):
        first = first or time.perf_counter() - start
        chunks.append(chunk.numpy())
    total = time.perf_counter() - start
    audio = np.concatenate(chunks)
    wavfile.write(path, model.sample_rate, (audio.clip(-1, 1) * 32767).astype(np.int16))
    return first, total, len(audio) / model.sample_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sentences", nargs="*", default=SENTENCES)
    parser.add_argument("--voice", default="alba", help="preset voice name")
    parser.add_argument("--int8", action="store_true", help="int8 dynamic quantization")
    args = parser.parse_args()

    start = time.perf_counter()
    model = TTSModel.load_model(quantize=args.int8)
    loaded = time.perf_counter()
    voice = model.get_state_for_audio_prompt(args.voice)
    print(f"model load {loaded - start:.2f} s, voice load {time.perf_counter() - loaded:.2f} s")

    print(f"{'file':>8} {'first s':>8} {'total s':>8} {'audio s':>8} {'RTF':>5}  text")
    for i, text in enumerate(args.sentences, 1):
        first, total, seconds = speak(model, voice, text, OUT / f"s{i}.wav")
        print(f"s{i}.wav".rjust(8), f"{first:8.3f} {total:8.2f} {seconds:8.2f}", end=" ")
        print(f"{total / seconds:5.2f}  {text[:40]}")
    # ru_maxrss is in bytes on macOS.
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
