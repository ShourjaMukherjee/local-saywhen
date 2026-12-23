"""Pocket TTS as a process: "<id>\\t<sentence>" lines in, "<id>\\t<wav path>" lines out.

third_party/tts-venv/bin/python src/saywhen/app/speaker.py

It runs in its own environment (docs/leads/tts.md) and imports nothing from saywhen: the two
environments need different sentencepiece versions.
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ["HF_HOME"] = str(ROOT / "data/tts/hf")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)

import numpy as np
from pocket_tts import TTSModel
from scipy.io import wavfile


def main():
    model = TTSModel.load_model()
    voice = model.get_state_for_audio_prompt("alba")
    print("ready", flush=True)
    for line in sys.stdin:
        tag, _, sentence = line.rstrip("\n").partition("\t")
        audio = np.concatenate([c.numpy() for c in model.generate_audio_stream(voice, sentence)])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
            wavfile.write(file, model.sample_rate, (audio.clip(-1, 1) * 32767).astype(np.int16))
        print(f"{tag}\t{file.name}", flush=True)


if __name__ == "__main__":
    main()
