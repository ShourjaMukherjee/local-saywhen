"""Speaks each line of stdin with Pocket TTS. Runs in its own environment (docs/leads/tts.md):

third_party/tts-venv/bin/python src/saywhen/app/speaker.py

Imports nothing from saywhen: the two environments need different sentencepiece versions.
"""

import os
import queue
import subprocess
import sys
import tempfile
import threading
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
    ready: queue.Queue[str] = queue.Queue()

    def play():  # its own thread, so the next sentence is made while this one plays
        while True:
            path = ready.get()
            subprocess.run(["afplay", path], check=False)
            os.unlink(path)

    threading.Thread(target=play, daemon=True).start()
    print("ready", flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        audio = np.concatenate([c.numpy() for c in model.generate_audio_stream(voice, line)])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
            wavfile.write(file, model.sample_rate, (audio.clip(-1, 1) * 32767).astype(np.int16))
        ready.put(file.name)


if __name__ == "__main__":
    main()
