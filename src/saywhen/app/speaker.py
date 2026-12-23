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

STOP = "\0"  # a line with only this: drop what is queued and stop the sound now


def main():
    model = TTSModel.load_model()
    voice = model.get_state_for_audio_prompt("alba")
    lines: queue.Queue[tuple[int, str]] = queue.Queue()
    ready: queue.Queue[tuple[int, str]] = queue.Queue()
    turn = 0  # sentences from before the last STOP carry an older number and are skipped
    playing: subprocess.Popen | None = None

    def read():  # its own thread, so that STOP is seen while a sentence is being made
        nonlocal turn
        for line in sys.stdin:
            if line.strip() == STOP:
                turn += 1
                if playing:
                    playing.terminate()
            elif line.strip():
                lines.put((turn, line))
        os._exit(0)

    def play():  # its own thread, so the next sentence is made while this one plays
        nonlocal playing
        while True:
            made_in, path = ready.get()
            if made_in == turn:
                playing = subprocess.Popen(["afplay", path])
                playing.wait()
            os.unlink(path)

    threading.Thread(target=read, daemon=True).start()
    threading.Thread(target=play, daemon=True).start()
    print("ready", flush=True)
    while True:
        asked_in, line = lines.get()
        if asked_in != turn:
            continue
        audio = np.concatenate([c.numpy() for c in model.generate_audio_stream(voice, line)])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as file:
            wavfile.write(file, model.sample_rate, (audio.clip(-1, 1) * 32767).astype(np.int16))
        ready.put((asked_in, file.name))


if __name__ == "__main__":
    main()
