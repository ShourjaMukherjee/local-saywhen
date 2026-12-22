"""saywhen: tap a key and speak; the words appear in the focused text box as you talk.

saywhen                  tap the right Option key to start, tap it again to stop
saywhen --file a.wav     transcribe a file through the same pipeline and print the result
"""

import argparse
import queue
import subprocess
import threading
import time
from collections import deque

import numpy as np

from saywhen.app.dictate import Dictation, Result
from saywhen.models.base import resample
from saywhen.models.kyutai_stt import FRAME, SAMPLE_RATE

SOUND_START = "/System/Library/Sounds/Tink.aiff"
SOUND_END = "/System/Library/Sounds/Pop.aiff"
PREROLL_FRAMES = 4  # audio from just before the tap, so the first word is not cut


def file_frames(path: str):
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = resample(audio[:, 0], sr, SAMPLE_RATE)
    for start in range(0, len(audio) - FRAME + 1, FRAME):
        yield audio[start : start + FRAME]


class Mic:
    """Stays open while the app runs: opening the device at each tap costs up to a second.

    Between dictations it keeps only the last few frames in memory.
    """

    def __init__(self):
        import sounddevice as sd

        self.recent = deque(maxlen=PREROLL_FRAMES)
        self.live: queue.Queue[np.ndarray] | None = None
        self.name = sd.query_devices(kind="input")["name"]
        self.stream = sd.InputStream(
            channels=1,
            dtype="float32",
            samplerate=SAMPLE_RATE,
            blocksize=FRAME,
            callback=self._on_audio,
        )
        self.stream.start()

    def _on_audio(self, data, *_):
        frame = data[:, 0].copy()
        (self.live.put if self.live else self.recent.append)(frame)

    def frames(self, stop: threading.Event):
        live = queue.Queue()
        for frame in list(self.recent):
            live.put(frame)
        self.live = live
        try:
            while not stop.is_set():
                try:
                    yield live.get(timeout=0.1)
                except queue.Empty:
                    continue
        finally:
            self.live = None


def report(result: Result, seconds: float) -> None:
    print(
        f"[{result.reason}] {result.audio_s:.1f}s audio ({result.speech_s:.1f}s speech, "
        f"peak {result.peak:.2f}) in {seconds:.1f}s"
    )


def play(sound: str) -> None:
    subprocess.Popen(["afplay", sound])


def listen(dictation: Dictation, save_audio: str | None) -> None:
    import soundfile as sf
    from pynput import keyboard

    from saywhen.app.insert import Typist
    from saywhen.app.overlay import Overlay

    mic = Mic()
    overlay = Overlay()
    pressed, stop, busy = threading.Event(), threading.Event(), threading.Event()

    def on_press(key):
        if key == keyboard.Key.alt_r:
            (stop if busy.is_set() else pressed).set()

    def dictate_once():
        play(SOUND_START)
        overlay.visible = True
        heard = []

        def frames():
            for frame in mic.frames(stop):
                overlay.push(frame)
                heard.append(frame)
                yield frame

        start = time.perf_counter()
        result = dictation.run(frames(), on_text=Typist().type)
        overlay.visible = False
        play(SOUND_END)
        print(repr(result.text))
        report(result, time.perf_counter() - start)
        if save_audio and heard:
            sf.write(save_audio, np.concatenate(heard), SAMPLE_RATE)

    def loop():
        while True:
            pressed.wait()
            pressed.clear()
            stop.clear()
            busy.set()
            dictate_once()
            busy.clear()

    with keyboard.Listener(on_press=on_press):
        threading.Thread(target=loop, daemon=True).start()
        print(f"Microphone: {mic.name}")
        print("Ready. Tap the right Option key to start, and again to stop. Ctrl+C quits.")
        overlay.run()  # AppKit needs the main thread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--file", help="transcribe this audio file, with no microphone and no typing"
    )
    parser.add_argument("--quantize", type=int, choices=[4, 8], help="bits for the STT weights")
    parser.add_argument("--save-audio", metavar="WAV", help="keep the last dictation, to debug it")
    args = parser.parse_args()

    print("Loading models...")
    dictation = Dictation(args.quantize)
    if args.file:
        start = time.perf_counter()
        result = dictation.run(file_frames(args.file))
        print(result.text)
        report(result, time.perf_counter() - start)
        return
    listen(dictation, args.save_audio)
