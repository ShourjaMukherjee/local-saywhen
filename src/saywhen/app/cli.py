"""saywhen: press the hotkey and speak; the words appear in the focused text box as you talk.

saywhen                  wait for the hotkey (ctrl+alt+space); press again to stop early
saywhen --file a.wav     transcribe a file through the same pipeline and print the result
"""

import argparse
import queue
import subprocess
import threading
import time

import numpy as np

from saywhen.app.dictate import Dictation, Result
from saywhen.models.base import resample
from saywhen.models.kyutai_stt import FRAME, SAMPLE_RATE

HOTKEY = "<ctrl>+<alt>+<space>"
SOUND_START = "/System/Library/Sounds/Tink.aiff"
SOUND_END = "/System/Library/Sounds/Pop.aiff"


def file_frames(path: str):
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = resample(audio[:, 0], sr, SAMPLE_RATE)
    for start in range(0, len(audio) - FRAME + 1, FRAME):
        yield audio[start : start + FRAME]


def mic_frames(stop: threading.Event, on_frame=lambda frame: None):
    import sounddevice as sd

    blocks: queue.Queue[np.ndarray] = queue.Queue()
    with sd.InputStream(
        channels=1,
        dtype="float32",
        samplerate=SAMPLE_RATE,
        blocksize=FRAME,
        callback=lambda data, *_: blocks.put(data[:, 0].copy()),
    ):
        while not stop.is_set():
            try:
                frame = blocks.get(timeout=0.2)
            except queue.Empty:
                continue
            on_frame(frame)
            yield frame


def report(result: Result, seconds: float) -> None:
    asked = " ".join(f"{t}s:{p}" for t, p in result.events) or "none"
    print(f"\n[{result.reason}] {result.audio_s:.1f}s audio in {seconds:.1f}s | asked: {asked}")


def play(sound: str) -> None:
    subprocess.Popen(["afplay", sound])


def listen(dictation: Dictation) -> None:
    from pynput import keyboard

    from saywhen.app.insert import Typist
    from saywhen.app.overlay import Overlay

    overlay = Overlay()
    pressed, stop, busy = threading.Event(), threading.Event(), threading.Event()

    def on_hotkey():
        (stop if busy.is_set() else pressed).set()

    def loop():
        while True:
            pressed.wait()
            pressed.clear()
            stop.clear()
            busy.set()
            overlay.visible = True
            play(SOUND_START)
            start = time.perf_counter()
            result = dictation.run(mic_frames(stop, overlay.push), on_text=Typist().type)
            if stop.is_set():
                result.reason = "stopped"
            overlay.visible = False
            play(SOUND_END)
            print(result.text)
            report(result, time.perf_counter() - start)
            busy.clear()

    with keyboard.GlobalHotKeys({HOTKEY: on_hotkey}):
        threading.Thread(target=loop, daemon=True).start()
        print(f"Ready. Press {HOTKEY} and speak. Ctrl+C quits.")
        overlay.run()  # AppKit needs the main thread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--file", help="transcribe this audio file, with no microphone and no typing"
    )
    parser.add_argument("--quantize", type=int, choices=[4, 8], help="bits for the STT weights")
    args = parser.parse_args()

    print("Loading models...")
    dictation = Dictation(args.quantize)
    if args.file:
        start = time.perf_counter()
        result = dictation.run(file_frames(args.file))
        print(result.text)
        report(result, time.perf_counter() - start)
        return
    listen(dictation)
