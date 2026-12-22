"""saywhen: press the hotkey and speak; the words appear in the focused text box as you talk.

saywhen                  wait for a tap of the right Option key; tap again to stop early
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
    print(
        f"[{result.reason}] {result.audio_s:.1f}s audio ({result.speech_s:.1f}s speech, "
        f"peak {result.peak:.2f}) in {seconds:.1f}s | asked: {asked}"
    )


def play(sound: str, wait: bool = False) -> None:
    (subprocess.run if wait else subprocess.Popen)(["afplay", sound])


def listen(dictation: Dictation, save_audio: str | None) -> None:
    import sounddevice as sd
    import soundfile as sf
    from pynput import keyboard

    from saywhen.app.insert import Typist
    from saywhen.app.overlay import Overlay

    overlay = Overlay()
    pressed, stop, busy = threading.Event(), threading.Event(), threading.Event()

    def on_press(key):
        if key == keyboard.Key.alt_r:
            (stop if busy.is_set() else pressed).set()

    def dictate_once():
        play(SOUND_START, wait=True)  # finish before the microphone opens, or it counts as speech
        overlay.visible = True
        heard = []

        def on_frame(frame):
            overlay.push(frame)
            heard.append(frame)

        start = time.perf_counter()
        result = dictation.run(mic_frames(stop, on_frame), on_text=Typist().type)
        if stop.is_set():
            result.reason = "stopped"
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
        print(f"Microphone: {sd.query_devices(kind='input')['name']}")
        print("Ready. Tap the right Option key and speak. Ctrl+C quits.")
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
