"""A local chat page with a voice mode.

uv run python -m saywhen.app.chat [--model 2b] [--no-voice]

The browser owns the microphone and the loudspeaker, because its echo cancellation is what lets
the user talk over the answer. This process owns the models:

    microphone frames -> Kyutai STT -> Smart Turn says "finished" -> agent -> Pocket TTS -> sound

Speech that starts while an answer is still running cancels that answer.
"""

import argparse
import atexit
import base64
import json
import queue
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from saywhen.agent import Agent, ChatModel, SentenceSplitter, example_tools

ROOT = Path(__file__).resolve().parents[3]
PAGE = Path(__file__).with_name("chat.html")
LLM = "http://127.0.0.1:8089"
PORT = 8090
TTS_PYTHON = ROOT / "third_party/tts-venv/bin/python"


def start_llm(size: str) -> None:
    def healthy() -> bool:
        try:
            return urllib.request.urlopen(f"{LLM}/health", timeout=1).status == 200
        except OSError:
            return False

    if healthy():
        return
    server = subprocess.Popen(
        [ROOT / "agent/pi/serve.sh", size], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    atexit.register(server.terminate)
    for _ in range(60):
        if healthy():
            return
        time.sleep(1)
    raise SystemExit("llama-server did not start: run agent/pi/serve.sh to see why")


class Speaker:
    """Pocket TTS in its own process (speaker.py). Sentences in, wav bytes out through `on_audio`."""

    def __init__(self, on_audio):
        self.process = subprocess.Popen(
            [TTS_PYTHON, Path(__file__).with_name("speaker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        atexit.register(self.process.terminate)
        self.process.stdout.readline()  # "ready"
        threading.Thread(target=self._read, args=(on_audio,), daemon=True).start()

    def say(self, answer: int, sentence: str) -> None:
        self.process.stdin.write(f"{answer}\t{' '.join(sentence.split())}\n")
        self.process.stdin.flush()

    def _read(self, on_audio) -> None:
        for line in self.process.stdout:
            answer, _, path = line.rstrip("\n").partition("\t")
            on_audio(int(answer), Path(path).read_bytes())
            Path(path).unlink()


class Ears:
    """Microphone frames from the browser, turned into text by the dictation model."""

    def __init__(self):
        from saywhen.app.dictate import Dictation
        from saywhen.models.smart_turn import SmartTurn

        self.dictation, self.turn = Dictation(4), SmartTurn("cpu")
        self.frames: queue.Queue[np.ndarray] = queue.Queue()
        self.mode = "off"  # "dictate": text for the box, no end. "talk": turns that get answers.

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        with self.frames.mutex:
            self.frames.queue.clear()

    def hear(self, mode: str, on_text) -> str:
        """One dictation, or one turn that Smart Turn ends. Returns early when the mode changes."""
        from saywhen.app.endpoint import Endpointer
        from saywhen.models.kyutai_stt import FRAME, SAMPLE_RATE
        from saywhen.models.smart_turn import SECONDS

        recent = deque(maxlen=round(SECONDS * SAMPLE_RATE / FRAME))

        def frames():
            while self.mode == mode:
                try:
                    recent.append(self.frames.get(timeout=0.1))
                except queue.Empty:
                    continue
                yield recent[-1]

        def finished() -> float:
            return self.turn.score(np.concatenate(recent), SAMPLE_RATE)

        endpoint = Endpointer(finished, no_speech_s=float("inf")) if mode == "talk" else None
        return self.dictation.run(frames(), on_text, endpoint).text


class Chat:
    def __init__(self, size: str, voice: bool):
        self.size = size
        self.events: queue.Queue[dict] = queue.Queue()
        self.lock = threading.Lock()  # one answer at a time
        self.cancel = threading.Event()
        self.answer = 0  # goes up at each interruption; sound made for an older answer is dropped
        self.reset()
        self.ears = self.speaker = None
        if voice:
            self.ears = Ears()
            self.speaker = Speaker(self._on_audio) if TTS_PYTHON.exists() else None
            threading.Thread(target=self._listen, daemon=True).start()

    def reset(self) -> None:
        tools = [self._reported(tool) for tool in example_tools(ROOT / "data/notes")]
        self.agent = Agent(ChatModel(f"{LLM}/v1", f"qwen3.5-{self.size}"), tools)

    def _reported(self, tool):
        def run(**arguments):
            result = tool.function(**arguments)
            self.events.put({"tool": tool.name, "arguments": arguments, "result": str(result)})
            return result

        return replace(tool, function=run)

    def _on_audio(self, answer: int, wav: bytes) -> None:
        if answer == self.answer:
            self.events.put({"audio": base64.b64encode(wav).decode()})

    def interrupt(self) -> None:
        """Stop the answer and its sound. The agent forgets the interrupted turn."""
        self.answer += 1
        if self.lock.locked():
            self.cancel.set()
        self.events.put({"hush": True})

    def ask(self, text: str, speak: bool) -> None:
        self.interrupt()
        threading.Thread(target=self._answer, args=(text, speak), daemon=True).start()

    def _answer(self, text: str, speak: bool) -> None:
        with self.lock:
            self.cancel.clear()
            answer, split = self.answer, SentenceSplitter()
            self.events.put({"user": text})

            def say(sentences) -> None:
                for sentence in sentences if speak and self.speaker else ():
                    self.speaker.say(answer, sentence)

            def on_text(piece: str) -> None:
                if self.cancel.is_set():
                    raise InterruptedError
                self.events.put({"text": piece})
                say(split.feed(piece))

            try:
                self.agent.ask(text, on_text)
                say(split.flush())
            except InterruptedError:
                self.events.put({"interrupted": True})
            except Exception as error:  # noqa: BLE001  the page shows the reason
                self.events.put({"error": f"{type(error).__name__}: {error}"})
            self.events.put({"done": True})

    def _listen(self) -> None:
        while True:
            mode = self.ears.mode
            if mode == "off":
                time.sleep(0.05)
                continue
            first = True

            def on_text(piece: str, talk=mode == "talk") -> None:
                nonlocal first
                # Words, not sound, interrupt: a cough or the echo of the answer rarely makes any.
                if first and talk:
                    self.interrupt()
                first = False
                self.events.put({"heard": piece})

            text = self.ears.hear(mode, on_text)
            if mode == "talk" and text and self.ears.mode == mode:
                self.ask(text, speak=True)


def handler(chat: Chat):
    listeners = 0  # a reloaded page opens a new /events; the old one must stop taking events

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            nonlocal listeners
            self.send_response(200)
            if self.path != "/events":
                body = PAGE.read_bytes().replace(b"{{MODEL}}", f"Qwen3.5 {chat.size}".encode())
                body = body.replace(b"{{VOICE}}", b"" if chat.ears else b"hidden")
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()  # HTTP/1.0: no length, the stream ends when the socket closes
            listeners += 1
            me = listeners
            while me == listeners:
                try:
                    event = chat.events.get(timeout=0.5)
                except queue.Empty:
                    event = {}  # keeps the connection checked, so a closed page is noticed
                try:
                    self.wfile.write(json.dumps(event).encode() + b"\n")
                    self.wfile.flush()
                except OSError:
                    return

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/audio":
                chat.ears.frames.put(np.frombuffer(body, dtype="<f4"))
            elif self.path == "/mode":
                chat.interrupt()
                chat.ears.set_mode(json.loads(body)["mode"])
            elif self.path == "/ask":
                chat.ask(json.loads(body)["message"], speak=False)
            elif self.path == "/hush":
                chat.interrupt()
            elif self.path == "/reset":
                chat.interrupt()
                chat.reset()
            self.send_response(204)
            self.end_headers()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["2b", "4b"], default="4b")
    parser.add_argument("--no-voice", action="store_true", help="text only: loads no speech model")
    args = parser.parse_args()
    start_llm(args.model)
    chat = Chat(args.model, voice=not args.no_voice)
    print(f"http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), handler(chat)).serve_forever()


if __name__ == "__main__":
    main()
