"""A local chat page for the agent loop.

uv run python -m saywhen.app.chat [--model 2b] [--no-voice]

Starts llama-server through agent/pi/serve.sh when none is running, then serves the page.
"""

import argparse
import atexit
import json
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


class Voice:
    """Microphone to text with the dictation model, and text to sound with speaker.py."""

    def __init__(self):
        from saywhen.app.cli import Mic
        from saywhen.app.dictate import Dictation
        from saywhen.models.smart_turn import SmartTurn

        self.dictation, self.mic, self.stop = Dictation(4), Mic(), threading.Event()
        self.turn = SmartTurn("cpu")
        self.speaker = None
        if TTS_PYTHON.exists():
            self.speaker = subprocess.Popen(
                [TTS_PYTHON, Path(__file__).with_name("speaker.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            atexit.register(self.speaker.terminate)
            self.speaker.stdout.readline()  # "ready"

    def listen(self, emit) -> None:
        """Ends on Stop, or when Smart Turn says after a pause that the speaker has finished."""
        from saywhen.app.endpoint import Endpointer
        from saywhen.models.kyutai_stt import FRAME, SAMPLE_RATE
        from saywhen.models.smart_turn import SECONDS

        recent = deque(maxlen=round(SECONDS * SAMPLE_RATE / FRAME))

        def frames():
            for frame in self.mic.frames(self.stop):
                recent.append(frame)
                yield frame

        self.stop.clear()
        score = lambda: self.turn.score(np.concatenate(recent), SAMPLE_RATE)
        endpoint = Endpointer(score, no_speech_s=15)
        result = self.dictation.run(frames(), lambda piece: emit({"text": piece}), endpoint)
        emit({"ended": result.reason})

    def say(self, sentence: str) -> None:
        if self.speaker:
            self.speaker.stdin.write(" ".join(sentence.split()) + "\n")
            self.speaker.stdin.flush()

    def hush(self) -> None:
        self.say("\0")  # speaker.py: STOP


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


class Chat:
    """One conversation. The lock keeps two browser tabs from mixing their turns."""

    def __init__(self, size: str, voice: Voice | None):
        self.size, self.voice = size, voice
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.emit = lambda event: None
        self.reset()

    def reset(self) -> None:
        tools = [self._reported(tool) for tool in example_tools(ROOT / "data/notes")]
        self.agent = Agent(ChatModel(f"{LLM}/v1", f"qwen3.5-{self.size}"), tools)

    def _reported(self, tool):
        def run(**arguments):
            result = tool.function(**arguments)
            self.emit({"tool": tool.name, "arguments": arguments, "result": str(result)})
            return result

        return replace(tool, function=run)

    def interrupt(self) -> None:
        """Stop the answer and the voice. The agent forgets the interrupted turn."""
        if self.lock.locked():
            self.cancel.set()
        if self.voice:
            self.voice.hush()

    def ask(self, text: str, emit, speak: bool) -> None:
        split = SentenceSplitter()
        say = self.voice.say if speak and self.voice else lambda sentence: None

        def on_text(piece: str) -> None:
            if self.cancel.is_set():
                raise InterruptedError
            emit({"text": piece})
            for sentence in split.feed(piece):
                say(sentence)

        with self.lock:
            self.emit = emit
            self.cancel.clear()
            try:
                self.agent.ask(text, on_text)
                for sentence in split.flush():
                    say(sentence)
            except InterruptedError:
                emit({"interrupted": True})
            except Exception as error:  # noqa: BLE001  the page shows the reason
                emit({"error": f"{type(error).__name__}: {error}"})


def handler(chat: Chat):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = PAGE.read_bytes().replace(b"{{MODEL}}", f"Qwen3.5 {chat.size}".encode())
            body = body.replace(b"{{VOICE}}", b"" if chat.voice else b"hidden")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()  # HTTP/1.0: no length, the stream ends when the socket closes
            if self.path == "/reset":
                return chat.reset()
            if self.path == "/hush":
                chat.interrupt()
                return None
            if self.path == "/stop":
                return chat.voice.stop.set()

            def emit(event: dict) -> None:
                self.wfile.write(json.dumps(event).encode() + b"\n")
                self.wfile.flush()

            if self.path == "/listen":
                return chat.voice.listen(emit)
            request = json.loads(body)
            chat.ask(request["message"], emit, request.get("speak", False))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["2b", "4b"], default="4b")
    parser.add_argument("--no-voice", action="store_true", help="text only: loads no speech model")
    args = parser.parse_args()
    start_llm(args.model)
    chat = Chat(args.model, None if args.no_voice else Voice())
    print(f"http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), handler(chat)).serve_forever()


if __name__ == "__main__":
    main()
