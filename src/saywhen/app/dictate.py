"""One dictation: frames in, text out. Kyutai transcribes, Silero finds silence, Smart Turn ends it."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from silero_vad import load_silero_vad

from saywhen.app.endpoint import Endpointer
from saywhen.models.base import resample
from saywhen.models.kyutai_stt import FRAME, SAMPLE_RATE, TEXT_DELAY_S, KyutaiSTT
from saywhen.models.smart_turn import SECONDS, SmartTurn

FRAME_S = FRAME / SAMPLE_RATE
VAD_RATE, VAD_CHUNK = 16000, 512
# Kyutai STT gives no text at all if the stream opens with 0.5 s or more of quiet (measured on a
# quiet microphone), so it is fed only from just before the first speech.
PREROLL_FRAMES = 5
ONSET_FRAMES = 2  # speech frames in a row that count as a start; one alone may be a click


@dataclass
class Result:
    text: str
    reason: str  # "model", "timeout", "no speech", "stopped" or "end of audio"
    audio_s: float
    events: list[tuple[float, float]]  # (time, Smart Turn score) for each question asked
    speech_s: float = 0.0  # audio that the VAD called speech
    peak: float = 0.0  # loudest sample, 1.0 is full scale


class Dictation:
    def __init__(self, quantize: int | None = None, **endpoint_options):
        self.stt = KyutaiSTT(quantize)
        self.turn = SmartTurn("cpu")
        self.vad = load_silero_vad(onnx=True)
        self.endpoint_options = endpoint_options

    def run(self, frames: Iterable[np.ndarray], on_text=lambda piece: None) -> Result:
        """Consume 24 kHz frames of 1920 samples until the turn ends or the frames run out."""
        self.stt.reset()
        self.vad.reset_states()
        recent = deque(maxlen=round(SECONDS / FRAME_S))
        pending = np.zeros(0, dtype=np.float32)
        pieces, events, elapsed, speech_s, peak = [], [], 0.0, 0.0, 0.0

        def ask() -> float:
            p = self.turn.score(np.concatenate(recent), SAMPLE_RATE)
            events.append((round(elapsed, 2), round(p, 3)))
            return p

        def hear(frame):
            piece, _ = self.stt.step(frame)
            if piece:
                pieces.append(piece)
                on_text(piece)

        endpoint = Endpointer(ask, **self.endpoint_options)
        reason = "end of audio"
        waiting = deque(maxlen=PREROLL_FRAMES)
        started, run_length = False, 0
        for frame in frames:
            elapsed += FRAME_S
            recent.append(frame)
            peak = max(peak, float(np.abs(frame).max()))
            pending = np.concatenate([pending, resample(frame, SAMPLE_RATE, VAD_RATE)])
            speech = False
            while len(pending) >= VAD_CHUNK:
                chunk, pending = pending[:VAD_CHUNK], pending[VAD_CHUNK:]
                speech |= self.vad(torch.from_numpy(chunk), VAD_RATE).item() >= 0.5
            run_length = run_length + 1 if speech else 0
            if started:
                hear(frame)
            else:
                waiting.append(frame)
                if run_length >= ONSET_FRAMES:
                    started = True
                    for held in waiting:
                        hear(held)
            speech_s += FRAME_S * speech
            if endpoint.update(speech and started, FRAME_S):
                reason = endpoint.reason
                break

        # The text runs 0.5 s behind the audio, so push silence through to get the last words.
        for _ in range(round((TEXT_DELAY_S + 0.5) / FRAME_S)):
            hear(np.zeros(FRAME, dtype=np.float32))
        return Result("".join(pieces).strip(), reason, elapsed, events, speech_s, peak)
