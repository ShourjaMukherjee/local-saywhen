"""One dictation: audio frames in, text pieces out, until the frames stop."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from silero_vad import load_silero_vad

from saywhen.models.base import resample
from saywhen.models.kyutai_stt import FRAME, MAX_SECONDS, SAMPLE_RATE, TEXT_DELAY_S, KyutaiSTT

FRAME_S = FRAME / SAMPLE_RATE
VAD_RATE, VAD_CHUNK = 16000, 512
# Kyutai STT gives no text at all if the stream opens with 0.5 s or more of quiet (measured on a
# quiet microphone), so it is fed only from just before the first speech.
PREROLL_FRAMES = 5
ONSET_FRAMES = 2  # speech frames in a row that count as a start; one alone may be a click
IDLE_STOP_S = 60  # a forgotten dictation must not type into other windows for ever


@dataclass
class Result:
    text: str
    reason: str  # "stopped" (the frames ended), "idle" or "limit"
    audio_s: float
    speech_s: float  # audio that the VAD called speech
    peak: float  # loudest sample, 1.0 is full scale


class Dictation:
    def __init__(self, quantize: int | None = None):
        self.stt = KyutaiSTT(quantize)
        self.vad = load_silero_vad(onnx=True)

    def run(
        self, frames: Iterable[np.ndarray], on_text=lambda piece: None, endpoint=None
    ) -> Result:
        """Consume 24 kHz frames of 1920 samples until `frames` ends.

        Dictation has no automatic stop. A voice turn passes an `Endpointer` to end by itself.
        """
        self.stt.reset()
        self.vad.reset_states()
        pending = np.zeros(0, dtype=np.float32)
        waiting = deque(maxlen=PREROLL_FRAMES)
        pieces = []
        started, run_length = False, 0
        elapsed = speech_s = quiet_s = peak = 0.0

        def hear(frame):
            piece, _ = self.stt.step(frame)
            if piece:
                pieces.append(piece)
                on_text(piece)

        reason = "stopped"
        for frame in frames:
            elapsed += FRAME_S
            peak = max(peak, float(np.abs(frame).max()))
            pending = np.concatenate([pending, resample(frame, SAMPLE_RATE, VAD_RATE)])
            speech = False
            while len(pending) >= VAD_CHUNK:
                chunk, pending = pending[:VAD_CHUNK], pending[VAD_CHUNK:]
                speech |= self.vad(torch.from_numpy(chunk), VAD_RATE).item() >= 0.5
            run_length = run_length + 1 if speech else 0
            speech_s += FRAME_S * speech
            quiet_s = 0.0 if speech else quiet_s + FRAME_S
            if started:
                hear(frame)
            else:
                waiting.append(frame)
                if run_length >= ONSET_FRAMES:
                    started = True
                    for held in waiting:
                        hear(held)
            if endpoint and endpoint.update(speech and started, FRAME_S):
                reason = endpoint.reason
                break
            if quiet_s >= IDLE_STOP_S:
                reason = "idle"
                break
            if elapsed >= MAX_SECONDS - 2:
                reason = "limit"
                break

        # The text runs 0.5 s behind the audio, so push silence through to get the last words.
        if started:
            for _ in range(round((TEXT_DELAY_S + 0.5) / FRAME_S)):
                hear(np.zeros(FRAME, dtype=np.float32))
        return Result("".join(pieces).strip(), reason, elapsed, speech_s, peak)
