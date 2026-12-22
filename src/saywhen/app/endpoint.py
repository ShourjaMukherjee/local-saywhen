"""Decide when the speaker has finished: a short silence asks the turn model, a long one ends anyway."""

from collections.abc import Callable
from dataclasses import dataclass, field

_EPS = 1e-6  # frame times are summed floats


@dataclass
class Endpointer:
    score: Callable[[], float]  # P(end of turn) for the audio heard so far
    threshold: float = 0.5
    ask_after_s: float = 0.8  # a shorter pause is a breath between sentences, not an end
    ask_every_s: float = 0.3
    max_silence_s: float = 2.5  # end here whatever the model says
    no_speech_s: float = 6.0  # give up if nobody speaks
    reason: str = field(default="", init=False)
    _spoke: bool = field(default=False, init=False)
    _silence: float = field(default=0.0, init=False)
    _elapsed: float = field(default=0.0, init=False)
    _next_ask: float = field(default=0.0, init=False)

    def update(self, is_speech: bool, dt: float) -> bool:
        """Feed one frame. True means the turn has ended; `reason` says why."""
        self._elapsed += dt
        if is_speech:
            self._spoke, self._silence, self._next_ask = True, 0.0, self.ask_after_s
            return False
        if not self._spoke:
            return self._end("no speech") if self._elapsed + _EPS >= self.no_speech_s else False
        self._silence += dt
        if self._silence + _EPS >= self.max_silence_s:
            return self._end("timeout")
        if self._silence + _EPS >= self._next_ask:
            self._next_ask = self._silence + self.ask_every_s
            if self.score() >= self.threshold:
                return self._end("model")
        return False

    def _end(self, reason: str) -> bool:
        self.reason = reason
        return True
