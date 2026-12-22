from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from ..models.base import TurnDetector
from .data import Pause

# An edit sees the causal clip and its pause (word times, pause start) and returns new audio.
Edit = Callable[[np.ndarray, int, Pause], np.ndarray]


def score_pauses(
    detector: TurnDetector, pauses: Iterable[Pause], edit: Edit | None = None
) -> pd.DataFrame:
    records = []
    for pause in pauses:
        audio = pause.audio if edit is None else edit(pause.audio, pause.sr, pause)
        records.append(
            {
                "id": pause.turn_id,
                "span_index": pause.index,
                "label": pause.label,
                "duration": pause.duration,
                "cohort": pause.cohort,
                "p_eot": detector.score(audio, pause.sr),
            }
        )
    return pd.DataFrame(records)
