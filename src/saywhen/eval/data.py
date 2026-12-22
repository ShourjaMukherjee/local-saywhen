"""eot-bench turns, cut into one causal clip per annotated pause."""

import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "eot-bench-data" / "data"
# Upstream scores Smart Turn once, this far into each pause.
SCORE_POINT = 0.2
MIN_HOLD = 0.2
MAX_HOLD = 5.0


@dataclass
class Pause:
    turn_id: str
    index: int
    label: str  # "hold" or "eot"
    start: float
    duration: float
    cohort: str
    words: list[dict]
    audio: np.ndarray  # from the start of the turn to SCORE_POINT into the pause
    sr: int


def is_scored(label: str, duration: float) -> bool:
    """Upstream drops short and very long holds; every end of turn counts."""
    return label == "eot" or MIN_HOLD - 1e-6 <= duration <= MAX_HOLD + 1e-6


def rows(language: str, columns: list[str] | None = None) -> Iterator[dict]:
    files = sorted((DATA_DIR / language).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data for {language}: run scripts/download_data.py {language}")
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def durations(language: str) -> Iterator[tuple[str, float]]:
    """(label, duration) of every scored pause, without decoding audio."""
    for row in rows(language, ["silence_spans"]):
        for span in row["silence_spans"]:
            duration = round(span["end"] - span["start"], 6)
            if is_scored(span["label"], duration):
                yield span["label"], duration


def pauses(language: str) -> Iterator[Pause]:
    for row in rows(language):
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        for index, span in enumerate(row["silence_spans"]):
            duration = round(span["end"] - span["start"], 6)
            if not is_scored(span["label"], duration):
                continue
            # Rounding and floor match upstream io.py, so the clip is sample-exact.
            cut = int(np.floor(round(span["start"] + SCORE_POINT, 6) * sr + 1e-6))
            yield Pause(
                turn_id=row["id"],
                index=index,
                label=span["label"],
                start=span["start"],
                duration=duration,
                cohort=row["cohort"],
                words=row["words"],
                audio=audio[:cut],
                sr=sr,
            )
