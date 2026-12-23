"""Word error rate, speed and memory of the dictation pipeline on eot-bench English turns.

uv run python scripts/stt_bench.py [--quantize 8] [--turns 60]

Run once per variant: peak memory is per process. Rows are appended to results/stt_bench.csv.
"""

import argparse
import csv
import io
import resource
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import soundfile as sf

from saywhen.app.dictate import Dictation
from saywhen.eval.data import rows
from saywhen.eval.wer import errors
from saywhen.models.base import resample
from saywhen.models.kyutai_stt import FRAME, SAMPLE_RATE

OUT = Path(__file__).resolve().parents[1] / "results" / "stt_bench.csv"
COHORTS = ("general", "accented")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quantize", type=int, choices=[4, 8])
    parser.add_argument("--turns", type=int, default=60, help="turns per cohort")
    args = parser.parse_args()

    dictation = Dictation(args.quantize)
    taken, edits, total = defaultdict(int), defaultdict(int), defaultdict(int)
    audio_s = busy_s = 0.0
    for row in rows("en", ["audio", "words", "cohort"]):
        cohort = row["cohort"]
        if cohort not in COHORTS or taken[cohort] >= args.turns:
            continue
        taken[cohort] += 1
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        audio = resample(audio, sr, SAMPLE_RATE)
        frames = [audio[i : i + FRAME] for i in range(0, len(audio) - FRAME + 1, FRAME)]
        start = time.perf_counter()
        result = dictation.run(frames)
        busy_s += time.perf_counter() - start
        audio_s += len(audio) / SAMPLE_RATE
        e, n = errors(" ".join(w["word"] for w in row["words"]), result.text)
        edits[cohort] += e
        total[cohort] += n

    record = {
        "weights": f"{args.quantize}-bit" if args.quantize else "bf16",
        "turns": sum(taken.values()),
        **{f"wer_{c}": round(100 * edits[c] / total[c], 2) for c in COHORTS},
        "realtime_factor": round(busy_s / audio_s, 3),
        "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
        "max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
    }
    OUT.parent.mkdir(exist_ok=True)
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        if new:
            writer.writeheader()
        writer.writerow(record)
    print(record)


if __name__ == "__main__":
    main()
