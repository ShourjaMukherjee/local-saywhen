"""Reproduce eot-bench's published Smart Turn v3.2 and VAD-baseline numbers."""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from saywhen.eval import data, metrics
from saywhen.eval.run import score_pauses
from saywhen.models.smart_turn import SmartTurn

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = (
    ROOT / "third_party/eot-bench/output/livekit__eot-bench-data__validation__min_silence_100ms"
)
# From output/<lang>/comparison/report.md at eot-bench d9b5675:
# cutoff % at 300 ms, cutoff % at 600 ms, latency ms at 5 % cutoff, at 10 % cutoff.
PUBLISHED = {
    "en": {"smart-turn": (46.8, 22.9, 1384, 956), "vad": (79.3, 33.4, 1600, 1130)},
    "hi": {"smart-turn": (42.6, 6.5, 639, 532), "vad": (49.5, 7.4, 700, 600)},
}
METRICS = ("cutoff%@300ms", "cutoff%@600ms", "ms@5%cutoff", "ms@10%cutoff")
TOLERANCE_POINTS = 2.0


def headline(policies: pd.DataFrame) -> tuple[float, ...]:
    return (
        100 * metrics.cutoff_at_latency(policies, 0.3),
        100 * metrics.cutoff_at_latency(policies, 0.6),
        1000 * metrics.latency_at_cutoff(policies, 0.05),
        1000 * metrics.latency_at_cutoff(policies, 0.10),
    )


def score_gap(scores: pd.DataFrame, language: str) -> str:
    """Per-pause difference from upstream's committed predictions."""
    files = list((UPSTREAM / language).glob("smart_turn*/predictions.parquet"))
    if not files:
        return "upstream predictions not found"
    theirs = pd.read_parquet(files[0])
    theirs = theirs[(theirs.silence_dur - data.SCORE_POINT).abs() < 1e-6]
    both = scores.merge(theirs, on=["id", "span_index"], suffixes=("", "_up"))
    gap = (both.p_eot - both.p_eot_up).abs()
    return (
        f"{len(both)}/{len(scores)} pauses matched upstream predictions, "
        f"|p diff| mean {gap.mean():.1e} max {gap.max():.1e}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("languages", nargs="*", default=["en", "hi"])
    parser.add_argument("--variant", choices=["gpu", "cpu"], default="gpu")
    args = parser.parse_args()

    model = SmartTurn(args.variant)
    failed = False
    for language in args.languages:
        started = time.time()
        scores = score_pauses(model, data.pauses(language))
        elapsed = time.time() - started
        scores.to_parquet(ROOT / "data" / f"scores_{model.name}_{language}.parquet")
        ours = {
            "smart-turn": headline(metrics.sweep(scores)),
            "vad": headline(metrics.timeout_sweep(scores)),
        }
        print(f"\n{language}: {len(scores)} pauses, {model.name}, {elapsed:.0f}s")
        print(score_gap(scores, language))
        print(f"{'model':<11} {'metric':<14} {'ours':>7} {'published':>9}")
        for name, values in ours.items():
            published = PUBLISHED.get(language, {}).get(name, [float("nan")] * 4)
            for metric, value, expected in zip(METRICS, values, published, strict=True):
                print(f"{name:<11} {metric:<14} {value:>7.1f} {expected:>9.1f}")
        if language in PUBLISHED:
            gap = abs(ours["smart-turn"][0] - PUBLISHED[language]["smart-turn"][0])
            failed |= not gap <= TOLERANCE_POINTS
    print("\nFAIL" if failed else "\nPASS")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
