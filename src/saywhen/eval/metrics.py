"""eot-bench policy metrics for detectors scored once per pause.

A policy ends the turn `action_delay` seconds into a pause if p_eot > threshold, and
at `timeout` seconds regardless. Latency is the mean wait at true ends of turn.
"""

import numpy as np
import pandas as pd

from .data import SCORE_POINT

THRESHOLDS = np.round(np.arange(0.0, 1.01, 0.01), 2)
ACTION_DELAYS = np.round(np.arange(0.2, 1.01, 0.1), 2)
TIMEOUTS = np.round(np.arange(1.0, 3.51, 0.5), 2)
EPS = 1e-9


def sweep(
    scores: pd.DataFrame,
    thresholds=THRESHOLDS,
    action_delays=ACTION_DELAYS,
    timeouts=TIMEOUTS,
) -> pd.DataFrame:
    """One row per policy. `scores` needs columns label, duration, p_eot."""
    hold = scores[scores.label == "hold"]
    eot = scores[scores.label == "eot"]
    hold_duration = hold.duration.to_numpy()
    records = []
    for threshold in thresholds:
        hold_fires = hold.p_eot.to_numpy() > threshold
        eot_fires = eot.p_eot.to_numpy() > threshold
        for delay in action_delays:
            if delay < SCORE_POINT - EPS:
                raise ValueError(f"action delay {delay} is before the score point")
            for timeout in timeouts:
                if timeout + EPS < delay:
                    continue
                cut = (hold_duration > timeout + EPS) | (hold_fires & (hold_duration > delay + EPS))
                latency = np.where(eot_fires, delay, timeout)
                records.append((threshold, delay, timeout, cut.mean(), latency.mean()))
    columns = ["threshold", "action_delay", "timeout", "cutoff_rate", "latency"]
    return pd.DataFrame(records, columns=columns)


def timeout_sweep(durations: pd.DataFrame, delays=None) -> pd.DataFrame:
    """Silence-only policy on annotated pause lengths: eot-bench's "VAD baseline"."""
    if delays is None:
        delays = np.round(np.arange(0.2, 5.001, 0.01), 2)
    hold = durations[durations.label == "hold"].duration.to_numpy()
    records = [(delay, (hold > delay + EPS).mean(), delay) for delay in delays]
    return pd.DataFrame(records, columns=["timeout", "cutoff_rate", "latency"])


def cutoff_at_latency(policies: pd.DataFrame, budget: float) -> float:
    """Lowest false-cutoff rate with mean latency <= budget seconds; NaN if none."""
    return float(policies[policies.latency <= budget + EPS].cutoff_rate.min())


def latency_at_cutoff(policies: pd.DataFrame, budget: float) -> float:
    """Lowest mean latency with false-cutoff rate <= budget; NaN if none."""
    return float(policies[policies.cutoff_rate <= budget + EPS].latency.min())


def pareto(policies: pd.DataFrame) -> pd.DataFrame:
    """Tradeoff curve: policies not beaten on both latency and cutoff rate."""
    ordered = policies.sort_values(["latency", "cutoff_rate"], kind="stable")
    best_before = ordered.cutoff_rate.cummin().shift(fill_value=np.inf)
    return ordered[ordered.cutoff_rate < best_before - EPS].reset_index(drop=True)
