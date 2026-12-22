import math

import pandas as pd
import pytest

from saywhen.eval import metrics
from saywhen.eval.data import is_scored

SCORES = pd.DataFrame(
    {
        "label": ["hold", "hold", "hold", "eot", "eot"],
        "duration": [0.5, 1.2, 3.0, 1.5, 1.5],
        "p_eot": [0.9, 0.1, 0.1, 0.9, 0.2],
    }
)


def policy(delay: float, timeout: float = 2.0) -> pd.Series:
    return metrics.sweep(SCORES, [0.5], [delay], [timeout]).iloc[0]


def test_policy_fires_after_delay():
    # The 0.5 s hold fires the model, the 3 s hold outlasts the timeout.
    assert policy(0.2).cutoff_rate == pytest.approx(2 / 3)
    # One end of turn is detected at the delay, the other waits for the timeout.
    assert policy(0.2).latency == pytest.approx((0.2 + 2.0) / 2)


def test_longer_delay_skips_short_hold():
    assert policy(0.6).cutoff_rate == pytest.approx(1 / 3)
    assert policy(0.6).latency == pytest.approx(1.3)


def test_budgets():
    policies = metrics.sweep(SCORES, [0.5], [0.2, 0.6], [2.0])
    assert metrics.cutoff_at_latency(policies, 1.2) == pytest.approx(2 / 3)
    assert metrics.latency_at_cutoff(policies, 0.5) == pytest.approx(1.3)
    assert math.isnan(metrics.cutoff_at_latency(policies, 0.3))


def test_timeout_sweep():
    curve = metrics.timeout_sweep(SCORES, [0.4, 1.0, 2.0, 3.0])
    assert curve.cutoff_rate.tolist() == pytest.approx([1, 2 / 3, 1 / 3, 0])
    assert metrics.latency_at_cutoff(curve, 0.5) == 2.0


def test_pareto_drops_dominated():
    policies = pd.DataFrame({"latency": [1.0, 2.0, 3.0], "cutoff_rate": [0.5, 0.6, 0.1]})
    assert metrics.pareto(policies).latency.tolist() == [1.0, 3.0]


def test_scored_pauses():
    assert not is_scored("hold", 0.1)
    assert is_scored("hold", 5.0)
    assert not is_scored("hold", 5.1)
    assert is_scored("eot", 6.0)
