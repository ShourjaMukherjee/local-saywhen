import itertools

import numpy as np
import pytest

from saywhen.eval import data
from saywhen.eval.run import score_pauses
from saywhen.models.silence_baseline import SileroSilence
from saywhen.models.smart_turn import WEIGHTS_DIR, SmartTurn

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def smart_turn():
    if not (WEIGHTS_DIR / "smart-turn-v3.2-cpu.onnx").exists():
        pytest.skip("Smart Turn weights not downloaded")
    return SmartTurn()


def test_smart_turn_scores_short_and_long_clips(smart_turn):
    for seconds in (0.1, 12):
        audio = np.zeros(int(seconds * 16000), dtype=np.float32)
        assert 0 <= smart_turn.score(audio, 16000) <= 1


def test_silence_is_trailing_silence():
    detector = SileroSilence(timeout=0.7)
    audio = np.zeros(16000, dtype=np.float32)
    assert detector.trailing_silence(audio, 16000) == 1.0
    assert detector.score(audio, 16000) == 1.0


def test_edit_reaches_model(smart_turn):
    if not (data.DATA_DIR / "hi").exists():
        pytest.skip("Hindi data not downloaded")
    pauses = list(itertools.islice(data.pauses("hi"), 5))
    plain = score_pauses(smart_turn, pauses)
    muted = score_pauses(smart_turn, pauses, edit=lambda audio, sr, pause: audio * 0)
    assert muted.p_eot.nunique() == 1
    assert plain.p_eot.nunique() > 1
