from saywhen.app.endpoint import Endpointer

DT = 0.08


def run(endpoint, frames):
    """Feed speech flags; return the time the turn ended, or None."""
    for i, is_speech in enumerate(frames, start=1):
        if endpoint.update(is_speech, DT):
            return round(i * DT, 2)
    return None


def test_model_yes_ends_after_the_first_question():
    endpoint = Endpointer(lambda: 0.9)
    assert run(endpoint, [True] * 10 + [False] * 50) == 1.6
    assert endpoint.reason == "model"


def test_model_no_waits_for_the_timeout():
    endpoint = Endpointer(lambda: 0.1)
    assert (
        run(endpoint, [True] * 10 + [False] * 50) == 3.36
    )  # 0.8 s of speech, then the first frame at or past 2.5 s of silence
    assert endpoint.reason == "timeout"


def test_speech_resets_the_silence():
    asked = []
    endpoint = Endpointer(lambda: asked.append(1) or 0.1)
    pattern = ([True] * 5 + [False] * 8) * 6  # pauses of 0.64 s, below ask_after_s
    assert run(endpoint, pattern) is None
    assert not asked


def test_model_is_asked_at_intervals_not_every_frame():
    asked = []
    endpoint = Endpointer(lambda: asked.append(1) or 0.1)
    run(endpoint, [True] + [False] * 40)
    assert len(asked) == 6  # at 0.8, 1.1, 1.4, 1.7, 2.0, 2.3 s of silence


def test_no_speech_gives_up():
    endpoint = Endpointer(lambda: 1.0)
    assert run(endpoint, [False] * 100) == 6.0
    assert endpoint.reason == "no speech"
