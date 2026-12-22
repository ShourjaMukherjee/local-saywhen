import numpy as np
import parselmouth
import pytest
from scipy.signal import stft

from saywhen.edits import (
    REGISTRY,
    AddNoise,
    AppendSilence,
    CompressFinal,
    ContextMask,
    FlattenPitch,
    Identity,
    LowPass,
    Resynth,
    TruncateAt,
    make_edit,
)

ALL_EDITS = [
    Identity(),
    AppendSilence(0.5, "zeros"),
    AppendSilence(0.5, "room_tone"),
    TruncateAt(-0.2),
    ContextMask(1.0),
    ContextMask(1.0, "zero"),
    LowPass(),
    Resynth(),
    FlattenPitch(),
    CompressFinal(),
    AddNoise(10, "white"),
    AddNoise(10, "pink"),
]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def spectrogram(x):
    return np.abs(stft(x, nperseg=1024)[2])


def f0_track(x, sr):
    pitch = parselmouth.Sound(x.astype(np.float64), sr).to_pitch(
        time_step=0.01, pitch_floor=75, pitch_ceiling=600
    )
    return pitch.selected_array["frequency"]


@pytest.mark.parametrize("edit", ALL_EDITS, ids=lambda e: e.key())
@pytest.mark.parametrize("clip", ["voiced", "noise", "silent", "short", "empty", "loud"])
@pytest.mark.parametrize("onset", [None, 0.5, 99.0])
def test_output_contract(edit, clip, onset, request, sr):
    if clip == "short":
        x = request.getfixturevalue("voiced")[1000:1160].copy()
    elif clip == "empty":
        x = np.zeros(0, dtype=np.float32)
    elif clip == "loud":
        x = np.sign(request.getfixturevalue("noise"))
    else:
        x = request.getfixturevalue(clip)
    before = x.copy()
    out = edit.apply(x, sr, pause_onset_s=onset)
    assert np.array_equal(x, before)
    assert not np.shares_memory(out, x)
    assert out.dtype == np.float32 and out.ndim == 1
    assert np.all(np.isfinite(out))
    assert np.all(np.abs(out) <= 1.0)
    assert np.array_equal(out, edit.apply(x, sr, pause_onset_s=onset))


@pytest.mark.parametrize("mode", ["zeros", "room_tone"])
@pytest.mark.parametrize("onset", [2.0, 1.3])
def test_append_silence_length_and_prefix(voiced, sr, mode, onset):
    out = AppendSilence(0.8, mode).apply(voiced, sr, pause_onset_s=onset)
    cut = round(onset * sr)
    assert len(out) == cut + round(0.8 * sr)
    assert out[:cut].tobytes() == voiced[:cut].tobytes()
    if mode == "zeros":
        assert not out[cut:].any()


def test_append_silence_without_onset_keeps_whole_clip(voiced, sr):
    out = AppendSilence(0.2).apply(voiced, sr)
    assert np.array_equal(out[: len(voiced)], voiced)
    assert len(out) == len(voiced) + round(0.2 * sr)


def test_room_tone_level(voiced, sr, pause_onset, noise_floor):
    out = AppendSilence(1.5, "room_tone").apply(voiced, sr, pause_onset_s=pause_onset)
    tail = out[round(pause_onset * sr) :]
    assert rms(tail) == pytest.approx(noise_floor, rel=0.15)
    # no dropouts or bumps at the loop crossfades
    blocks = [rms(tail[i : i + 160]) for i in range(160, len(tail) - 160, 160)]
    assert 0.5 * noise_floor < min(blocks) and max(blocks) < 1.6 * noise_floor


@pytest.mark.parametrize("onset", [2.0, 1.125, 1.3])
def test_room_tone_join_has_no_click(voiced, sr, onset):
    out = AppendSilence(0.5, "room_tone").apply(voiced, sr, pause_onset_s=onset)
    cut = round(onset * sr)
    assert abs(float(out[cut] - out[cut - 1])) < 1e-6
    # steps during the ramp stay within those of the speech itself
    assert np.abs(np.diff(out[cut - 1 : cut + 320])).max() <= np.abs(np.diff(voiced)).max()


@pytest.mark.parametrize(
    ("offset", "onset", "expected_s"),
    [(-0.2, 2.0, 1.8), (0.3, 2.0, 2.3), (5.0, 2.0, 2.6), (-5.0, 2.0, 0.0), (-0.2, None, 2.4)],
)
def test_truncate_at(voiced, sr, offset, onset, expected_s):
    out = TruncateAt(offset).apply(voiced, sr, pause_onset_s=onset)
    assert len(out) == round(expected_s * sr)
    assert np.array_equal(out, voiced[: len(out)])


def test_context_mask(voiced, sr):
    keep = round(0.75 * sr)
    assert np.array_equal(ContextMask(0.75).apply(voiced, sr), voiced[-keep:])
    zeroed = ContextMask(0.75, "zero").apply(voiced, sr)
    assert len(zeroed) == len(voiced)
    assert not zeroed[:-keep].any()
    assert np.array_equal(zeroed[-keep:], voiced[-keep:])
    assert len(ContextMask(100).apply(voiced, sr)) == len(voiced)


def test_low_pass_removes_high_band(noise, sr):
    out = LowPass(400).apply(noise, sr)
    power = np.abs(np.fft.rfft(out)) ** 2
    freqs = np.fft.rfftfreq(len(out), 1 / sr)
    assert power[freqs > 600].sum() / power.sum() < 0.01


def test_low_pass_keeps_low_tone(sr):
    tone = (0.5 * np.sin(2 * np.pi * 100 * np.arange(sr) / sr)).astype(np.float32)
    assert np.abs(LowPass(400).apply(tone, sr) - tone).max() < 0.01


def test_flatten_pitch(voiced, sr):
    before = f0_track(voiced, sr)
    out = FlattenPitch().apply(voiced, sr)
    after = f0_track(out, sr)
    assert len(out) == len(voiced)
    assert np.std(before[before > 0]) > 15
    assert np.std(after[after > 0]) < 5
    assert np.median(after[after > 0]) == pytest.approx(np.median(before[before > 0]), abs=3)


def test_flatten_pitch_without_voicing_equals_resynth(silent, sr):
    assert np.array_equal(FlattenPitch().apply(silent, sr), Resynth().apply(silent, sr))


def test_resynth_keeps_contour(voiced, sr):
    out = Resynth().apply(voiced, sr)
    assert abs(len(out) - len(voiced)) <= 5
    a, b = f0_track(voiced, sr), f0_track(out, sr)
    n = min(len(a), len(b))
    both = (a[:n] > 0) & (b[:n] > 0)
    assert both.sum() > 150
    assert np.corrcoef(a[:n][both], b[:n][both])[0, 1] > 0.95


@pytest.mark.parametrize(("window", "factor"), [(0.3, 0.7), (0.5, 0.5)])
def test_compress_final(voiced, sr, pause_onset, window, factor):
    edit = CompressFinal(window, factor)
    out = edit.apply(voiced, sr, pause_onset_s=pause_onset)
    removed = window * (1 - factor)
    assert len(voiced) - len(out) == pytest.approx(removed * sr, abs=2)
    new_onset = edit.shifted_pause_onset(pause_onset, len(voiced) / sr)
    assert new_onset == pytest.approx(pause_onset - removed)

    head = round((pause_onset - window - 0.05) * sr)
    resynth = Resynth().apply(voiced, sr)
    assert rms(out[:head] - resynth[:head]) < 0.05 * rms(voiced[:head])
    # PSOLA drifts in phase, so compare with the original by magnitude spectrum.
    a, b = spectrogram(out[:head]), spectrogram(voiced[:head])
    assert np.linalg.norm(a - b) < 0.1 * np.linalg.norm(b)

    # speech ends at the new onset
    i = round(new_onset * sr)
    assert rms(out[i - 800 : i - 320]) > 10 * rms(out[i + 320 : i + 800])


@pytest.mark.parametrize("kind", ["white", "pink"])
def test_add_noise_snr_and_seed(voiced, sr, pause_onset, kind):
    def run(seed=3, rng=None):
        return AddNoise(10, kind, seed).apply(voiced, sr, pause_onset_s=pause_onset, rng=rng)

    end = round(pause_onset * sr)
    out = run()
    snr = 20 * np.log10(rms(voiced[:end]) / rms((out - voiced)[:end]))
    assert snr == pytest.approx(10, abs=0.5)
    assert np.array_equal(out, run())
    assert not np.array_equal(out, run(seed=4))
    seeded = run(rng=np.random.default_rng(7))
    assert np.array_equal(seeded, run(rng=np.random.default_rng(7)))
    assert not np.array_equal(seeded, out)


def test_registry_round_trip():
    assert set(REGISTRY) == {e.name for e in ALL_EDITS}
    for edit in ALL_EDITS:
        clone = make_edit(edit.name, edit.params)
        assert clone == edit and clone.key() == edit.key()
    assert make_edit("low_pass", {"cutoff_hz": 400}).key() == LowPass(400.0).key()
    assert LowPass().key() == 'low_pass:{"cutoff_hz":400.0}'
    assert LowPass(400).key() != LowPass(500).key()
    assert AppendSilence(0.5, "zeros").key() != AppendSilence(0.5, "room_tone").key()
    with pytest.raises(KeyError):
        make_edit("nope")
    with pytest.raises(ValueError):
        make_edit("append_silence", {"mode": "nope"})
