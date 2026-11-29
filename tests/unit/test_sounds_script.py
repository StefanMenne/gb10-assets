"""plugin/skills/sounds/scripts/sounds.py: event detection, loop and trim on synthetic signals."""
import importlib.util

import numpy as np
import pytest

from gb10_assets.server.config import REPO_ROOT

SOUNDS = REPO_ROOT / "plugin" / "skills" / "sounds" / "scripts" / "sounds.py"
SR = 48000


@pytest.fixture(scope="module")
def sounds():
    spec = importlib.util.spec_from_file_location("sounds", SOUNDS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bursts(onsets, length=6.0, decay=0.06, gain=None, noise_db=-70, seed=0):
    """Noise bursts with an exponential decay (time constant `decay` s) at `onsets`, over a quiet noise floor."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(length * SR)) * 10 ** (noise_db / 20)
    t = np.arange(int(1.0 * SR)) / SR
    for k, s in enumerate(onsets):
        g = 1.0 if gain is None else gain[k]
        burst = rng.standard_normal(len(t)) * np.exp(-t / decay) * 0.5 * g
        i = int(s * SR)
        x[i:i + len(t)] += burst[:len(x) - i]
    return x.astype(np.float32)


def starts(sounds, x, **kw):
    return [round(s * sounds.HOP, 2) for s, _ in sounds.events(sounds.envelope_db(x, SR), **kw)]


def test_separate_events(sounds):
    onsets = [0.5, 1.3, 2.0, 3.1, 4.4]
    assert starts(sounds, bursts(onsets, gain=[1, 0.6, 1, 0.3, 0.8])) == pytest.approx(onsets, abs=0.02)


def test_overlapping_tails_still_split(sounds):
    # fast steps: each starts while the previous one is still decaying above the release level
    onsets = [0.5, 0.75, 1.0, 1.25]
    assert starts(sounds, bursts(onsets, decay=0.15)) == pytest.approx(onsets, abs=0.02)


def test_quiet_noise_and_short_clicks_ignored(sounds):
    x = bursts([1.0])
    x[int(3 * SR):int(3 * SR) + 48] += 0.004  # 1 ms tick far below the threshold
    assert starts(sounds, x) == pytest.approx([1.0], abs=0.02)


def test_loop_is_seamless(sounds):
    x = bursts(np.arange(0.2, 9.8, 0.37), length=10.0, decay=0.1)
    y = sounds.make_loop(x, SR, start=1.0, length=4.0, crossfade=0.5)
    s, n = SR, 4 * SR
    assert len(y) == n
    assert y[0] == pytest.approx(x[s + n], abs=1e-6)  # the loop's end continues into its beginning
    assert np.allclose(y[int(0.5 * SR):], x[s + int(0.5 * SR):s + n])  # untouched after the crossfade
    with pytest.raises(ValueError):
        sounds.make_loop(x, SR, start=8.0, length=4.0, crossfade=0.5)


def test_silence_bounds(sounds):
    x = bursts([2.0], length=5.0)
    s, e = sounds.silence_bounds(sounds.envelope_db(x, SR), -50)
    assert s * sounds.HOP == pytest.approx(2.0, abs=0.03)
    assert 2.3 < e * sounds.HOP < 3.2  # the decay down to -50 dB, not the whole second of the burst buffer
    assert sounds.silence_bounds(np.full(100, -120.0), -50) is None


def test_level_spread_ignores_rattle_but_not_pulsing(sounds):
    t = np.arange(8 * SR) / SR
    rng = np.random.default_rng(0)
    rattle = rng.standard_normal(len(t)) * (0.2 + np.exp(-((t * 12) % 1) * 20))  # 12 clacks/s at an even level
    pulse = rng.standard_normal(len(t)) * 10 ** (6 * np.sin(2 * np.pi * t) / 20)  # +-6 dB once per second
    assert sounds.level_spread(rattle, SR) < 1 < sounds.PULSE_DB < sounds.level_spread(pulse, SR)


def test_split_name_numbers_through_all_files(sounds, monkeypatch, capsys):
    takes = {"a.wav": bursts([0.5, 1.5], length=3.0), "b.wav": bursts([0.5, 1.2, 2.0], length=3.0, seed=1)}
    written = []
    monkeypatch.setattr(sounds, "read", lambda f: (takes[f], SR))
    monkeypatch.setattr(sounds, "write", lambda path, x, sr: written.append(path.name))
    sounds.main(["split", "a.wav", "b.wav", "--out", "out", "--name", "klack"])
    assert written == [f"klack_{k:02d}.wav" for k in range(1, 6)]
    sounds.main(["split", "a.wav", "--out", "out"])
    assert written[5:] == ["a_01.wav", "a_02.wav"]
