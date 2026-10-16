"""Offline tests on synthetic series: no download needed."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from streamanomaly.data import Series
from streamanomaly.detectors import IForest, LSTMAutoencoder, RandomCutForest, RandomDetector, RollingZ, shingle
from streamanomaly.evaluate import alarms, count, normalize, pages, runs, summarize
from streamanomaly.split import split_files

HAS_TORCH = importlib.util.find_spec("torch") is not None


def make_series(values, windows=(), labels=()):
    ts = pd.date_range("2024-01-01", periods=len(values), freq="5min")
    return Series(
        name="synthetic/test.csv", category="synthetic",
        frame=pd.DataFrame({"timestamp": ts, "value": values}),
        windows=[(ts[a], ts[b]) for a, b in windows],
        labels=[ts[i] for i in labels],
    )


@pytest.mark.parametrize("det", [RollingZ(window=50), IForest(n_estimators=20),
                                 RandomCutForest(num_trees=5, tree_size=64),
                                 pytest.param(LSTMAutoencoder(window=8, hidden=4, epochs=2),
                                              marks=pytest.mark.skipif(not HAS_TORCH, reason="torch not installed"))])
def test_detectors_are_causal(det):
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    y = x.copy()
    y[300:] += 100  # change only the future
    a, b = det.score(x, 100), det.score(y, 100)
    np.testing.assert_allclose(a[:300], b[:300], rtol=1e-6)


def test_rolling_z_flags_spike_and_flatline_jump():
    x = np.r_[np.zeros(200), 5.0, np.zeros(50)]
    s = RollingZ(window=50).score(x, 50)
    assert s.argmax() == 200 and np.isfinite(s).all()


def test_shingle_is_causal_and_shaped():
    sh = shingle(np.arange(10.0), size=3)
    assert sh.shape == (10, 3)
    np.testing.assert_array_equal(sh[5], [3, 4, 5])
    np.testing.assert_array_equal(sh[0], [0, 0, 0])


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)) == [(1, 2), (4, 4), (7, 7)]


def test_event_counting():
    s = make_series(np.zeros(200), windows=[(100, 120), (150, 160)], labels=[110, 155])
    a = np.zeros(200, bool)
    a[[105, 106, 107]] = True   # one hit, 5 steps early, in window 1
    a[[40, 41]] = True          # one false-alarm run
    a[[60]] = True              # another false-alarm run
    c = count(s, a)
    assert (c.tp, c.fn, c.fp) == (1, 1, 2)
    assert c.delays == [-5]
    m = summarize(c)
    assert m["precision"] == pytest.approx(1 / 3) and m["recall"] == pytest.approx(0.5)


def test_probation_is_never_scored():
    s = make_series(np.zeros(100))  # probation = 15
    norm = np.full(100, 10.0)
    assert not alarms(norm, 1.0, s.probation)[:15].any()


def test_point_adjust_inflates_random_alarms():
    # one random alarm inside a long window "detects" the whole window under point-adjust
    s = make_series(np.zeros(1000), windows=[(400, 599)], labels=[500])
    a = np.zeros(1000, bool)
    a[[450, 700, 800]] = True
    m = summarize(count(s, a))
    assert m["point_adjusted_f1"] > 0.98 > m["f1"]


def test_normalize_uses_probation_only():
    x = np.r_[np.random.default_rng(0).normal(size=100), np.full(100, 1e6)]
    n = normalize(x, 100)
    assert abs(np.median(n[:100])) < 1e-9


def test_random_detector_is_seeded():
    np.testing.assert_array_equal(RandomDetector().score(np.zeros(10), 2), RandomDetector().score(np.zeros(10), 2))


def test_split_is_by_file_and_disjoint():
    names = [f"{c}/{i}.csv" for c in "abc" for i in range(6)] + ["solo/x.csv"]
    tune, test = split_files(names)
    assert not set(tune) & set(test) and set(tune) | set(test) == set(names)
    assert {n.split("/")[0] for n in tune} == {"a", "b", "c"}
    assert "solo/x.csv" in test


def test_strict_counts_only_early_alarms_and_pages_with_cooldown():
    s = make_series(np.zeros(2000), windows=[(1000, 1100)], labels=[1050])
    late = np.zeros(2000, bool)
    late[1080] = True                       # inside the window but after the labelled instant
    assert count(s, late).tp == 1
    c = count(s, late, strict=True)
    assert (c.tp, c.fn, c.fp) == (0, 1, 0)  # a late alarm is neither a catch nor a false alarm
    noisy = np.zeros(2000, bool)
    noisy[[400, 500, 600]] = True           # three bursts within a day: one page
    assert count(s, noisy).fp == 3 and count(s, noisy, strict=True).fp == 1


def test_always_on_alarm_is_punished_in_strict_mode():
    s = make_series(np.zeros(3000), windows=[(1000, 1100)], labels=[1050])
    c = count(s, alarms(np.ones(3000), 0.5, s.probation), strict=True)
    assert c.tp == 1 and c.fp >= 8           # pages every 288 steps outside the window


def test_pages_cooldown():
    a = np.zeros(20, bool)
    a[[2, 3, 5, 15, 16]] = True
    np.testing.assert_array_equal(np.flatnonzero(pages(a, quiet=4)), [2, 15])
