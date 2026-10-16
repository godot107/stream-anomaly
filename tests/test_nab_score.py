"""The NAB scorer port, checked against the anchors NAB defines: perfect = 100, null = 0."""
import numpy as np
import pandas as pd
import pytest

from streamanomaly.data import Series
from streamanomaly.nab_score import MAX_TP, PROFILES, corpus_score, scaled_sigmoid, sweep


def make_series(n, windows, name="synthetic/a.csv"):
    ts = pd.date_range("2024-01-01", periods=n, freq="5min")
    return Series(name=name, category="synthetic", frame=pd.DataFrame({"timestamp": ts, "value": np.zeros(n)}),
                  windows=[(ts[a], ts[b]) for a, b in windows], labels=[ts[(a + b) // 2] for a, b in windows])


def test_scaled_sigmoid_matches_nab_docstring():
    assert scaled_sigmoid(-1.0) == pytest.approx(0.98661, abs=1e-5)
    assert scaled_sigmoid(-0.5) == pytest.approx(0.84828, abs=1e-5)
    assert scaled_sigmoid(0.0) == pytest.approx(0.0)
    assert scaled_sigmoid(1.0) == pytest.approx(-0.98661, abs=1e-5)
    assert scaled_sigmoid(3.5) == -1.0


@pytest.mark.parametrize("profile", list(PROFILES))
def test_perfect_and_null_anchor_the_scale(profile):
    s = make_series(2000, [(500, 599), (1200, 1299)])
    perfect = np.zeros(2000)
    perfect[[500, 1200]] = 1.0                   # detect each window at its left edge, nowhere else
    assert corpus_score([s], {s.name: perfect}, 0.5, profile) == pytest.approx(100.0)
    assert corpus_score([s], {s.name: np.zeros(2000)}, 0.5, profile) == pytest.approx(0.0)


def test_early_beats_late_and_false_positives_cost():
    s = make_series(2000, [(500, 599)])
    early, late, noisy = np.zeros(2000), np.zeros(2000), np.zeros(2000)
    early[510] = late[590] = 1.0
    noisy[[510, 1500, 1600]] = 1.0
    sc = lambda x: corpus_score([s], {s.name: x}, 0.5, "standard")
    assert sc(early) > sc(late) > 0
    assert sc(noisy) < sc(early)


def test_sweep_values():
    s = make_series(1000, [(400, 499)])
    score, wid = sweep(s, "standard")
    assert score[0] == pytest.approx(-0.11)                          # before any window
    assert score[400] == pytest.approx(scaled_sigmoid(-1.0) / MAX_TP)  # left edge = tpWeight
    assert wid[450] == 0 and wid[500] == -1
    assert -0.11 <= score[700] < 0                                    # after the window: a discounted FP
