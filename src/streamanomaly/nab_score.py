"""NAB's official scoring function, ported from nab/sweeper.py and nab/runner.py at the pinned commit
(Numenta, MIT licence; Lavin & Ahmad 2015). Faithful to the original except that it is vectorised.

Per point, in order:
- inside a window: a scaled sigmoid of its position, from about +1 at the window's left edge to 0 at its right
  edge, times tpWeight (an early detection is worth more);
- after a window: a scaled sigmoid of the distance past the previous window's right edge, falling from 0 to -1,
  times fpWeight (a false positive just after a window costs little; one far away costs fpWeight);
- before any window: -fpWeight.

At a threshold, detections are points with score >= threshold outside the probationary period. Each window
contributes max(-fnWeight, best detection inside it). Every detection outside a window adds its (negative)
score: NAB penalises false-positive POINTS, not bursts. A file's score is the sum.

Normalised score = 100 * (score - null) / (perfect - null). Null is the detector that never detects
(-fnWeight per scored window). Perfect is tpWeight per labelled window, including windows inside the
probationary period, as in runner.normalize.

`paged=True` passes the detections through the same pager cooldown as strict mode (evaluate.pages) before
scoring: a causal post-processing step, so it counts as part of the detector. NAB charges every detected point
outside a window, so detectors that stay above threshold for a while are punished unless they dedupe.

NAB tunes one threshold per profile on the whole corpus and reports on the same corpus. We report that number
too (`corpus_tuned`), and the honest version: tuned on the tune streams, reported on the test streams.
"""
from __future__ import annotations

import numpy as np

from .data import Series
from .evaluate import pages

PROFILES = {  # config/profiles.json
    "standard": {"tp": 1.0, "fp": 0.11, "fn": 1.0},
    "reward_low_FP_rate": {"tp": 1.0, "fp": 0.22, "fn": 1.0},
    "reward_low_FN_rate": {"tp": 1.0, "fp": 0.11, "fn": 2.0},
}


def scaled_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x > 3.0, -1.0, 2 / (1 + np.exp(5 * np.minimum(x, 3.0))) - 1.0)


MAX_TP = float(scaled_sigmoid(-1.0))


def window_indices(series: Series) -> list[tuple[int, int]]:
    """Each window's [first, last] row index. NAB windows start and end on data timestamps."""
    ts = series.frame["timestamp"]
    out = []
    for a, b in series.windows:
        i, j = int(ts.searchsorted(a)), int(ts.searchsorted(b))
        assert ts.iloc[i] == a and ts.iloc[j] == b, f"window edge not on a data timestamp in {series.name}"
        out.append((i, j))
    return out


_SWEEP_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def sweep(series: Series, profile: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-point NAB score and window id (-1 = outside every window), like Sweeper.calcSweepScore."""
    key = (series.name, len(series.frame), tuple(series.windows), profile)
    if key not in _SWEEP_CACHE:
        _SWEEP_CACHE[key] = _sweep(series, profile)
    return _SWEEP_CACHE[key]


def _sweep(series: Series, profile: str) -> tuple[np.ndarray, np.ndarray]:
    w = PROFILES[profile]
    n = len(series.frame)
    score = np.full(n, -1.0 * w["fp"])  # before any window
    wid = np.full(n, -1)
    idx = np.arange(n)
    windows = window_indices(series)
    for k, (s, e) in enumerate(windows):
        width = e - s + 1
        inside = slice(s, e + 1)
        score[inside] = scaled_sigmoid(-(e - idx[inside] + 1) / width) * w["tp"] / MAX_TP
        wid[inside] = k
        nxt = windows[k + 1][0] if k + 1 < len(windows) else n
        after = slice(e + 1, nxt)
        score[after] = scaled_sigmoid(np.abs(e - idx[after]) / (width - 1)) * w["fp"]
    return score, wid


def file_score(series: Series, norm: np.ndarray, threshold: float, profile: str,
               paged: bool = False) -> tuple[float, int, int]:
    """(raw score, scored windows, labelled windows) for one file at one threshold."""
    w = PROFILES[profile]
    sc, wid = sweep(series, profile)
    scored = np.arange(len(sc)) >= series.probation
    detect = (norm >= threshold) & scored
    if paged:
        detect = pages(detect)
    total = float(sc[detect & (wid < 0)].sum())
    scored_windows = 0
    for k in range(len(series.windows)):
        in_k = (wid == k) & scored
        if not in_k.any():
            continue  # window entirely inside the probationary period
        scored_windows += 1
        hits = sc[in_k & detect]
        total += max(-w["fn"], float(hits.max())) if len(hits) else -w["fn"]
    return total, scored_windows, len(series.windows)


def corpus_score(series_list: list[Series], norms: dict[str, np.ndarray], threshold: float, profile: str,
                 paged: bool = False) -> float:
    w = PROFILES[profile]
    raw = scored = labelled = 0
    for s in series_list:
        r, k, m = file_score(s, norms[s.name], threshold, profile, paged)
        raw, scored, labelled = raw + r, scored + k, labelled + m
    null, perfect = -w["fn"] * scored, w["tp"] * labelled
    return 100 * (raw - null) / (perfect - null)


THRESHOLDS = np.round(np.geomspace(0.5, 1e4, 121), 4)


def tune(series_list: list[Series], norms: dict[str, np.ndarray], profile: str,
         paged: bool = False) -> tuple[float, float]:
    best = max(THRESHOLDS, key=lambda th: corpus_score(series_list, norms, th, profile, paged))
    return float(best), corpus_score(series_list, norms, best, profile, paged)
