"""EDA helpers for the notebook: how wide the windows are, how trivial the anomalies are, and where chance lands.

Kept in src/ so the notebook imports logic instead of duplicating it.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data
from .evaluate import evaluate, normalize, tune_threshold, window_spans
from .split import split_files


def window_table() -> pd.DataFrame:
    """One row per file: length, windows scored, share of scored points inside a window, label positions."""
    rows = []
    for name in data.series_names():
        s = data.load_series(name)
        n, p = len(s.frame), s.probation
        spans = window_spans(s)
        rows.append({
            "file": name, "category": s.category, "length": n, "windows": len(spans),
            "coverage": sum(e - a + 1 for a, e, _ in spans) / (n - p),
            "mean_width": np.mean([e - a + 1 for a, e, _ in spans]) if spans else np.nan,
            "label_positions": [lab / n for *_, lab in spans],
        })
    return pd.DataFrame(rows)


def one_liner_hits() -> pd.DataFrame:
    """Wu & Keogh's "trivial" test: after the probation period, does the single highest value, lowest value or
    biggest step-to-step jump fall inside a labelled window? Three blind guesses would hit with probability
    about 1 - (1 - coverage)^3."""
    rows = []
    for name in data.series_names():
        s = data.load_series(name)
        spans = window_spans(s)
        if not spans:
            continue
        p, x = s.probation, s.values
        jump = np.abs(np.diff(x, prepend=x[0]))
        inside = lambda i: any(a <= i <= e for a, e, _ in spans)
        guesses = {k: inside(p + int(np.argmax(v[p:]))) for k, v in {"max": x, "min": -x, "jump": jump}.items()}
        cov = sum(e - a + 1 for a, e, _ in spans) / (len(x) - p)
        rows.append({"file": name, "category": s.category, **guesses, "any": any(guesses.values()),
                     "chance_any": 1 - (1 - cov) ** 3})
    return pd.DataFrame(rows)


def _random_seed_run(seed: int) -> dict:
    tune_names, test_names = split_files(data.series_names())
    series = {n: data.load_series(n) for n in tune_names + test_names}
    rng = np.random.default_rng(seed)
    norms = {n: normalize(rng.standard_normal(len(s.frame)), s.probation) for n, s in series.items()}
    th, _ = tune_threshold([series[n] for n in tune_names], norms)
    m = evaluate([series[n] for n in test_names], norms, th)
    return {"seed": seed, "threshold": th, **{k: m[k] for k in ("f1", "precision", "recall", "point_adjusted_f1")}}


def random_band(seeds: int = 100) -> pd.DataFrame:
    """The random detector rerun with many seeds, each tuned and tested exactly like a real detector. A real
    detector needs to clear this band, not one lucky (or unlucky) random draw."""
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        return pd.DataFrame(list(pool.map(_random_seed_run, range(1, seeds + 1))))
