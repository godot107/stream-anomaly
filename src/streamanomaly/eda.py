"""EDA helpers for the notebook: how wide the windows are, how trivial the anomalies are, and where chance lands.

Kept in src/ so the notebook imports logic instead of duplicating it.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data, nab_score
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
    tune, test = [series[n] for n in tune_names], [series[n] for n in test_names]
    th, _ = tune_threshold(tune, norms)
    m = evaluate(test, norms, th)
    strict_th, _ = tune_threshold(tune, norms, strict=True)
    nab = {}
    for paged in (False, True):
        nab_th, _ = nab_score.tune(tune, norms, "standard", paged)
        nab["nab_standard" + ("_paged" if paged else "")] = nab_score.corpus_score(test, norms, nab_th, "standard", paged)
    return {"seed": seed, "threshold": th, **{k: m[k] for k in ("f1", "precision", "recall", "point_adjusted_f1")},
            "strict_f1": evaluate(test, norms, strict_th, strict=True)["f1"], **nab}


def random_band(seeds: int = 100) -> pd.DataFrame:
    """The random detector rerun with many seeds, each tuned and tested exactly like a real detector. A real
    detector needs to clear this band, not one lucky (or unlucky) random draw."""
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        return pd.DataFrame(list(pool.map(_random_seed_run, range(1, seeds + 1))))


def paired_bootstrap(det_a: str, det_b: str, results: dict, n_boot: int = 2000, seed: int = 0,
                     strict: bool = False) -> dict:
    """Event-F1 difference (a - b) on the test streams, resampling STREAMS with replacement (windows within a
    stream are not independent). Each detector keeps the threshold it tuned on the tune streams (for the
    scoring mode in use)."""
    from .scores import scores_for
    from .detectors import DETECTORS
    from .evaluate import Counts, alarms, count, summarize

    _, test_names = split_files(data.series_names())
    per_file = {}
    for name in (det_a, det_b):
        det = DETECTORS[name]()
        th = results[name]["strict_threshold" if strict else "threshold"]
        per_file[name] = []
        for n in test_names:
            s = data.load_series(n)
            per_file[name].append(count(s, alarms(normalize(scores_for(det, s), s.probation), th, s.probation), strict))
    rng = np.random.default_rng(seed)
    k = len(test_names)

    def f1(counts, idx):
        total = Counts(delays=[])
        for i in idx:
            total = total + counts[i]
        return summarize(total)["f1"]

    observed = f1(per_file[det_a], range(k)) - f1(per_file[det_b], range(k))
    diffs = np.array([f1(per_file[det_a], idx) - f1(per_file[det_b], idx)
                      for idx in (rng.integers(0, k, k) for _ in range(n_boot))])
    return {"diff": observed, "ci95": tuple(np.quantile(diffs, [0.025, 0.975])), "share_a_better": (diffs > 0).mean()}
