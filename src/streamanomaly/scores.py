"""Score cache: one .npy per (detector, file) in data/scores, so slow detectors (RCF) run once.
Delete data/scores/<detector>/ after changing that detector."""
from __future__ import annotations

import numpy as np

from .data import ROOT

SCORES_DIR = ROOT / "data" / "scores"


def scores_for(detector, series) -> np.ndarray:
    path = SCORES_DIR / detector.name / (series.name.replace("/", "__") + ".npy")
    if path.exists():
        return np.load(path)
    s = detector.score(series.values, series.probation)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, s)
    return s
