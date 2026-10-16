"""Split NAB by FILE, stratified by category: thresholds are tuned on one set of series and reported on
series the tuning never saw. Splitting points within a file would leak its level and noise into the test."""
from __future__ import annotations

import random
from collections import defaultdict

SEED = 0
TUNE_FRACTION = 1 / 3


def split_files(names: list[str], seed: int = SEED) -> tuple[list[str], list[str]]:
    by_cat = defaultdict(list)
    for n in sorted(names):
        by_cat[n.split("/")[0]].append(n)
    rng = random.Random(seed)
    tune, test = [], []
    for cat in sorted(by_cat):
        files = by_cat[cat][:]
        rng.shuffle(files)
        k = max(1, round(TUNE_FRACTION * len(files))) if len(files) > 1 else 0
        tune += files[:k]
        test += files[k:]
    return sorted(tune), sorted(test)
