"""Streaming anomaly detectors. Every detector is causal: the score at step t uses only values[0..t].

Interface: ``score(values, probation) -> scores`` with one score per step (higher = more anomalous).
``probation`` is the NAB learning period at the start of each file; detectors may fit on it and nothing else
from the future. tests/test_detectors.py checks causality by changing future values.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

SEED = 0
SHINGLE = 8  # each point is described by itself plus the 7 values before it (as #19's Kinesis RCF did)


def shingle(values: np.ndarray, size: int = SHINGLE) -> np.ndarray:
    """Row t = values[t-size+1 .. t]; the first rows are padded with the first value (causal)."""
    padded = np.concatenate([np.full(size - 1, values[0]), values])
    return np.lib.stride_tricks.sliding_window_view(padded, size).copy()


class RandomDetector:
    """Reference floor: Gaussian noise. Any metric it does well on is measuring the labels, not the detector."""

    name = "random"

    def score(self, values: np.ndarray, probation: int) -> np.ndarray:
        return np.random.default_rng(SEED).standard_normal(len(values))


class RollingZ:
    """|x_t - mean| / std over the previous `window` points. The baseline everything else must beat."""

    name = "rolling_z"

    def __init__(self, window: int = 288):  # 288 = one day of 5-minute samples
        self.window = window

    def score(self, values: np.ndarray, probation: int) -> np.ndarray:
        past = pd.Series(values).rolling(self.window, min_periods=2)
        mean, sd = past.mean().shift(1), past.std(ddof=0).shift(1)  # shift: stats end at t-1
        floor = 1e-6 * (mean.abs() + 1)  # a jump off a flat line must still score high, not divide by zero
        z = (np.abs(values - mean) / np.maximum(sd, floor)).to_numpy()
        return np.nan_to_num(z, nan=0.0)


class IForest:
    """Isolation Forest fitted once on the probation period's shingles, then scored forward."""

    name = "iforest"

    def __init__(self, n_estimators: int = 100):
        self.n_estimators = n_estimators

    def score(self, values: np.ndarray, probation: int) -> np.ndarray:
        x = shingle(values)
        model = IsolationForest(n_estimators=self.n_estimators, random_state=SEED).fit(x[:probation])
        return -model.score_samples(x)


class RandomCutForest:
    """Streaming Random Cut Forest (Guha et al. 2016) via rrcf: the algorithm behind #19's Kinesis
    RANDOM_CUT_FOREST, but run here against labels. Each tree keeps a sliding window of recent shingles;
    the score is the average collusive displacement (CoDisp) of the new point."""

    name = "rcf"

    def __init__(self, num_trees: int = 40, tree_size: int = 256):
        self.num_trees, self.tree_size = num_trees, tree_size

    def score(self, values: np.ndarray, probation: int) -> np.ndarray:
        import rrcf  # imported lazily: rrcf needs setuptools<81 (pkg_resources)

        np.random.seed(SEED)  # rrcf draws cuts from the global numpy RNG
        forest = [rrcf.RCTree() for _ in range(self.num_trees)]
        x = shingle(values)
        s = np.zeros(len(values))
        held = deque()
        for t, point in enumerate(x):
            if len(held) == self.tree_size:
                old = held.popleft()
                for tree in forest:
                    tree.forget_point(old)
            held.append(t)
            total = 0.0
            for tree in forest:
                tree.insert_point(point, index=t)
                total += tree.codisp(t)
            s[t] = total / self.num_trees
        return s


class LSTMAutoencoder:
    """LSTM encoder-decoder (Malhotra et al. 2016) trained only on the probation period. Each step t is
    described by the `window` values ending at t; the score is the mean squared reconstruction error of that
    window. The last 20% of probation windows (in time order) is held out for early stopping.
    Needs requirements-torch.txt."""

    name = "lstm_ae"

    def __init__(self, window: int = 32, hidden: int = 32, epochs: int = 60, patience: int = 8):
        self.window, self.hidden, self.epochs, self.patience = window, hidden, epochs, patience

    def score(self, values: np.ndarray, probation: int) -> np.ndarray:
        import torch
        from torch import nn

        torch.manual_seed(SEED)
        torch.set_num_threads(1)  # parallelism comes from the process pool, one file per worker

        ref = values[:probation]
        sd = ref.std() or 1.0
        x = shingle((values - ref.mean()) / sd, self.window)  # row t = the window ending at t (causal)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)  # (n, window, 1)

        class AE(nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.enc = nn.LSTM(1, hidden, batch_first=True)
                self.dec = nn.LSTM(hidden, hidden, batch_first=True)
                self.out = nn.Linear(hidden, 1)

            def forward(self, seq):
                _, (h, _) = self.enc(seq)
                z = h[-1].unsqueeze(1).repeat(1, seq.shape[1], 1)  # the code, fed at every step
                y, _ = self.dec(z)
                return self.out(y)

        model = AE(self.hidden)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        train_rows = x[self.window - 1:probation]  # skip the padded start
        cut = int(0.8 * len(train_rows))
        train, val = train_rows[:cut], train_rows[cut:]
        gen = torch.Generator().manual_seed(SEED)
        best, best_state, stale = float("inf"), None, 0
        for _ in range(self.epochs):
            model.train()
            for idx in torch.randperm(len(train), generator=gen).split(64):
                opt.zero_grad()
                loss = loss_fn(model(train[idx]), train[idx])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                v = loss_fn(model(val), val).item()
            if v < best - 1e-6:
                best, best_state, stale = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            err = torch.cat([((model(b) - b) ** 2).mean(dim=(1, 2)) for b in x.split(4096)])
        return err.numpy().astype(float)


DETECTORS = {d.name: d for d in (RandomDetector, RollingZ, IForest, RandomCutForest, LSTMAutoencoder)}
