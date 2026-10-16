"""NAB (Numenta Anomaly Benchmark) registry and downloader: the single source of truth for the dataset.

58 labelled time series in 7 categories. Each anomaly has a labelled timestamp (combined_labels.json) and a
window around it (combined_windows.json); a detection anywhere inside the window counts. Files download at
runtime into data/nab and are never committed.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "nab"

# Pinned to a commit, not master, so labels cannot change under us. Mirrors are tried in order.
NAB_COMMIT = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
MIRRORS = (
    f"https://raw.githubusercontent.com/numenta/NAB/{NAB_COMMIT}/",
    f"https://cdn.jsdelivr.net/gh/numenta/NAB@{NAB_COMMIT}/",
)
USER_AGENT = "stream-anomaly/0.1 (contact@willieman.com)"
WINDOWS_FILE = "labels/combined_windows.json"
LABELS_FILE = "labels/combined_labels.json"

# NAB convention (nab/sweeper.py): the probationary period is the first 15% of each file, capped at 750 rows.
# Detectors may learn from it, and it is never scored.
PROBATION_FRACTION = 0.15
PROBATION_CAP = 750


@dataclass(frozen=True)
class Series:
    name: str  # e.g. "realKnownCause/machine_temperature_system_failure.csv"
    category: str  # e.g. "realKnownCause"
    frame: pd.DataFrame  # columns: timestamp (datetime64), value (float)
    windows: list[tuple[pd.Timestamp, pd.Timestamp]]  # labelled anomaly windows (inclusive)
    labels: list[pd.Timestamp]  # labelled anomaly instants, one or more per window

    @property
    def values(self):
        return self.frame["value"].to_numpy(dtype=float)

    @property
    def probation(self) -> int:
        return probation_length(len(self.frame))


def probation_length(n: int) -> int:
    return min(int(PROBATION_FRACTION * n), PROBATION_CAP)


def _fetch(rel: str) -> bytes:
    errors = []
    for base in MIRRORS:
        try:
            req = urllib.request.Request(base + rel, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as exc:  # try the next mirror
            errors.append(f"{base}: {exc}")
    raise RuntimeError(
        f"Could not download {rel}.\n  " + "\n  ".join(errors)
        + f"\nManual fallback: clone https://github.com/numenta/NAB and copy data/ and labels/ into {DATA_DIR}"
    )


def _cached(rel: str) -> Path:
    path = DATA_DIR / rel
    if not path.exists() or path.stat().st_size == 0:
        payload = _fetch(rel)
        if rel.endswith(".csv") and not payload.startswith(b"timestamp,value"):
            raise ValueError(f"{rel} does not look like a NAB CSV (bad header)")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return path


def load_label_files() -> tuple[dict, dict]:
    windows = json.loads(_cached(WINDOWS_FILE).read_text())
    labels = json.loads(_cached(LABELS_FILE).read_text())
    return windows, labels


def series_names() -> list[str]:
    return sorted(load_label_files()[0])


def load_series(name: str) -> Series:
    windows, labels = load_label_files()
    frame = pd.read_csv(_cached(f"data/{name}"), parse_dates=["timestamp"])
    return Series(
        name=name,
        category=name.split("/")[0],
        frame=frame,
        windows=[(pd.Timestamp(a), pd.Timestamp(b)) for a, b in windows[name]],
        labels=[pd.Timestamp(t) for t in labels[name]],
    )


def download_all() -> list[str]:
    names = series_names()
    for name in names:
        _cached(f"data/{name}")
    return names
