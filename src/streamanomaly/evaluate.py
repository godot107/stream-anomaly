"""Turning scores into alarms and alarms into honest numbers.

Event-level counting (the headline):
  - a labelled window is a true positive if at least one alarm falls inside it, otherwise a false negative;
  - each run of consecutive alarms entirely outside every window is ONE false positive (a pager going off once);
  - detection delay = first alarm in the window minus the labelled anomaly instant, in steps (negative = early).

Strict mode (`strict=True`) adds two rules: a window only counts as caught by an alarm between its start and the
labelled instant (an early warning; later alarms in the window count neither way), and alarms become PAGES:
a page fires on an alarm, then stays quiet for SUPPRESS steps; if the alarm is still on after that, it pages
again. Each page outside every window is one false alarm, so an always-on alarm is punished, not rewarded.

Point-adjusted F1 is reported only as a contrast. It marks every point of a window as detected once any one
point is, which is known to let even a random detector look good (Kim et al. 2022). Nothing in the probation
period is scored.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .data import Series


def normalize(scores: np.ndarray, probation: int) -> np.ndarray:
    """Robust z-score against the probation period only (causal), so one threshold can serve every file."""
    ref = scores[:probation]
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826
    return (scores - med) / (mad if mad > 0 else (np.std(ref) or 1.0))


def alarms(norm: np.ndarray, threshold: float, probation: int) -> np.ndarray:
    a = norm > threshold
    a[:probation] = False
    return a


def window_spans(series: Series) -> list[tuple[int, int, int]]:
    """(start, end, label) as row indices, for windows that end after the probation period."""
    ts = series.frame["timestamp"]
    spans = []
    for (a, b) in series.windows:
        start, end = int(ts.searchsorted(a)), int(ts.searchsorted(b, side="right")) - 1
        if end < series.probation:
            continue
        inside = [t for t in series.labels if a <= t <= b]
        label = int(ts.searchsorted(inside[0])) if inside else start
        spans.append((max(start, series.probation), end, label))
    return spans


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True segments as (start, end) inclusive."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


@dataclass
class Counts:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    delays: list | None = None
    # point-adjusted, point-level counts (contrast only)
    pa_tp: int = 0
    pa_fp: int = 0
    pa_fn: int = 0

    def __add__(self, o: "Counts") -> "Counts":
        return Counts(self.tp + o.tp, self.fn + o.fn, self.fp + o.fp, (self.delays or []) + (o.delays or []),
                      self.pa_tp + o.pa_tp, self.pa_fp + o.pa_fp, self.pa_fn + o.pa_fn)


SUPPRESS = 288  # one day of 5-minute readings


def pages(alarm: np.ndarray, quiet: int = SUPPRESS) -> np.ndarray:
    """Keep an alarm only if no page fired in the previous `quiet` steps (a pager with a cool-down)."""
    out = np.zeros_like(alarm)
    last = -quiet
    for t in np.flatnonzero(alarm):
        if t - last >= quiet:
            out[t] = True
            last = t
    return out


def count(series: Series, alarm: np.ndarray, strict: bool = False) -> Counts:
    spans = window_spans(series)
    in_window = np.zeros(len(alarm), dtype=bool)
    c = Counts(delays=[])
    if strict:
        alarm = pages(alarm)
    for start, end, label in spans:
        in_window[start:end + 1] = True
        catch_end = max(start, min(label, end)) if strict else end
        hits = np.flatnonzero(alarm[start:catch_end + 1])
        if len(hits):
            c.tp += 1
            c.delays.append(int(start + hits[0] - label))
            c.pa_tp += end - start + 1
        else:
            c.fn += 1
            c.pa_fn += end - start + 1
    if strict:  # every page outside a window is one false alarm
        c.fp = int((alarm & ~in_window).sum())
    else:  # every burst entirely outside the windows is one false alarm
        c.fp = sum(1 for a, b in runs(alarm) if not in_window[a:b + 1].any())
    c.pa_fp = int((alarm & ~in_window).sum())
    return c


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def summarize(c: Counts) -> dict:
    p = c.tp / (c.tp + c.fp) if c.tp + c.fp else 0.0
    r = c.tp / (c.tp + c.fn) if c.tp + c.fn else 0.0
    pa_p = c.pa_tp / (c.pa_tp + c.pa_fp) if c.pa_tp + c.pa_fp else 0.0
    pa_r = c.pa_tp / (c.pa_tp + c.pa_fn) if c.pa_tp + c.pa_fn else 0.0
    d = c.delays or []
    return {
        "precision": p, "recall": r, "f1": _f1(p, r),
        "windows": c.tp + c.fn, "detected": c.tp, "false_alarms": c.fp,
        "median_delay_steps": float(np.median(d)) if d else None,
        "point_adjusted_f1": _f1(pa_p, pa_r),
        **{k: v for k, v in asdict(c).items() if k in ("tp", "fn", "fp")},
    }


THRESHOLDS = np.round(np.geomspace(1.0, 1e4, 81), 3)  # log grid: score scales differ wildly by detector


def evaluate(series_list: list[Series], norms: dict[str, np.ndarray], threshold: float,
             strict: bool = False) -> dict:
    total = Counts(delays=[])
    for s in series_list:
        total = total + count(s, alarms(norms[s.name], threshold, s.probation), strict)
    return summarize(total)


def tune_threshold(series_list: list[Series], norms: dict[str, np.ndarray],
                   strict: bool = False) -> tuple[float, dict]:
    """Best event-level F1 over THRESHOLDS. Call it on the TUNE files only; calling it on the test files is
    the leaky contrast (it is what tuning one threshold on the whole corpus does)."""
    best = max(THRESHOLDS, key=lambda th: evaluate(series_list, norms, th, strict)["f1"])
    return float(best), evaluate(series_list, norms, best, strict)
