"""Static figures for the notebook and README (matplotlib, saved to reports/figures)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data
from .data import ROOT

FIG_DIR = ROOT / "reports" / "figures"

# Reference palette (validated: categorical slots 1-4 pass CVD and normal-vision checks on the light surface;
# aqua and yellow are below 3:1 contrast, so every mark is also direct-labelled and the numbers are in a table).
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
SERIES = {"rolling_z": "#2a78d6", "iforest": "#eb6834", "rcf": "#1baf7a", "lstm_ae": "#eda100"}
LABELS = {"random": "Random", "rolling_z": "Rolling z-score", "iforest": "Isolation Forest", "rcf": "Random Cut Forest",
          "lstm_ae": "LSTM autoencoder"}
WINDOW = "#eb6834"  # labelled incident windows
PROBATION = "#e4e3df"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color="#ecebe7", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight", facecolor=SURFACE)


def category_gallery(examples: dict[str, str]):
    """One example stream per category: the warm-up period shaded grey, labelled windows shaded orange."""
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 1.7 * len(examples)), facecolor=SURFACE)
    for ax, (cat, name) in zip(axes, examples.items()):
        s = data.load_series(name)
        t = s.frame["timestamp"]
        _style(ax)
        ax.axvspan(t.iloc[0], t.iloc[s.probation], color=PROBATION, linewidth=0, label="warm-up (not scored)")
        for i, (a, b) in enumerate(s.windows):
            ax.axvspan(a, b, color=WINDOW, alpha=0.22, linewidth=0, label="labelled window" if i == 0 else None)
        ax.plot(t, s.values, color=SERIES["rolling_z"], linewidth=0.8)
        ax.set_title(f"{cat}  ·  {name.split('/')[1]}", loc="left", fontsize=9, color=INK)
        ax.tick_params(axis="x", labelbottom=False)
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        h, lab = ax.get_legend_handles_labels()
        for hh, ll in zip(h, lab):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, labelcolor=INK_2, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "category_gallery.png")
    return fig


def chance_band(band: pd.DataFrame, results: dict):
    """Four panels, each with its own axes (never a dual axis): event-level F1, strict "pager" F1,
    point-adjusted F1 and NAB's official score (with the pager cooldown). Grey bars are 200 random detectors;
    coloured lines are the real detectors."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), facecolor=SURFACE)
    panels = (
        ("f1", lambda r: r["test"]["f1"], "Event-level F1", (0, 0.3), "F1 on test streams"),
        ("strict_f1", lambda r: r["test_strict"]["f1"], "Strict F1 (early warning, 1-day page cooldown)", (0, 0.3),
         "F1 on test streams"),
        ("point_adjusted_f1", lambda r: r["test"]["point_adjusted_f1"], "Point-adjusted F1 (common, inflated)",
         (0, 1), "F1 on test streams"),
        ("nab_standard_paged", lambda r: r["nab"]["standard_paged"]["test"],
         "NAB official score, standard profile (with page cooldown)", (0, 40), "NAB score on test streams"),
    )
    for ax, (col, get, title, (lo_x, hi_x), xlabel) in zip(axes.flat, panels):
        _style(ax)
        ax.hist(band[col], bins=np.linspace(lo_x, hi_x, 31), color=MUTED, alpha=0.55, rwidth=0.88,
                label="random detector, 200 seeds")
        lo, hi = np.quantile(band[col], [0.025, 0.975])
        ax.axvspan(lo, hi, color=MUTED, alpha=0.10, linewidth=0, label="middle 95% of random")
        top = ax.get_ylim()[1]
        for i, (name, color) in enumerate(SERIES.items()):
            x = get(results[name])
            ax.axvline(x, color=color, linewidth=2, label=LABELS[name])
            ax.text(x, top * (0.95 - 0.11 * i), f" {LABELS[name]} {x:.2f}" if hi_x <= 1 else f" {LABELS[name]} {x:.1f}",
                    color=INK, fontsize=8, va="top")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(xlabel, fontsize=8, color=INK_2)
        ax.set_ylabel("random seeds", fontsize=8, color=INK_2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8,
               labelcolor=INK_2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    _save(fig, "chance_band.png")
    return fig


def detector_trace(name: str, results: dict, strict: bool = True):
    """One stream end to end: the raw values (top), then each detector's normalized score on a log scale with
    its tuned threshold (dashed) and the pages it would send (dots). Shading as in category_gallery."""
    from .evaluate import alarms, normalize, pages
    from .detectors import DETECTORS
    from .scores import scores_for

    s = data.load_series(name)
    t = s.frame["timestamp"]
    dets = list(SERIES)
    fig, axes = plt.subplots(len(dets) + 1, 1, figsize=(10, 1.6 * (len(dets) + 1)), sharex=True,
                             facecolor=SURFACE)

    def shade(ax):
        ax.axvspan(t.iloc[0], t.iloc[s.probation], color=PROBATION, linewidth=0)
        for a, b in s.windows:
            ax.axvspan(a, b, color=WINDOW, alpha=0.22, linewidth=0)

    _style(axes[0])
    shade(axes[0])
    axes[0].plot(t, s.values, color=INK_2, linewidth=0.8)
    for lab in s.labels:
        axes[0].axvline(lab, color=INK, linewidth=0.8, linestyle=":")
    axes[0].set_title(f"{name.split('/')[1]}  ·  grey = warm-up, orange = labelled window, dotted = labelled instant",
                      loc="left", fontsize=9, color=INK)
    key = "strict_threshold" if strict else "threshold"
    for ax, det_name in zip(axes[1:], dets):
        _style(ax)
        shade(ax)
        norm = normalize(scores_for(DETECTORS[det_name](), s), s.probation)
        th = results[det_name][key]
        shown = np.clip(norm, 0.1, None)
        ax.plot(t, shown, color=SERIES[det_name], linewidth=0.8)
        ax.set_yscale("log")
        ax.axhline(th, color=INK, linewidth=1, linestyle="--")
        p = alarms(norm, th, s.probation)
        p = pages(p) if strict else p
        idx = np.flatnonzero(p)
        ax.scatter(t.iloc[idx], np.full(len(idx), shown.max() * 1.5), s=18, color=SERIES[det_name],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3, clip_on=False)
        ax.set_title(f"{LABELS[det_name]}: score, threshold {th:.0f} (dashed), "
                     f"{len(idx)} {'pages' if strict else 'alarm points'} (dots)",
                     loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    _save(fig, "detector_trace.png")
    return fig
