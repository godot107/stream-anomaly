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
    """Three panels, each with its own axes (never a dual axis): event-level F1, strict "pager" F1 and
    point-adjusted F1. Grey bars are 200 random detectors; coloured lines are the real detectors."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), facecolor=SURFACE)
    panels = (("f1", "test", "f1", "Event-level F1"),
              ("strict_f1", "test_strict", "f1", "Strict F1 (early warning, 1-day page cooldown)"),
              ("point_adjusted_f1", "test", "point_adjusted_f1", "Point-adjusted F1 (common, inflated)"))
    for ax, (col, key, metric, title) in zip(axes, panels):
        _style(ax)
        bins = np.linspace(0, 1 if col == "point_adjusted_f1" else 0.3, 31)
        ax.hist(band[col], bins=bins, color=MUTED, alpha=0.55, rwidth=0.88, label="random detector, 200 seeds")
        lo, hi = np.quantile(band[col], [0.025, 0.975])
        ax.axvspan(lo, hi, color=MUTED, alpha=0.10, linewidth=0, label="middle 95% of random")
        top = ax.get_ylim()[1]
        for i, (name, color) in enumerate(SERIES.items()):
            x = results[name][key][metric]
            ax.axvline(x, color=color, linewidth=2, label=LABELS[name])
            ax.text(x, top * (0.95 - 0.11 * i), f" {LABELS[name]} {x:.2f}", color=INK, fontsize=8, va="top")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("F1 on test streams", fontsize=8, color=INK_2)
        ax.set_ylabel("random seeds", fontsize=8, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8,
               labelcolor=INK_2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    _save(fig, "chance_band.png")
    return fig
