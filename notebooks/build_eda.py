"""Build notebooks/eda.ipynb, then execute it:

    PYTHONPATH=src python notebooks/build_eda.py
    PYTHONPATH=src jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb

Needs the data (`python -m streamanomaly download`) and the detector results (`python -m streamanomaly run`).
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Looking at the data before trusting any detector

An **anomaly detector** watches a stream of numbers and raises an alarm when something looks wrong. Before
comparing detectors, this notebook asks three questions about the benchmark itself, the
[Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB):

1. **How generous are the labels?** Each incident is marked with a *window*, a stretch of time, and an alarm
   anywhere inside it counts as a catch. If the windows are wide, random alarms will catch incidents too.
2. **How hard are the anomalies?** If the highest value or the biggest jump in a stream usually *is* the
   incident, a one-line rule solves the benchmark (the critique by Wu & Keogh, 2021).
3. **Where does pure chance land?** We run a detector that alarms at random 200 times, so a real detector has
   to beat that whole range of luck, not one draw.

All the logic lives in `src/streamanomaly`; this notebook only calls it."""),
    code("""import json
import warnings

import numpy as np
import pandas as pd
from IPython.display import display

warnings.filterwarnings("ignore")
from streamanomaly import data, eda, plots
from streamanomaly.data import ROOT

pd.set_option("display.precision", 3)"""),
    md("""## 1. What is in the benchmark

58 streams in 7 categories. Two are synthetic: *artificialNoAnomaly* has no incidents at all, which makes it
a pure false-alarm test. The rest are real: AWS server metrics, online ad prices, known machine failures,
road traffic and Twitter mention counts.

The first 15% of every stream is a **warm-up**. Detectors may learn from it, and it is never scored. Windows
that end inside the warm-up are dropped, which leaves 107 of NAB's 116."""),
    code("""wt = eda.window_table()
summary = wt.groupby("category").agg(
    streams=("file", "size"), median_length=("length", "median"), windows=("windows", "sum"),
    window_share=("coverage", "mean"), median_window_width=("mean_width", "median"))
summary"""),
    md("""One example from each category. Grey is the warm-up; orange shading is a labelled incident window."""),
    code("""examples = {}
for cat, group in wt[wt.windows > 0].groupby("category"):
    examples[cat] = group.sort_values("windows", ascending=False).file.iloc[0]
examples["artificialNoAnomaly"] = wt[wt.category == "artificialNoAnomaly"].file.iloc[0]
plots.category_gallery(dict(sorted(examples.items())));"""),
    md("""**Look at the labels, not just the lines.** Most windows sit on an obvious spike or dip, but not all
of them. The third AWS window covers a quiet stretch with nothing visible in it. The traffic stream has clear
dips (around two thirds of the way through, and at the very end) that carry no label. Detectors that alarm
there are scored as wrong. Wu & Keogh (2021) flag this kind of label noise in NAB, and it caps how high any
detector can score."""),
    md("""## 2. How generous are the windows?

NAB makes each stream's windows add up to about 10% of its length, split evenly across its incidents. So
across the scored part of a stream, about **one point in nine** sits inside some window. A window is often
hundreds of points wide: a day or more of 5-minute readings."""),
    code("""scored = wt[wt.windows > 0]
print(f"Share of scored points inside a window: {scored.coverage.mean():.1%} on average "
      f"(range {scored.coverage.min():.1%} to {scored.coverage.max():.1%})")
print(f"Median window width: {scored.mean_width.median():.0f} points")"""),
    md("""**What that does to random alarms.** Suppose a detector raises alarms completely at random, on a
fraction *q* of points. A window of width *w* is "caught" if at least one alarm lands inside it, which
happens with probability 1 − (1 − q)^w. With the threshold the random detector tuned, q ≈ 0.24%. For a
300-point window that is a coin flip:"""),
    code("""for q in (0.001, 0.0024, 0.005):
    print(f"alarm on {q:.2%} of points -> chance of catching a 300-point window: {1 - (1 - q) ** 300:.0%}")"""),
    md("""## 3. Are the incidents near the end of the stream?

Some benchmarks record machines "run to failure", so the incident is almost always at the end, and a
detector can score well just by alarming late. If the labels were spread evenly over the scored part
(15–100%), about 29% would fall in the last quarter."""),
    code("""pos = np.concatenate(scored.label_positions.values)
print(f"{len(pos)} labelled incidents; quartiles of position: {np.quantile(pos, [.25, .5, .75]).round(2)}")
print(f"Share in the last quarter of the stream: {(pos > .75).mean():.0%} (even spread would give ~29%)")"""),
    md("""No strong run-to-failure bias: the incidents are spread through the streams."""),
    md("""## 4. Could a one-line rule find the incidents?

The test: after the warm-up, take the stream's single **highest value**, **lowest value** and **biggest
step-to-step jump**. Does any of those three points fall inside a labelled window? Three blind guesses would
hit with probability 1 − (1 − coverage)³, which is about 30%."""),
    code("""ol = eda.one_liner_hits()
print(f"One-liner hits a window in {ol['any'].sum()} of {len(ol)} streams ({ol['any'].mean():.0%}); "
      f"chance alone: {ol.chance_any.mean():.0%}")
ol.groupby("category")[["max", "min", "jump", "any", "chance_any"]].mean()"""),
    md("""In most streams the most extreme point *is* the incident. That makes the benchmark easier than it
looks, but it **does not** help a streaming detector much. A one-liner like this needs to see the whole
stream first, while a real detector has to decide at each moment whether *this* value is the extreme one.
What it does tell us: a good detector mostly needs to recognise big, rare departures without alarming on
ordinary noise. That is a precision problem, so false alarms are where detectors should differ."""),
    md("""## 5. Where does chance land?

The random detector was rerun with 200 different seeds. Each run was tuned and tested exactly like the real
detectors: the threshold was chosen on the tuning streams and the score reported on the test streams.
Grey bars show the 200 random results; coloured lines are the real detectors.

- **Event-level F1** (left) treats each incident as one catch or miss and each burst of false alarms as one
  false alarm, like an on-call pager.
- **Point-adjusted F1** (right) is a common shortcut: if any point in a window is flagged, every point in the
  window counts as caught."""),
    code("""band = eda.random_band(200)
band.to_csv(ROOT / "reports" / "results" / "random_band.csv", index=False)
results = json.loads((ROOT / "reports" / "results" / "benchmark.json").read_text())["detectors"]
plots.chance_band(band, results);"""),
    code("""rows = []
for name in ("rolling_z", "iforest", "rcf", "lstm_ae"):
    t = results[name]["test"]
    rows.append({"detector": plots.LABELS[name], "event F1": t["f1"],
                 "random seeds beating it (event F1)": (band.f1 >= t["f1"]).mean(),
                 "point-adjusted F1": t["point_adjusted_f1"],
                 "random seeds beating it (point-adjusted)": (band.point_adjusted_f1 >= t["point_adjusted_f1"]).mean()})
q = band[["f1", "point_adjusted_f1"]].quantile([.025, .5, .975])
display(pd.DataFrame(rows).set_index("detector"))
print("Random detector, 200 seeds (2.5% / median / 97.5%):")
q"""),
    md("""## 6. Is the winner really better, or just lucky on these streams?

Random Cut Forest and the LSTM autoencoder both clear the chance band. To compare two detectors with each
other, we resample the **test streams** (not individual windows, since windows in the same stream are
related) 2,000 times and recompute the F1 difference each time. If the middle 95% of those differences
includes zero, the data cannot tell the two apart."""),
    code("""pairs = [("lstm_ae", "rcf"), ("rcf", "rolling_z"), ("lstm_ae", "rolling_z"), ("rcf", "iforest")]
rows = []
for a, b in pairs:
    r = eda.paired_bootstrap(a, b, results)
    rows.append({"comparison": f"{plots.LABELS[a]} minus {plots.LABELS[b]}", "F1 difference": r["diff"],
                 "95% interval low": r["ci95"][0], "95% interval high": r["ci95"][1],
                 "share of resamples where first is better": r["share_a_better"]})
pd.DataFrame(rows).set_index("comparison")"""),
    md("""## What we learned

- **The windows are generous.** About 11% of every scored stream is inside a window, so random alarms catch
  about a fifth of the incidents (median over 200 seeds; the middle 95% of seeds catch 1% to 51%). Recall on its own means little on NAB; precision and false alarms carry
  the signal.
- **The rolling z-score and Isolation Forest sit at the median of chance** on event-level F1. Tuned this way,
  they are no better than random alarms.
- **Random Cut Forest (0.24) and the LSTM autoencoder (0.25) beat all 200 random runs** (random best about
  0.17). Their skill shows up mostly as fewer false alarms.
- **They are tied with each other.** The 95% interval for their difference runs from about -0.08 to +0.13. A
  deep model trained on each stream's warm-up buys nothing over a streaming forest that needs no training.
- **Point-adjusted F1 cannot separate anything.** Random detectors span roughly 0.04 to 0.78 on it, and every
  real detector, Random Cut Forest included, sits inside that range. A paper that reports only point-adjusted
  F1 with no random baseline is not telling you much.
- **The anomalies are mostly the extreme points**, so the gap between detectors comes from how they handle
  ordinary noise, not from finding subtle incidents.

Next: stricter scoring (early detection, alarm suppression) and results by category."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("eda.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")
