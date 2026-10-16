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

Each stream starts with a **warm-up**, following NAB's own rule: the first 15% of the stream, capped at 750
readings. Detectors may learn from it, and it is never scored. All 116 of NAB's windows end after the
warm-up."""),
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
happens with probability 1 − (1 − q)^w. With the threshold the random detector typically tunes, q ≈ 0.08%,
which catches a 300-point window about one time in five. Alarm a little more often and it quickly becomes a
coin flip:"""),
    code("""for q in (0.0008, 0.0024, 0.005):
    print(f"alarm on {q:.2%} of points -> chance of catching a 300-point window: {1 - (1 - q) ** 300:.0%}")"""),
    md("""## 3. Are the incidents near the end of the stream?

Some benchmarks record machines "run to failure", so the incident is almost always at the end, and a
detector can score well just by alarming late. If the labels were spread evenly over the scored part of
each stream, a little over a quarter (about 26–29%) would fall in the last quarter."""),
    code("""pos = np.concatenate(scored.label_positions.values)
print(f"{len(pos)} labelled incidents; quartiles of position: {np.quantile(pos, [.25, .5, .75]).round(2)}")
print(f"Share in the last quarter of the stream: {(pos > .75).mean():.0%} (even spread would give ~26-29%)")"""),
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

- **Event-level F1** (top left) treats each incident as one catch or miss, and each burst of false alarms as one
  false alarm.
- **Strict F1** (top right) is closer to a real on-call pager. An incident only counts as caught if the alarm
  came **before** the labelled moment, as an early warning. After a page, the pager stays quiet for a day
  and pages again if the alarm is still on, so a detector that alarms all the time is punished.
- **Point-adjusted F1** (bottom left) is a common shortcut: if any point in a window is flagged, every point in
  the window counts as caught.
- **NAB's official score** (bottom right) is the benchmark's own scoring function, ported from its source
  (section 8). It rewards early detection, and charges a small cost for every alarm point outside a window.
  This panel uses the pager cooldown, because without it NAB's per-point charges swamp everything (section 8)."""),
    code("""band = eda.random_band(200)
band.to_csv(ROOT / "reports" / "results" / "random_band.csv", index=False)
results = json.loads((ROOT / "reports" / "results" / "benchmark.json").read_text())["detectors"]
plots.chance_band(band, results);"""),
    code("""rows = []
for name in ("rolling_z", "iforest", "rcf", "lstm_ae"):
    t, st, nab = results[name]["test"], results[name]["test_strict"], results[name]["nab"]["standard_paged"]["test"]
    rows.append({"detector": plots.LABELS[name],
                 "event F1": t["f1"], "beaten by (share of seeds)": (band.f1 >= t["f1"]).mean(),
                 "strict F1": st["f1"], "beaten by ": (band.strict_f1 >= st["f1"]).mean(),
                 "point-adjusted F1": t["point_adjusted_f1"],
                 "beaten by  ": (band.point_adjusted_f1 >= t["point_adjusted_f1"]).mean(),
                 "NAB (paged)": nab, "beaten by   ": (band.nab_standard_paged >= nab).mean()})
q = band[["f1", "strict_f1", "point_adjusted_f1", "nab_standard_paged"]].quantile([.025, .5, .975])
display(pd.DataFrame(rows).set_index("detector"))
print("Random detector, 200 seeds (2.5% / median / 97.5%):")
q"""),
    md("""## 6. Is the winner really better, or just lucky on these streams?

To compare two detectors with each other, we resample the **test streams** (not individual windows, since windows in the same stream are
related) 2,000 times and recompute the F1 difference each time. If the middle 95% of those differences
includes zero, the data cannot tell the two apart."""),
    code("""pairs = [("lstm_ae", "rcf"), ("rcf", "rolling_z"), ("lstm_ae", "rolling_z"), ("rcf", "iforest"), ("lstm_ae", "iforest")]
rows = []
for strict in (False, True):
    for a, b in pairs:
        r = eda.paired_bootstrap(a, b, results, strict=strict)
        rows.append({"scoring": "strict" if strict else "event-level",
                     "comparison": f"{plots.LABELS[a]} minus {plots.LABELS[b]}", "F1 difference": r["diff"],
                     "95% low": r["ci95"][0], "95% high": r["ci95"][1]})
pd.DataFrame(rows).set_index(["scoring", "comparison"])"""),
    md("""- **Event-level:** the LSTM autoencoder beats every other detector. Random Cut Forest does *worse* than
  the rolling z-score: the threshold it tuned on the tuning streams barely fires on the test streams (section 8
  shows how fragile that is).
- **Strict:** the rolling z-score, Random Cut Forest and the LSTM are within noise of each other, and both
  learned detectors beat Isolation Forest.

Why does the rolling z-score catch up under strict scoring? It **chatters**. Near anything unusual it fires
many short, separate bursts, and each burst outside a window counts as a false alarm. A one-day pager cooldown
collapses that chatter into a single page. Much of the learned detectors' advantage was raising fewer duplicate
alarms, and a cooldown rule gives the simple detector that for free."""),
    md("""## 7. Does it depend on the kind of stream?

F1 by category on the test streams. **Read this with care:** each category has at most 24 test windows,
so one more catch or miss moves a number a lot, and the rankings change between the two scoring rules. For
the streams with no incidents at all, F1 is meaningless, so the second table counts false alarms instead."""),
    code("""names = ["random", "rolling_z", "iforest", "rcf", "lstm_ae"]
tables = []
for key, label in (("test_by_category", "event-level F1"), ("test_strict_by_category", "strict F1")):
    t = pd.DataFrame({plots.LABELS[n]: {c: m["f1"] for c, m in results[n][key].items()} for n in names})
    t.columns = pd.MultiIndex.from_product([[label], t.columns])
    tables.append(t)
by_cat = pd.concat(tables, axis=1)
by_cat.insert(0, "test windows", pd.Series({c: m["windows"] for c, m in results["rcf"]["test_by_category"].items()}))
display(by_cat.drop(index="artificialNoAnomaly").round(2))
pd.DataFrame({plots.LABELS[n]: {"false alarms, event-level": results[n]["test_by_category"]["artificialNoAnomaly"]["false_alarms"],
                                "false pages, strict": results[n]["test_strict_by_category"]["artificialNoAnomaly"]["false_alarms"]}
              for n in names}).rename_axis("streams with no incidents")"""),
    md("""## 8. NAB's official score, and how fragile the numbers are

NAB ships its own scoring function (`nab/sweeper.py`), ported here in `nab_score.py` and checked against
NAB's own anchors. Unit tests confirm that a perfect detector scores 100 and one that never alarms scores 0.
Recreating NAB's random detector exactly gives 8.2 / 0.0 / 19.4 on the three profiles, inside the ranges NAB
publishes for random (7.95–16.8, −1.6–2.1, 11.3–23.7).

The score rewards early detection inside a window and charges a small penalty for **every alarm point**
outside a window. Two numbers are shown for each profile:

- **test:** the threshold is tuned on the tuning streams and scored on the test streams (the honest number);
- **corpus-tuned:** NAB's own practice, where the threshold is tuned on all 58 streams and scored on the same
  58. This is the number to compare with NAB's published scoreboard.

Each is shown on raw alarms and after the one-day page cooldown."""),
    code("""rows = []
for name in names:
    for profile in ("standard", "reward_low_FP_rate", "reward_low_FN_rate"):
        raw, paged = results[name]["nab"][profile], results[name]["nab"][profile + "_paged"]
        rows.append({"detector": plots.LABELS[name], "profile": profile,
                     "test (raw alarms)": raw["test"], "test (paged)": paged["test"],
                     "corpus-tuned (raw)": raw["corpus_tuned"], "corpus-tuned (paged)": paged["corpus_tuned"]})
nab_table = pd.DataFrame(rows).set_index(["profile", "detector"]).sort_index(level=0, sort_remaining=False)
nab_table.round(1)"""),
    md("""- **On raw alarms, NAB's score punishes our detectors heavily.** The LSTM's error stays high for hours
  after something odd, and NAB charges every one of those points. Detectors built for NAB fire single spikes.
- **With the page cooldown, Isolation Forest, Random Cut Forest and the LSTM beat all 200 random runs.**
  The rolling z-score does not quite clear luck (section 5).
- **Ours are lower than NAB's scoreboard.** On the corpus-tuned standard profile with the cooldown, our Random
  Cut Forest scores about 36, against 51.7 on the scoreboard. The scoreboard's NAB-tuned windowed Gaussian
  scores 39.6, against about 30 for our rolling z-score. Those entries used their own settings and
  post-processing; ours use defaults, one cooldown rule, and thresholds tuned like everything else here.

**How fragile is a single number?** Before aligning the warm-up with NAB's rule, it was an uncapped 15% of
each stream; for the long Twitter streams that is about 2,400 readings instead of 750. Everything else was the
same. The comparison:"""),
    code("""old = json.loads((ROOT / "reports" / "results" / "sensitivity_uncapped_warmup.json").read_text())["detectors"]
pd.DataFrame({plots.LABELS[n]: {"event F1, uncapped warm-up": old[n]["event_f1"],
                                "event F1, NAB warm-up": results[n]["test"]["f1"],
                                "strict F1, uncapped warm-up": old[n]["strict_f1"],
                                "strict F1, NAB warm-up": results[n]["test_strict"]["f1"]} for n in names}).T.round(3)"""),
    md("""- **Random Cut Forest's event-level F1 swings from 0.24 to 0.03.** Its scores are normalized against the
  warm-up, and with a short warm-up that normalization is noisy, so the threshold tuned on the tuning streams
  no longer fits the test streams. Tuned on the test streams themselves, it still scores 0.23.
- **The strict scores barely move** (by at most 0.035), and the three leaders stay tied.

One evaluation choice that looks harmless can flip a headline result, so it is worth reporting more than one."""),
    md("""## What we learned

- **The windows are generous.** About 11% of every scored stream is inside a window, so random alarms catch
  about a fifth of the incidents (median over 200 seeds; the middle 95% of seeds catch 2% to 48%). Recall on
  its own means little on NAB; precision and false alarms carry the signal.
- **Point-adjusted F1 cannot separate anything.** Random detectors span roughly 0.08 to 0.78 on it, and every
  real detector sits inside that range or below it. A paper that reports only point-adjusted F1 with no random
  baseline is not telling you much.
- **Event-level F1 is fragile.** The LSTM autoencoder (0.27) is the only detector that beats chance under it,
  and Random Cut Forest's score depends heavily on the warm-up length (0.24 or 0.03).
- **Strict "pager" scoring (early warning, one-day cooldown) is the stable result.** Every detector beats
  chance under it. The rolling z-score (0.22), Random Cut Forest (0.23) and the LSTM (0.22) cannot be told
  apart, and the same holds with the other warm-up rule.
- **NAB's official score**, with the same cooldown, puts the three learned detectors (30–33) above all 200
  random runs (best 29). The rolling z-score (23.5) sits at the edge of luck.
- **The anomalies are mostly the extreme points**, and some labels look wrong. The benchmark rewards staying
  quiet through ordinary noise more than it rewards spotting subtle incidents.
- **By category the numbers are too noisy to rank detectors.**

**Practical takeaway:**
- Dedupe alarms with a cooldown before anything else.
- Start from the simple baseline.
- Score everything against a random detector, under more than one reasonable scoring rule, including the one
  your on-call team will actually live with."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("eda.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")
