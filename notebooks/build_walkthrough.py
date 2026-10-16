"""Build notebooks/walkthrough.ipynb, then execute it:

    PYTHONPATH=src python notebooks/build_walkthrough.py
    PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb

Needs the data, the detector results (`python -m streamanomaly run`, all five detectors) and
reports/results/random_band.csv (written by eda.ipynb).
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

STREAM = "realKnownCause/machine_temperature_system_failure.csv"

cells = [
    md("""# Does your anomaly detector beat a coin flip? A walkthrough

**The question.** An anomaly detector watches a stream of numbers, such as a server's CPU or a machine's
temperature, and raises an alarm when something looks wrong. Do sophisticated detectors (Isolation Forest,
Random Cut Forest, an LSTM autoencoder) actually beat a simple rule, and does the usual way of scoring them
tell the truth?

**The short answer.**
- Two of the sophisticated detectors (Random Cut Forest and the LSTM autoencoder) do beat random alarms.
- But scored the way an on-call engineer would experience them, the simple rule ties them once it is given a
  one-day cooldown between pages.
- The score most papers report (point-adjusted F1) cannot tell any detector apart from random alarms.

This notebook walks one real stream through the whole pipeline, then zooms out to the full benchmark. All the
logic lives in `src/streamanomaly`; this notebook only calls it. The companion `eda.ipynb` looks at the
benchmark's labels in detail."""),
    code(f"""import json
import warnings

import numpy as np
import pandas as pd
from IPython.display import display

warnings.filterwarnings("ignore")
from streamanomaly import data, eda, plots
from streamanomaly.data import ROOT
from streamanomaly.detectors import DETECTORS
from streamanomaly.evaluate import alarms, evaluate, normalize, pages
from streamanomaly.scores import scores_for

pd.set_option("display.precision", 3)
RESULTS = json.loads((ROOT / "reports" / "results" / "benchmark.json").read_text())["detectors"]
STREAM = "{STREAM}\""""),
    md("""## 1. One stream: an industrial machine that failed

The [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB) has 58 streams in which people marked
the real incidents. This one is a temperature sensor on a large industrial machine, read every 5 minutes for
about 11 weeks. The machine had a planned shutdown and later a catastrophic failure.

Each incident is marked twice:
- a **labelled instant**: when it happened;
- a **window** around that instant. An alarm anywhere in the window counts as catching it.

The first 15% of the stream is a **warm-up period**. Detectors may learn what "normal" looks like from it,
and nothing in it is scored."""),
    code("""s = data.load_series(STREAM)
print(f"{len(s.frame):,} readings from {s.frame.timestamp.iloc[0]:%Y-%m-%d} to {s.frame.timestamp.iloc[-1]:%Y-%m-%d}")
print(f"warm-up: first {s.probation:,} readings; {len(s.windows)} labelled windows")
s.frame.head()"""),
    md("""## 2. The detectors, in plain words

Every detector turns the stream into a **score**: one number per reading, where higher means stranger. None
of them may look ahead. The score at 3:05 pm uses only readings up to 3:05 pm, and a test in `tests/` checks
this by changing future values and confirming that earlier scores don't move.

| Detector | Idea | Analogy |
|---|---|---|
| **Random** | Pure noise. The yardstick: any score it does well on measures the labels, not skill. | A coin flip |
| **Rolling z-score** | How many standard deviations is this reading from the last day's average? | "Is this unusual for today?" |
| **Isolation Forest** | Learns, from the warm-up, how easy each recent pattern is to isolate with random cuts. Strange patterns isolate quickly. | Twenty questions: odd items are found in fewer questions |
| **Random Cut Forest** | The same idea, but the forest keeps updating on a sliding window of recent data. This is the algorithm built into AWS Kinesis and SageMaker. | Twenty questions with a memory that moves forward |
| **LSTM autoencoder** | A small neural network that learns, from the warm-up, to compress and rebuild the last 32 readings. It rebuilds normal patterns well and strange ones badly. | Someone who has memorised the usual rhythm notices a wrong note |"""),
    md("""## 3. From scores to pages

Scores from different detectors (and different streams) live on wildly different scales. Three steps turn
them into decisions:

1. **Normalize.** Each stream's scores are compared with that stream's own warm-up period, so "10" means
   "far stranger than anything during warm-up" for every detector.
2. **Threshold.** One threshold per detector, chosen on a separate third of the streams that this stream is
   *not* part of. Tuning on the streams you report on is a common shortcut that flatters results.
3. **Page.** Like a real on-call pager: the first reading over the threshold sends a page, and the pager then
   stays quiet for a day. A page only counts as a **catch** if it arrives *before* the labelled instant
   (early warning). A page outside every window is a **false page**.

The figure shows the raw stream (top), then each detector's normalized score on a log scale. The dashed line
is its threshold and the dots are its pages."""),
    code("""plots.detector_trace(STREAM, RESULTS);"""),
    code("""rows = []
for name in ("random", "rolling_z", "iforest", "rcf", "lstm_ae"):
    norm = normalize(scores_for(DETECTORS[name](), s), s.probation)
    th = RESULTS[name]["strict_threshold"]
    m = evaluate([s], {s.name: norm}, th, strict=True)
    rows.append({"detector": plots.LABELS[name], "threshold": th,
                 "pages": int(pages(alarms(norm, th, s.probation)).sum()),
                 "incidents caught early": f"{m['detected']} of {m['windows']}", "false pages": m["false_alarms"]})
pd.DataFrame(rows).set_index("detector")"""),
    md("""What one stream shows:

- **The first window is inside the warm-up**, so it is not scored. That leaves three incidents.
- **Random "catches" all three**, by paging 62 times, 56 of them false. Catching incidents means nothing on its
  own; the false pages are the cost.
- **One threshold for all streams is a blunt tool.** The rolling z-score clearly reacts to the crash in
  mid-December, but its threshold was tuned across every stream, and a jump that is huge here is ordinary
  noise elsewhere. Isolation Forest's score here never reaches its threshold.
- **The LSTM autoencoder gives early warning of two of the three incidents**, at the price of several false
  pages. At least one of those (the dip in early February) looks like a real event that simply has no label.

One stream is an anecdote. The rest of the notebook asks what holds across the benchmark."""),
    md("""## 4. Across the whole benchmark

58 streams: 19 for choosing thresholds and 39 for testing, split by stream so that no test stream influences
its own threshold. Each detector is scored three ways:

- **Event-level:** each incident is caught or missed, and each burst of alarms outside the windows counts as
  one false alarm.
- **Strict (pager):** early warning only, with a one-day cooldown, as in section 3.
- **Point-adjusted:** a common shortcut in papers. If any point of a window is flagged, every point of the
  window counts as caught.

*Precision* is the share of alarms (or pages) that were real. *Recall* is the share of incidents caught.
*F1* combines the two into one number between 0 and 1."""),
    code("""rows = []
for name in ("random", "rolling_z", "iforest", "rcf", "lstm_ae"):
    t, st = RESULTS[name]["test"], RESULTS[name]["test_strict"]
    rows.append({"detector": plots.LABELS[name],
                 "event F1": t["f1"], "event precision": t["precision"], "event recall": t["recall"],
                 "false alarms": t["false_alarms"],
                 "strict F1": st["f1"], "false pages": st["false_alarms"],
                 "point-adjusted F1": t["point_adjusted_f1"]})
table = pd.DataFrame(rows).set_index("detector")
table"""),
    md("""## 5. Is any of that better than luck?

The random detector above is one roll of the dice. To see the full range of luck, it was rerun with 200
different seeds, each tuned and tested exactly like the real detectors (in `eda.ipynb`). Grey bars are those
200 runs; coloured lines are the real detectors."""),
    code("""band = pd.read_csv(ROOT / "reports" / "results" / "random_band.csv")
plots.chance_band(band, RESULTS);
luck = pd.DataFrame({"event F1": band.f1, "strict F1": band.strict_f1, "point-adjusted F1": band.point_adjusted_f1})
luck.quantile([0.025, 0.5, 0.975, 1.0]).rename(index={0.025: "2.5%", 0.5: "median", 0.975: "97.5%", 1.0: "best of 200"})"""),
    md("""- **Event-level (left):** Random Cut Forest and the LSTM beat all 200 random runs. The rolling z-score and
  Isolation Forest land right at the median of luck.
- **Strict (middle):** every detector beats luck, and the rolling z-score jumps up to join the leaders.
- **Point-adjusted (right):** random runs spread from about 0.04 to 0.78, and every real detector sits inside
  that range. This score cannot separate skill from luck on NAB."""),
    md("""## 6. Is the leader really better, or just lucky on these streams?

To compare two detectors, resample the 39 test streams with replacement 2,000 times and recompute the F1
difference each time. Whole streams are resampled, not individual incidents, because incidents in the same
stream are related. If the middle 95% of differences includes zero, the data cannot tell the two apart."""),
    code("""rows = []
for strict in (False, True):
    for a, b in (("rcf", "rolling_z"), ("lstm_ae", "rolling_z"), ("lstm_ae", "rcf")):
        r = eda.paired_bootstrap(a, b, RESULTS, strict=strict)
        rows.append({"scoring": "strict" if strict else "event-level",
                     "comparison": f"{plots.LABELS[a]} minus {plots.LABELS[b]}",
                     "F1 difference": r["diff"], "95% low": r["ci95"][0], "95% high": r["ci95"][1],
                     "tells them apart?": "yes" if r["ci95"][0] > 0 or r["ci95"][1] < 0 else "no"})
pd.DataFrame(rows).set_index(["scoring", "comparison"])"""),
    md("""Under event-level scoring, both learned detectors are genuinely better than the rolling z-score. Under
strict scoring, none of the three can be told apart.

**Why the gap closes.** The rolling z-score *chatters*: near anything unusual, it fires many short, separate
bursts of alarms, and event-level scoring counts each burst outside a window as a false alarm. A one-day
cooldown collapses that chatter into a single page. Much of what made the learned detectors look better was
simply raising fewer duplicate alarms, and a cooldown rule gives the simple detector that for free."""),
    md("""## What to take away

1. **Always score against a random detector, over many seeds.** On NAB, random alarms catch about a fifth of
   incidents, because the windows cover about 11% of every stream.
2. **Don't trust point-adjusted F1.** It ranks a coin flip alongside everything else.
3. **Score with the rule your on-call team will live with.** The ranking of detectors changed when the scoring
   matched how pages actually reach people.
4. **Try the simple baseline with a cooldown first.** Here it matched a streaming forest and a neural network.

**Limits.**
- One benchmark, 81 test incidents. Per-category results are too noisy to rank (see `eda.ipynb`).
- Some NAB labels look wrong, which caps every detector's score.
- One global threshold per detector. Per-stream thresholds would help every detector, and the simple one
  most.
- Detectors use default settings with no tuning beyond the threshold."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("walkthrough.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")
