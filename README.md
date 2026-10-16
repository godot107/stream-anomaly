# stream-anomaly: does your anomaly detector beat a coin flip?

> **Status: analysis done.** Five detectors, three scoring rules and an EDA notebook are complete. The blog post
> and walkthrough notebook are next (see TODO.md).

## The question

An *anomaly detector* watches a stream of numbers, such as server CPU, machine temperature or taxi demand,
and raises an alarm when something looks wrong. Vendors and papers report impressive scores for these
detectors. This project asks two plain questions:

1. On real streams where humans have marked the true incidents, do sophisticated detectors (Isolation Forest,
   Random Cut Forest, an LSTM autoencoder) actually beat a simple rule like "alarm when today's value is far
   from the recent average"?
2. Does the *usual way of scoring* detectors tell the truth? To check, we always include a detector that
   raises alarms **at random**. Any score it does well on is measuring the labels, not skill.

## How it is measured (in plain words)

- **Data:** the [Numenta Anomaly Benchmark](https://github.com/numenta/NAB): 58 real and synthetic streams
  with 116 labelled incident windows.
- **No peeking at the future.** A detector deciding about 3:05 pm may only use data up to 3:05 pm. Each
  stream's first 15% is a warm-up period: detectors learn from it, and nothing in it is scored.
- **Event-level scoring, like an on-call pager.**
  - Catching an incident means at least one alarm went off during its window.
  - A *false alarm* is a burst of alarms when nothing was wrong.
  - *Precision* is the share of alarm bursts that were real.
  - *Recall* is the share of incidents caught.
  - *Delay* is how long after the incident the first alarm came.
- **An honest threshold.** The alarm threshold is chosen on one third of the streams and then judged on the
  other two thirds, which the tuning never saw. Choosing it on the same streams you report on is a common
  shortcut; we show how much it flatters the result.

## First pass (test streams, threshold tuned on held-out streams)

| Detector | Event F1 | Precision | Recall | False alarms | Point-adjusted F1 (inflated) |
|---|---|---|---|---|---|
| random | 0.10 | 0.06 | 0.31 | 388 | 0.69 |
| rolling z-score | 0.11 | 0.08 | 0.15 | 131 | 0.31 |
| Isolation Forest | 0.11 | 0.06 | 0.59 | 770 | 0.53 |
| Random Cut Forest | **0.24** | **0.20** | 0.30 | **96** | 0.49 |
| LSTM autoencoder | **0.25** | **0.20** | 0.35 | 112 | 0.52 |

Strict "pager" F1 (early warning, one-day cooldown, threshold re-tuned on the held-out streams): random 0.10 ·
rolling z-score **0.20** · Isolation Forest 0.13 · Random Cut Forest **0.21** · LSTM autoencoder **0.19**.

### Is that better than luck, and does the scoring rule matter?

To find out, the random detector was rerun with 200 different seeds, each tuned and tested exactly like the
real detectors. The grey bars below are those 200 runs of pure luck. Each panel uses a different scoring
rule:

- **Event-level:** each incident is caught or missed, and each burst of false alarms counts once.
- **Strict:** closer to a real on-call pager. An alarm only counts if it comes *before* the labelled moment,
  and after a page the pager stays quiet for a day.
- **Point-adjusted:** the common shortcut.

![Chance band](reports/figures/chance_band.png)

- **Event-level: Random Cut Forest (0.24) and the LSTM autoencoder (0.25) beat all 200 random runs.** The
  rolling z-score and Isolation Forest land at the median of luck.
- **Strict pager scoring: every detector beats luck, and the simple rolling z-score ties the fancy ones**
  (0.20 vs 0.21 and 0.19). Resampling the test streams puts every gap between those three within noise.
  - Why: the rolling z-score *chatters*. Near an incident it fires many short, separate alarm bursts, each
    one a false alarm under event-level scoring. A one-day cooldown turns that chatter into a single page.
  - Much of the fancy detectors' edge was simply raising fewer duplicate alarms.
- **Point-adjusted F1 can't tell anything apart.** Random runs span 0.04 to 0.78 on it, and every real
  detector sits inside that range.
- **By category the numbers are too noisy to rank detectors.** Each category has only 4 to 21 test incidents.

**Takeaway:** before deploying a learned detector, try a rolling z-score with an alarm cooldown. Score
everything against a random detector, using the rule your on-call team will actually live with.

### Why luck does so well here (from the [EDA notebook](notebooks/eda.ipynb))

- **The incident windows are wide.** They cover about 11% of every stream, and a typical one is about 240
  readings long. An alarm on just 0.24% of readings has a coin-flip chance of landing in a 300-reading
  window.
- **Most incidents are the most extreme point in the stream.** In 43 of 52 streams, the highest value, the
  lowest value or the biggest jump falls inside a window; blind guesses would manage that about 30% of the
  time. The difficulty is not finding subtle incidents but staying quiet through ordinary noise.
- **Some labels are questionable.** A few windows have nothing visible in them, and some clear dips have no
  label. This caps how high any detector can score.
- **There is no "end-of-stream" bias.** Incidents are spread through the streams (27% in the last quarter;
  an even spread would give 29%).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
PYTHONPATH=src python -m streamanomaly download
PYTHONPATH=src python -m streamanomaly run
pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu   # optional
PYTHONPATH=src python -m streamanomaly run --detectors lstm_ae
```

## Background

This revisits a 2022 AWS certification lab that streamed synthetic data through Kinesis's built-in Random Cut
Forest and stopped at "it produced anomaly scores". This time the same algorithm is checked against labels.

NAB is © Numenta, MIT-licensed. Data is downloaded at runtime and not redistributed here.
