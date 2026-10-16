# stream-anomaly: does your anomaly detector beat a coin flip?

> **Status: scaffold.** The pipeline runs end to end. The numbers below are a first pass, and the write-up
> comes later (see TODO.md).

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

What this shows so far:
- **Random Cut Forest is the only detector that clearly beats random alarms.** Its F1 more than doubles
  (0.24 vs 0.10), and it raises a quarter as many false alarms. The rolling z-score and Isolation Forest are
  no better than chance on this scoring.
- The popular "point-adjusted" score tells a different story: random comes *first* (0.69) and Random Cut
  Forest only third (0.49). A scoring rule that rewards chance can hide the one detector that works.

Next: why chance does so well, and whether Random Cut Forest's lead holds up per category and under stricter
scoring.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
PYTHONPATH=src python -m streamanomaly download
PYTHONPATH=src python -m streamanomaly run
```

## Background

This revisits a 2022 AWS certification lab that streamed synthetic data through Kinesis's built-in Random Cut
Forest and stopped at "it produced anomaly scores". This time the same algorithm is checked against labels.

NAB is © Numenta, MIT-licensed. Data is downloaded at runtime and not redistributed here.
