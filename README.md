# stream-anomaly: does your anomaly detector beat a coin flip?

An **anomaly detector** watches a stream of numbers, such as a server's CPU, a machine's temperature or
taxi demand, and raises an alarm when something looks wrong. This project puts five detectors through an
honest test on real streams where people marked the true incidents. Every result is checked against a
detector that alarms **at random**.

## The answer in one minute

- **Two learned detectors genuinely beat luck.** Random Cut Forest (the algorithm built into AWS Kinesis and
  SageMaker) and an LSTM autoencoder beat all 200 runs of a random-alarm detector.
- **But a simple rule ties them once scoring works like a real pager.** The rule is "alarm when a reading is
  far from the last day's average". With a one-day cooldown between pages and credit only for early
  warnings, the learned detectors' edge disappears. Most of their advantage was raising fewer duplicate
  alarms.
- **The score most papers report can't tell skill from luck.** On "point-adjusted F1", random alarms score
  anywhere from 0.04 to 0.78, and every real detector lands inside that range.

![Chance band](reports/figures/chance_band.png)

*Grey bars: 200 runs of a random-alarm detector. Coloured lines: the real detectors. Each panel scores them
a different way.*

## How it works (in plain words)

**The data.** The [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB) has 58 streams: AWS
server metrics, online ad prices, machine failures, road traffic, Twitter mention counts and a few synthetic
ones. Each incident has a labelled moment and a **window** around it. An alarm anywhere in the window counts
as catching it.

**The detectors.**

| Detector | Idea | Analogy |
|---|---|---|
| Random | Pure noise: the yardstick | A coin flip |
| Rolling z-score | How far is this reading from the last day's average, in standard deviations? | "Is this unusual for today?" |
| Isolation Forest | Strange patterns can be singled out with fewer random cuts | Twenty questions: odd items are found in fewer questions |
| Random Cut Forest | The same idea, on a forest that keeps updating as data streams in | Twenty questions with a memory that moves forward |
| LSTM autoencoder | A small neural network learns to rebuild normal patterns, and rebuilds strange ones badly | Someone who knows the rhythm hears a wrong note |

**From score to page.**

```mermaid
flowchart LR
    A[stream of readings] --> B[detector score<br/>uses only the past]
    B --> C[normalize against<br/>the warm-up period]
    C --> D{over the<br/>threshold?}
    D -- yes --> E[page<br/>then quiet for a day]
    E --> F[scored against<br/>labelled windows]
```

## Evaluation methodology (the honesty part)

| Rule | Why it matters |
|---|---|
| **No peeking at the future.** The score at 3:05 pm uses only data up to 3:05 pm. A test changes future values and checks that earlier scores don't move. | A detector that sees the future isn't a detector. |
| **Warm-up period.** Detectors learn only from the first 15% of each stream, and nothing there is scored. | Learning from the test period is leakage. |
| **Thresholds tuned on different streams.** 19 streams choose each detector's threshold; the other 39 are only for reporting. The tuned-on-test number is kept as a contrast. | Tuning on the streams you report on flatters the result. |
| **Incident-level counting.** Each incident is caught or missed. Each burst of alarms outside every window is one false alarm. | Counting points rewards long alarms. |
| **Strict "pager" scoring.** Only early warnings count, and the pager stays quiet for a day after a page. | That is how alerts actually reach on-call engineers. |
| **A random detector, rerun with 200 seeds.** | A skill claim has to beat the whole range of luck, not one draw. |
| **Paired bootstrap over streams** to compare detectors. | Two detectors 0.02 apart on 81 incidents may not be different at all. |

## Results (39 test streams, 81 incidents)

| Detector | Event F1 | Precision | Recall | False alarms | **Strict (pager) F1** | Point-adjusted F1 |
|---|---|---|---|---|---|---|
| Random (seed 0) | 0.10 | 0.06 | 0.31 | 388 | 0.10 | 0.69 |
| Random, 200 seeds (middle 95%) | 0.02–0.15 | | | | 0.02–0.11 | 0.04–0.78 |
| Rolling z-score | 0.11 | 0.08 | 0.15 | 131 | **0.20** | 0.31 |
| Isolation Forest | 0.11 | 0.06 | 0.59 | 770 | 0.13 | 0.53 |
| Random Cut Forest | **0.24** | **0.20** | 0.30 | **96** | **0.21** | 0.49 |
| LSTM autoencoder | **0.25** | **0.20** | 0.35 | 112 | **0.19** | 0.52 |

*Precision* is the share of alarms that were real. *Recall* is the share of incidents caught. *F1* combines
them, from 0 to 1.

- **Event-level:**
  - Random Cut Forest and the LSTM beat the rolling z-score. The 95% bootstrap intervals for the difference
    are +0.03 to +0.25 and +0.04 to +0.28.
  - Random Cut Forest and the LSTM are tied with each other.
- **Strict:**
  - The rolling z-score, Random Cut Forest and the LSTM can't be told apart (every interval crosses zero).
  - Why: the rolling z-score *chatters*, firing many short bursts near anything unusual, and a cooldown
    turns that chatter into one page.
- **Low absolute scores are normal here.** Some NAB labels look wrong, and every detector uses one threshold
  for all streams.

### Why luck does so well on this benchmark ([EDA notebook](notebooks/eda.ipynb))

- **The windows are wide.** They cover about 11% of every stream, so random alarms catch about a fifth of
  incidents.
- **Most incidents are the most extreme point in their stream.** In 43 of 52 streams, the maximum, the
  minimum or the biggest jump falls inside a window, against about 30% by chance. The hard part is staying
  quiet through ordinary noise.
- **Some labels look wrong.** Some windows contain nothing visible, and some obvious dips have no label.
- **There is no end-of-stream bias.** 27% of incidents fall in the last quarter of their stream, against
  about 29% if they were spread evenly.

## Explore

- **[Walkthrough notebook](notebooks/walkthrough.ipynb):** one machine-failure stream from raw readings to
  pages, then the whole benchmark.
- **[EDA notebook](notebooks/eda.ipynb):** the labels, the chance band, and the results by category.
- **[blog.md](blog.md):** the story behind the project.

![One stream, end to end](reports/figures/detector_trace.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # rrcf needs setuptools<81, pinned here
pytest -q                                    # offline tests on synthetic streams
PYTHONPATH=src python -m streamanomaly download
PYTHONPATH=src python -m streamanomaly run   # random, rolling z, Isolation Forest, Random Cut Forest (~12 min)
pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=src python -m streamanomaly run --detectors lstm_ae   # ~1 min on CPU
```

Notebooks: `PYTHONPATH=src python notebooks/build_eda.py`, then
`PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb`. Do the same for
`build_walkthrough.py` / `walkthrough.ipynb`; the EDA notebook writes the random band the walkthrough reads.

## Project layout

```
src/streamanomaly/
  data.py        NAB registry + downloader (pinned commit, two mirrors)
  detectors.py   random, rolling z-score, Isolation Forest, Random Cut Forest (rrcf), LSTM autoencoder
  evaluate.py    normalization, alarms, pages, event-level / strict / point-adjusted scoring, threshold tuning
  split.py       tune/test split by stream, stratified by category
  scores.py      score cache (data/scores)
  eda.py         window coverage, one-liner test, random chance band, paired bootstrap
  plots.py       figures (reports/figures)
notebooks/       build_*.py scripts and the executed notebooks
reports/results/ benchmark.json, random_band.csv
tests/           causality, counting, pager and split tests
```

## Data and license

NAB is © Numenta and MIT-licensed (Lavin & Ahmad, 2015). The data is downloaded at runtime from a pinned
commit and not redistributed here. Code: MIT. Prior work and critiques are listed in [PRIOR_ART.md](PRIOR_ART.md).

## Background, and where this goes next

This revisits a 2022 AWS certification lab. That lab streamed synthetic data through Kinesis's built-in
Random Cut Forest and stopped at "it produced anomaly scores". This time the same algorithm is checked
against labelled incidents.

Next:
- NAB's official scorer, so the numbers compare with published ones.
- Per-stream thresholds.
- Optionally, replaying a stream through a current AWS streaming service.
