# stream-anomaly: does your anomaly detector beat a coin flip?

An **anomaly detector** watches a stream of numbers, such as a server's CPU, a machine's temperature or
taxi demand, and raises an alarm when something looks wrong. This project puts five detectors through an
honest test on real streams where people marked the true incidents. Every result is checked against a
detector that alarms **at random**.

## The answer in one minute

- **Dedupe alarms and the field levels out.** Scored like a real pager (credit only for early warnings, one
  page per day at most), every detector beats luck. A one-line rule ("alarm when a reading is far from the
  last day's average") ties Random Cut Forest, the algorithm built into AWS Kinesis and SageMaker, and an
  LSTM neural network.
- **On the benchmark's own official score, the learned detectors keep a modest edge.** With the same page
  cooldown, Random Cut Forest, the LSTM and Isolation Forest beat all 200 runs of luck. The one-line rule only
  reaches the edge of luck.
- **The score most papers report can't tell skill from luck.** On "point-adjusted F1", random alarms score
  anywhere from 0.08 to 0.78, and every real detector lands inside that range or below it.
- **Single numbers are fragile.** One innocent-looking setting, the length of the warm-up period, moves
  Random Cut Forest's event-level score from 0.24 to 0.03.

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
| **Warm-up period, NAB's rule:** the first 15% of each stream, capped at 750 readings. Detectors learn only from it, and nothing there is scored. | Learning from the test period is leakage. |
| **Thresholds tuned on different streams.** 19 streams choose each detector's threshold; the other 39 are only for reporting. Tuned-on-test numbers are kept as a contrast. | Tuning on the streams you report on flatters the result. |
| **Incident-level counting.** Each incident is caught or missed. Each burst of alarms outside every window is one false alarm. | Counting points rewards long alarms. |
| **Strict "pager" scoring.** Only early warnings count, and the pager stays quiet for a day after a page. | That is how alerts actually reach on-call engineers. |
| **NAB's official scorer**, ported from its source and checked against its anchors (perfect = 100, silence = 0; NAB's own random detector reproduces its published range). | Comparable with the published scoreboard. |
| **A random detector, rerun with 200 seeds.** | A skill claim has to beat the whole range of luck, not one draw. |
| **Paired bootstrap over streams** to compare detectors. | Two detectors 0.02 apart on 88 incidents may not be different at all. |
| **A sensitivity check**: the same pipeline with an uncapped 15% warm-up. | Shows which conclusions survive a reasonable change of setup. |

## Results (39 test streams, 88 incidents)

| Detector | Event F1 | Precision | Recall | False alarms | **Strict (pager) F1** | Point-adjusted F1 | **NAB score, paged** |
|---|---|---|---|---|---|---|---|
| Random (seed 0) | 0.10 | 0.09 | 0.11 | 97 | 0.10 | 0.32 | 21.0 |
| Random, 200 seeds (middle 95%) | 0.03–0.16 | | | | 0.02–0.11 | 0.08–0.78 | 7.8–24.8 |
| Rolling z-score | 0.13 | 0.11 | 0.17 | 128 | **0.22** | 0.40 | 23.5 |
| Isolation Forest | 0.13 | 0.07 | 0.59 | 687 | 0.15 | 0.55 | **30.5** |
| Random Cut Forest | 0.03 | 0.07 | 0.02 | 26 | **0.23** | 0.07 | **32.8** |
| LSTM autoencoder | **0.27** | **0.21** | 0.36 | 121 | **0.22** | 0.51 | **30.9** |

*Precision* is the share of alarms that were real. *Recall* is the share of incidents caught. *F1* combines
them, from 0 to 1. The *NAB score* runs from 0 (never alarms) to 100 (perfect), on NAB's standard profile.

- **Strict pager scoring is the stable result.**
  - Every detector beats luck.
  - The rolling z-score, Random Cut Forest and the LSTM can't be told apart: every bootstrap interval for
    their differences crosses zero, and the same holds with the other warm-up setting.
  - Why the simple rule catches up: it *chatters*, firing many short bursts near anything unusual, and a
    cooldown turns that chatter into one page.
- **NAB's official score, with the cooldown:**
  - The three learned detectors beat all 200 random runs (random best: 28.8).
  - The rolling z-score is at the edge of luck (7% of random runs score higher).
  - On raw alarms, without the cooldown, NAB's per-point charges punish every detector here; the LSTM scores
    −289. NAB-native detectors fire single spikes.
- **Event-level F1 is fragile.**
  - Only the LSTM beats luck.
  - Random Cut Forest's threshold, tuned on the tuning streams, barely fires on the test streams (0.03; 0.23 if
    tuned on the test streams themselves).
  - With an uncapped 15% warm-up, the same detector scored 0.24.
- **Against NAB's scoreboard:** tuned on the whole corpus as NAB does, and paged, our Random Cut Forest
  scores 36.3 (scoreboard: 51.7). Our rolling z-score scores 30.3, against 39.6 for the scoreboard's windowed
  Gaussian. The scoreboard entries used their own settings and post-processing; ours use defaults and one
  cooldown rule.

### Why luck does so well on this benchmark ([EDA notebook](notebooks/eda.ipynb))

- **The windows are wide.** They cover about 11% of every stream, so random alarms catch about a fifth of
  incidents.
- **Most incidents are the most extreme point in their stream.** In 43 of 52 streams, the maximum, the
  minimum or the biggest jump falls inside a window, against about 30% by chance. The hard part is staying
  quiet through ordinary noise.
- **Some labels look wrong.** Some windows contain nothing visible, and some obvious dips have no label.
- **There is no end-of-stream bias.** Incidents are spread through the streams.

## Explore

- **[Walkthrough notebook](notebooks/walkthrough.ipynb):** one machine-failure stream from raw readings to
  pages, then the whole benchmark.
- **[EDA notebook](notebooks/eda.ipynb):** the labels, the chance band, results by category, NAB's score,
  and the sensitivity check.
- **[blog.md](blog.md):** the story behind the project.
- **[infra/](infra/):** a CloudFormation stack that runs the rolling z-score with the page cooldown on a live
  Kinesis stream, with a cost estimate ([COSTS.md](COSTS.md)).

![One stream, end to end](reports/figures/detector_trace.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # rrcf needs setuptools<81, pinned here
pytest -q                                    # offline tests on synthetic streams
PYTHONPATH=src python -m streamanomaly download
PYTHONPATH=src python -m streamanomaly run --detectors random rolling_z iforest rcf   # ~12 min (RCF)
pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=src python -m streamanomaly run --detectors lstm_ae   # ~1 min on CPU
```

Notebooks: `PYTHONPATH=src python notebooks/build_eda.py`, then
`PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb`. Do the same for
`build_walkthrough.py` / `walkthrough.ipynb`; the EDA notebook writes the random band the walkthrough reads.

## Project layout

```
src/streamanomaly/
  data.py        NAB registry + downloader (pinned commit, two mirrors), NAB's warm-up rule
  detectors.py   random, rolling z-score, Isolation Forest, Random Cut Forest (rrcf), LSTM autoencoder
  evaluate.py    normalization, alarms, pages, event-level / strict / point-adjusted scoring, threshold tuning
  nab_score.py   NAB's official scorer, ported from nab/sweeper.py and nab/runner.py
  split.py       tune/test split by stream, stratified by category
  scores.py      score cache (data/scores)
  eda.py         window coverage, one-liner test, random chance band, paired bootstrap
  plots.py       figures (reports/figures)
  aws/           the live pager: Lambda handler (pure Python) and replay/verify tools
infra/           CloudFormation: stream + detector + pager, and a budget guard
deploy/          deploy / replay / teardown scripts
notebooks/       build_*.py scripts and the executed notebooks
reports/results/ benchmark.json, random_band.csv, sensitivity_uncapped_warmup.json
tests/           causality, counting, pager, NAB scorer, Lambda parity and split tests
```

## Data and license

NAB is © Numenta and MIT-licensed (Lavin & Ahmad, 2015; Ahmad et al., 2017). The data is downloaded at
runtime from a pinned commit and not redistributed here. `nab_score.py` is a port of NAB's MIT-licensed
scorer. Code: MIT. Prior work and critiques are listed in [PRIOR_ART.md](PRIOR_ART.md).

## Background

This revisits a 2022 AWS certification lab. That lab streamed synthetic data through Kinesis's built-in
Random Cut Forest and stopped at "it produced anomaly scores". This time the same algorithm is checked
against labelled incidents. Kinesis Data Analytics for SQL, which the lab used, was retired in January 2026.
The `infra/` stack replays a NAB stream through Kinesis Data Streams and Lambda instead.
