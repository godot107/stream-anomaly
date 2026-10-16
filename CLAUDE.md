# stream-anomaly

Trello #97 (C91rJiF6, In Development). It redeems #19 (Anomaly Detection with AWS Kinesis,
Dec 2022), an MLS-cert lab that ran Kinesis's RANDOM_CUT_FOREST on a synthetic stream with no labels and no
scores. **Question: on labelled real-world streams, does a fancy detector beat a rolling z-score, and does
the usual way of scoring anomaly detectors tell the truth?**

Data: Numenta Anomaly Benchmark (NAB), 58 series and 116 labelled windows, pinned to commit `ea702d7`.
Cloud leg (built, not deployed): infra/ + deploy/, see COSTS.md. It is
downloaded at runtime into data/nab and never committed.

## Run

```bash
source .venv/bin/activate            # project venv: rrcf needs setuptools<81 (pkg_resources)
pip install -r requirements-dev.txt  # + requirements-torch.txt for the LSTM autoencoder
pytest -q                            # offline, synthetic series
PYTHONPATH=src python -m streamanomaly download
PYTHONPATH=src python -m streamanomaly run --detectors random rolling_z iforest   # ~10 s
PYTHONPATH=src python -m streamanomaly run --detectors rcf                        # ~12 min on 8 processes
PYTHONPATH=src python -m streamanomaly run --detectors lstm_ae                    # ~1 min, needs torch (CPU)
```

Results: `reports/results/benchmark.json`, merged per detector. Scores are cached in data/scores/<detector>/;
delete that folder after changing a detector.
`eda.paired_bootstrap` compares two detectors by resampling test STREAMS.

## Layout

- `data.py`: NAB registry and downloader (the single source of truth; mirrors are raw GitHub, then jsDelivr).
- `detectors.py`: causal detectors with `score(values, probation)`: random, rolling_z, iforest, rcf and
  lstm_ae.
- `scores.py`: the per-(detector, file) score cache.
- `nab_score.py`: NAB's official scorer (ported and validated). It reports test (tuned on tune streams) and
  corpus_tuned (NAB practice), raw and paged, for 3 profiles.
- `aws/handler.py`: the Lambda, pure Python. It must stay page-for-page equal to the offline pipeline
  (tests/test_aws_parity.py).
- `aws/cli.py`: replay / verify / reset against the deployed stack. It needs boto3 (requirements-aws.txt).
- `evaluate.py`: normalization, alarms, event-level counting, point-adjusted contrast, threshold tuning.
- `split.py`: tune/test split by FILE, stratified by category.
- `eda.py`: window coverage, the one-liner "trivial anomaly" test, and the 200-seed random chance band.
- `plots.py`: static figures in the reference dataviz palette (validated), saved to reports/figures.
- `notebooks/build_walkthrough.py` builds `walkthrough.ipynb`, which reads random_band.csv (written by eda), so run
  eda first.
- `notebooks/build_eda.py` builds `eda.ipynb`. Execute it with
  `PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb`.

## Key decisions

- **Causal only.** Score[t] uses values[0..t]. The probation period is NAB's rule: 15% of rows, capped at 750
  (nab/sweeper.py). It is the only data a detector may fit on, and it is never scored. (Until 2026-10-16 it was
  an uncapped 15%; see reports/results/sensitivity_uncapped_warmup.json.) A test checks causality by changing future values.
- **Scores are normalized per file** with a robust z-score against the probation period, so one global
  threshold works across files.
- **Thresholds are tuned on the tune files and reported on the test files.** `test_leaky` (threshold chosen on
  the test files, as NAB's single corpus-wide threshold does) is kept as the contrast.
- **Headline metric is event-level:** a window counts as caught by any alarm inside it, and each run of alarms
  outside every window is one false alarm. The delay is measured from the labelled instant, so a negative delay
  means the alarm came early. Point-adjusted F1 is reported only to show how much it inflates scores; the
  random detector is the yardstick.
- RCF is rrcf (pure Python, ~9 ms/point with 40 trees). Shingle size 8, tree size 256.
- **Strict mode** (`evaluate.count(strict=True)`) counts only an early warning (an alarm between window start
  and the labelled instant), and turns alarms into pages with a one-day cooldown; each page outside a window is
  one false alarm. Do NOT merge bursts instead: an always-on alarm then scores about 1.0.
- **A detector has skill only if it beats the random chance band** (200 seeds, each tuned and tested like a
  real detector), not one random draw.
- Seeds: detectors SEED=0; split SEED=0; rrcf seeds the global numpy RNG.
- Docs follow the general-audience rule: plain-language README/blog plus an executed walkthrough notebook.
  Blog images use absolute raw.githubusercontent URLs (for Medium).
