# Prior art

A starting list to fill in before building past the scaffold. NAB is a GitHub benchmark, not a Kaggle dataset,
so tools/prior_art_scan.py does not apply. Survey papers and the NAB scoreboard instead.

## The benchmark and its critics

- **Lavin & Ahmad (2015), "Evaluating Real-time Anomaly Detection Algorithms — the Numenta Anomaly
  Benchmark".** Defines the windows, the probation period and NAB's own score, which rewards early detection
  and uses one threshold tuned per profile across the whole corpus.
- **Ahmad et al. (2017), "Unsupervised real-time anomaly detection for streaming data".** NAB's main paper.
  - The scoreboard in NAB's README (v1.0) lists: Random Cut Forest 51.7, windowed Gaussian 39.6, Random 11.0
    (seed range 7.95-16.83) and Null 0, on the standard profile.
  - Those thresholds are tuned on the whole corpus, and the probation period is capped at 750 rows.
- **Wu & Keogh (2021), "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the
  Illusion of Progress".** Many benchmark anomalies are "trivial" (solvable with one line of code), some labels
  are wrong, and anomalies cluster near the end of series (run-to-failure bias). NAB is one of the benchmarks
  they examine.
- **Kim et al. (2022, AAAI), "Towards a Rigorous Evaluation of Time-series Anomaly Detection".** Point-adjusted
  F1 lets a random detector score high, so they propose reporting alongside a random baseline. This project
  does that.

## Detectors

- **Guha et al. (2016), "Robust Random Cut Forest Based Anomaly Detection on Streams"**: the algorithm behind
  Kinesis RANDOM_CUT_FOREST and SageMaker RCF. Implemented here with rrcf (Bartos et al., JOSS 2019).
- **Liu, Ting & Zhou (2008), "Isolation Forest".**
- **Malhotra et al. (2016), "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection"**: the
  reconstruction-error idea behind the planned LSTM autoencoder.

## Consensus vs our angle

- **Consensus:** report NAB score or point-adjusted F1 with one threshold, and compare deep models with each
  other.
- **Our angle:**
  - Event-level precision, recall and delay, with the threshold tuned on held-out files.
  - Random and rolling-z floors in every table.
  - Point-adjusted and leaky-threshold numbers shown only as contrasts.
  - #19's RCF run against labels, which is the comparison the 2022 lab could not make.

TODO: check these references and look up more on textbook-kb (search "anomaly detection", "isolation forest",
"novelty detection").
