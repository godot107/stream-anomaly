# TODO

Scaffold done (2026-10-16): download, four causal detectors, event-level scoring, file-level split, tests.

1. ~~EDA notebook~~ **done** (notebooks/eda.ipynb).
   - Windows cover 11% of the scored points, with a median width of 239.
   - A one-liner (max, min or jump) hits a window in 43 of 52 streams, against 30% by chance.
   - No run-to-failure bias.
   - Some labels look wrong (an empty AWS window, unlabelled traffic dips).
2. ~~Explain random parity~~ **done**.
   - Random detector over 200 seeds: event F1 0.02 to 0.15 (95% range), best 0.17.
   - rolling_z and iforest sit at the random median. RCF (0.24) beats all 200 seeds.
   - Point-adjusted F1 for random spans 0.04 to 0.78, so it separates nothing.
   - Possible follow-up: a per-file breakdown of where RCF's advantage comes from.
3. ~~LSTM autoencoder~~ **done**.
   - Trained only on the probation period (last 20% held out for early stopping), with a 32-step window.
   - Event F1 0.25, the same as RCF 0.24. The paired bootstrap over test streams gives a difference of +0.015,
     95% CI -0.08 to +0.13.
   - Both beat rolling_z and iforest; their CIs exclude 0.
   - Runs in about 50 s on 8 CPU processes.
4. ~~Stricter scoring~~ **done** (`strict=True`): early warning only (alarm between window start and label),
   plus a pager with a 288-step cooldown. Each page outside a window is one false alarm. Burst *merging* was
   tried first and dropped: always-on alarms merged into one run and scored 0.98.
   - Strict F1: random 0.10 (best of 200 seeds 0.12), rolling_z 0.20, iforest 0.13, rcf 0.21, lstm_ae 0.19.
   - rcf, lstm_ae and rolling_z are tied (bootstrap CIs cross 0); rcf beats iforest.
   - Still open: NAB's official sigmoid scorer, for comparability with published numbers.
5. ~~Per-category results~~ **done** (in the notebook). Too noisy to rank (4 to 21 test windows per
   category), and rankings flip between scoring rules.
   - On the no-anomaly streams, random raises 33 false pages, RCF 1, LSTM 12, rolling_z and iforest 0.
6. ~~Docs~~ **done**:
   - The README has been rewritten, answer first.
   - blog.md tells the story, including the burst-merging mistake.
   - `notebooks/walkthrough.ipynb` walks the machine-temperature stream end to end, then the benchmark.
   - The blog's images use absolute raw URLs (godot107/stream-anomaly, branch main), so they load on Medium
     only once the repo is pushed and public.
7. Optional cloud leg: replay one stream through a modern AWS path (#19's Kinesis Data Analytics *SQL* ended
   2026-01-27; AWS points to Managed Service for Apache Flink, so check its cost first). Tag per shared/TAGGING.md and set up a
   cloudburn scan.
8. Before going public, add NAB's citation and license (MIT at the pinned commit).
