# TODO

Scaffold done (2026-10-16): download, four causal detectors, event-level scoring, file-level split, tests.

1. **EDA notebook first** (`notebooks/build_eda.py` → executed `eda.ipynb`): plot each category with its
   windows; window widths versus file length; how many anomalies a human could spot by eye (the Wu & Keogh
   "trivial" check); and where the probation period ends.
2. **Read the first run critically.** Preliminary numbers: random, rolling_z and iforest all score event F1 of
   about 0.10; RCF scores 0.24 (P 0.20, 96 false alarms, threshold 56). Random has the best point-adjusted F1 (0.69). Work out why. NAB windows are wide (10% of each file
   split across its anomalies), so one random alarm lands in a window easily. Measure that directly: the
   chance a random alarm falls in a window, by file.
3. **LSTM autoencoder** (requirements-torch.txt): train on probation windows and score by reconstruction error.
   It must pass the causality test.
4. **Stricter scoring options:** an early-detection window (only the first half of the window counts), alarm
   suppression after an alarm fires, and NAB's official scorer for comparability with published numbers.
5. **Per-category results** (AWS CloudWatch vs Tweets vs Known cause) and a delay distribution plot.
6. A plain-language README with results, blog.md, and an executed `walkthrough.ipynb` that imports src/.
7. Optional cloud leg: replay one stream through a modern AWS path (#19's Kinesis Data Analytics *SQL* is
   being retired, so check the current replacement and its cost first). Tag per shared/TAGGING.md and set up a
   cloudburn scan.
8. Before going public, add NAB's citation and license (MIT at the pinned commit).
