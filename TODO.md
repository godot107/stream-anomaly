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
4. **Stricter scoring options:** an early-detection window (only the first half of the window counts), alarm
   suppression after an alarm fires, and NAB's official scorer for comparability with published numbers.
5. **Per-category results** (AWS CloudWatch vs Tweets vs Known cause) and a delay distribution plot.
6. A plain-language README with results, blog.md, and an executed `walkthrough.ipynb` that imports src/.
7. Optional cloud leg: replay one stream through a modern AWS path (#19's Kinesis Data Analytics *SQL* is
   being retired, so check the current replacement and its cost first). Tag per shared/TAGGING.md and set up a
   cloudburn scan.
8. Before going public, add NAB's citation and license (MIT at the pinned commit).
