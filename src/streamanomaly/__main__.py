"""CLI.

python -m streamanomaly download
python -m streamanomaly run [--detectors rolling_z iforest rcf random] [--limit N]

Scores are cached per (detector, file) in data/scores (scores.py), so RCF runs once.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one BLAS thread per worker
    os.environ.setdefault(_v, "1")

from . import data
from .data import ROOT
from .detectors import DETECTORS
from . import nab_score
from .evaluate import evaluate, normalize, tune_threshold
from .scores import scores_for
from .split import split_files

RESULTS_DIR = ROOT / "reports" / "results"


def _score_job(args):
    det_name, series_name = args
    scores_for(DETECTORS[det_name](), data.load_series(series_name))


def run(detector_names: list[str], limit: int | None) -> dict:
    names = data.series_names()
    tune_names, test_names = split_files(names)
    if limit:  # smoke runs: keep the first N of each side
        tune_names, test_names = tune_names[:limit], test_names[:limit]
    series = {n: data.load_series(n) for n in tune_names + test_names}
    tune = [series[n] for n in tune_names]
    test = [series[n] for n in test_names]

    results = {}
    for name in detector_names:
        det = DETECTORS[name]()
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:  # fills the score cache
            list(pool.map(_score_job, [(name, n) for n in series]))
        norms = {n: normalize(scores_for(det, s), s.probation) for n, s in series.items()}
        th, tune_metrics = tune_threshold(tune, norms)
        leaky_th, leaky_metrics = tune_threshold(test, norms)  # contrast: threshold chosen on the test files
        strict_th, _ = tune_threshold(tune, norms, strict=True)
        by_category = {}
        for s in test:
            by_category.setdefault(s.category, []).append(s)
        results[name] = {
            "threshold": th,
            "tune": tune_metrics,
            "test": evaluate(test, norms, th),
            "leaky_threshold": leaky_th,
            "test_leaky": leaky_metrics,
            "strict_threshold": strict_th,
            "test_strict": evaluate(test, norms, strict_th, strict=True),
            "test_by_category": {cat: evaluate(group, norms, th) for cat, group in sorted(by_category.items())},
            "test_strict_by_category": {cat: evaluate(group, norms, strict_th, strict=True)
                                        for cat, group in sorted(by_category.items())},
            "nab": {},
            "seconds": round(time.time() - t0, 1),
        }
        everything = tune + test
        for profile in nab_score.PROFILES:
            for paged in (False, True):
                nab_th, nab_tune = nab_score.tune(tune, norms, profile, paged)
                corpus_th, corpus = nab_score.tune(everything, norms, profile, paged)  # NAB's own practice
                results[name]["nab"][profile + ("_paged" if paged else "")] = {
                    "threshold": nab_th, "tune": nab_tune,
                    "test": nab_score.corpus_score(test, norms, nab_th, profile, paged),
                    "corpus_tuned_threshold": corpus_th, "corpus_tuned": corpus,
                }
        r = results[name]["test"]
        print(f"{name:10s} test F1 {r['f1']:.3f}  P {r['precision']:.3f}  R {r['recall']:.3f}  "
              f"false alarms {r['false_alarms']:4d}  point-adjusted F1 {r['point_adjusted_f1']:.3f}  "
              f"| leaky F1 {leaky_metrics['f1']:.3f} | strict F1 {results[name]['test_strict']['f1']:.3f} "
              f"| NAB std test {results[name]['nab']['standard']['test']:.1f} "
              f"(paged {results[name]['nab']['standard_paged']['test']:.1f}) corpus-tuned "
              f"{results[name]['nab']['standard']['corpus_tuned']:.1f} "
              f"(paged {results[name]['nab']['standard_paged']['corpus_tuned']:.1f})")

    if limit:  # smoke runs never overwrite the real results
        return {"detectors": results}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "benchmark.json"
    previous = json.loads(path.read_text())["detectors"] if path.exists() else {}
    out = {"tune_files": tune_names, "test_files": test_names, "detectors": {**previous, **results}}
    path.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(prog="streamanomaly")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    r = sub.add_parser("run")
    r.add_argument("--detectors", nargs="+", default=["random", "rolling_z", "iforest", "rcf"],
                   choices=sorted(DETECTORS))
    r.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    if args.cmd == "download":
        print(f"{len(data.download_all())} series in {data.DATA_DIR}")
    else:
        run(args.detectors, args.limit)


if __name__ == "__main__":
    main()
