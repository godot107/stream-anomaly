"""The Lambda's pure-Python pager must send exactly the pages the offline pipeline sends."""
import numpy as np
import pytest

from streamanomaly.aws.handler import new_state, step
from streamanomaly.detectors import RollingZ
from streamanomaly.evaluate import alarms, normalize, pages


def offline_pages(x, probation, threshold):
    norm = normalize(RollingZ().score(x, probation), probation)
    return np.flatnonzero(pages(alarms(norm, threshold, probation)))


def online_pages(x, probation, threshold, chunks=(500,)):
    state, out, i = new_state(probation), [], 0
    for size in chunks * (len(x) // min(chunks) + 1):  # replay in batches, like Kinesis
        for j in range(i, min(i + size, len(x))):
            if step(state, j, float(x[j]), threshold) is not None:
                out.append(j)
        i += size
        if i >= len(x):
            break
    return np.array(out, dtype=int)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lambda_matches_offline_pipeline(seed):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(size=4000)) + 50
    x[[1500, 2600, 2610, 3500]] += [40, -35, 30, 60]          # spikes, two of them inside one cooldown
    x[3000:3100] = x[2999]                                     # a flat line, then a jump (the floor case)
    x[3100] += 5
    for threshold in (3.0, 8.0):
        np.testing.assert_array_equal(online_pages(x, 600, threshold), offline_pages(x, 600, threshold))


def test_retried_batch_is_ignored():
    x = np.r_[np.zeros(700), 50.0, np.zeros(10)]
    state = new_state(600)
    sent = [i for i in range(len(x)) if step(state, i, float(x[i]), 3.0) is not None]
    assert sent == [700]
    assert all(step(state, i, float(x[i]), 3.0) is None for i in range(690, 711))  # replayed: no new pages
