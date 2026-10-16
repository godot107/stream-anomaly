"""Lambda: the rolling z-score pager, live on a Kinesis stream. Pure Python (no numpy), so the package is
this one file.

It reproduces the offline pipeline step by step, so tests/test_aws_parity.py can check it page for page:
  detectors.RollingZ (288-step window, population std, flat-line floor)
  -> evaluate.normalize (robust z against the probation period's scores)
  -> evaluate.alarms (strictly over the threshold, never in probation)
  -> evaluate.pages (one page, then quiet for 288 steps).

Each Kinesis record is JSON: {"stream": name, "i": row index, "ts": timestamp, "value": float,
"probation": rows}. State per stream lives in DynamoDB (pk=stream, sk="state"); each page is an item
(sk="page#<i>") and, if a topic is configured, an SNS message. Records at or below the last processed index are
skipped, so a retried batch is harmless.
"""
from __future__ import annotations

import base64
import json
import os
import statistics

WINDOW = 288      # detectors.RollingZ default
COOLDOWN = 288    # evaluate.SUPPRESS
MAD_SCALE = 1.4826


def new_state(probation: int) -> dict:
    return {"last_i": -1, "window": [], "z_probation": [], "center": None, "scale": None,
            "last_page": -COOLDOWN, "probation": probation}


def _z(window: list[float], value: float) -> float:
    if len(window) < 2:
        return 0.0
    mean = statistics.fmean(window)
    sd = statistics.pstdev(window, mu=mean)
    return abs(value - mean) / max(sd, 1e-6 * (abs(mean) + 1))


def step(state: dict, i: int, value: float, threshold: float) -> float | None:
    """Advance one reading. Returns the normalized score if this reading sends a page, else None."""
    if i <= state["last_i"]:
        return None  # duplicate from a retried batch
    z = _z(state["window"], value)
    state["window"].append(value)
    if len(state["window"]) > WINDOW:
        state["window"].pop(0)
    state["last_i"] = i
    p = state["probation"]
    if i < p:
        state["z_probation"].append(z)
        if i == p - 1:  # probation over: freeze the normalization
            ref = state["z_probation"]
            center = statistics.median(ref)
            mad = statistics.median([abs(x - center) for x in ref]) * MAD_SCALE
            state["center"], state["scale"] = center, (mad if mad > 0 else (statistics.pstdev(ref) or 1.0))
            state["z_probation"] = []
        return None
    norm = (z - state["center"]) / state["scale"]
    if norm > threshold and i - state["last_page"] >= COOLDOWN:
        state["last_page"] = i
        return norm
    return None


# ---- AWS glue (boto3 is in the Lambda runtime; imported lazily so tests need no AWS) ----

def _records(event) -> list[dict]:
    return [json.loads(base64.b64decode(r["kinesis"]["data"])) for r in event["Records"]]


def lambda_handler(event, context):
    import boto3

    table = boto3.resource("dynamodb").Table(os.environ["TABLE_NAME"])
    topic = os.environ.get("TOPIC_ARN", "")
    sns = boto3.client("sns") if topic else None
    threshold = float(os.environ["THRESHOLD"])

    by_stream: dict[str, list[dict]] = {}
    for rec in _records(event):
        by_stream.setdefault(rec["stream"], []).append(rec)

    pages = 0
    for stream, recs in by_stream.items():
        item = table.get_item(Key={"pk": stream, "sk": "state"}).get("Item")
        state = json.loads(item["state"]) if item else new_state(int(recs[0]["probation"]))
        new_pages = []
        for rec in recs:
            score = step(state, int(rec["i"]), float(rec["value"]), threshold)
            if score is not None:
                new_pages.append((rec, score))
        with table.batch_writer() as batch:
            for rec, score in new_pages:
                batch.put_item(Item={"pk": stream, "sk": f"page#{int(rec['i']):07d}", "i": int(rec["i"]),
                                     "ts": rec["ts"], "value": str(rec["value"]), "score": f"{score:.3f}"})
            batch.put_item(Item={"pk": stream, "sk": "state", "state": json.dumps(state)})
        for rec, score in new_pages:
            if sns:
                sns.publish(TopicArn=topic, Subject=f"Anomaly page: {stream.split('/')[-1]}"[:100],
                            Message=f"{stream} at {rec['ts']}: value {rec['value']}, score {score:.1f} "
                                    f"(threshold {threshold}). Next page no sooner than {COOLDOWN} readings.")
        pages += len(new_pages)
    print(json.dumps({"records": sum(len(r) for r in by_stream.values()), "pages": pages}))
    return {"pages": pages}
