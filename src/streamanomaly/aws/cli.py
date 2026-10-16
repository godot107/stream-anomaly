"""Talk to the deployed stack (deploy/deploy.sh) from the workstation.

python -m streamanomaly.aws.cli replay [--stream NAME] [--rate N]   # send a NAB stream into Kinesis
python -m streamanomaly.aws.cli verify [--stream NAME]              # cloud pages == offline pages?
python -m streamanomaly.aws.cli reset  [--stream NAME]              # forget a stream's state and pages

Needs boto3 (requirements-aws.txt) and an `aws login` session as the IAM user, not root.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .. import data
from ..data import ROOT
from ..detectors import RollingZ
from ..evaluate import alarms, count, normalize, pages

STACK = "stream-anomaly-app"
DEFAULT_STREAM = "realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv"  # a test stream: 1 true page, 0 false
RATE = 500  # readings per second; one shard accepts 1,000/s, so this leaves headroom


def _outputs(cfn) -> dict:
    stack = cfn.describe_stacks(StackName=STACK)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}


def _threshold() -> float:
    return json.loads((ROOT / "reports" / "results" / "benchmark.json").read_text())[
        "detectors"]["rolling_z"]["strict_threshold"]


def replay(session, stream: str, rate: int) -> None:
    out = _outputs(session.client("cloudformation"))
    kinesis = session.client("kinesis")
    s = data.load_series(stream)
    records = [{"Data": json.dumps({"stream": stream, "i": i, "ts": str(t), "value": float(v),
                                    "probation": s.probation}).encode(),
                "PartitionKey": stream}
               for i, (t, v) in enumerate(zip(s.frame["timestamp"], s.values))]
    rate = min(rate, 900)
    sent, t0 = 0, time.time()
    for start in range(0, len(records), 500):
        batch = records[start:start + 500]
        resp = kinesis.put_records(StreamName=out["StreamName"], Records=batch)
        if resp["FailedRecordCount"]:
            # Resending only the failed records would put them behind later ones, and the Lambda drops
            # out-of-order readings as duplicates. Stop instead.
            raise SystemExit(f"Kinesis throttled {resp['FailedRecordCount']} records after {sent:,} were sent. "
                             f"Run `reset`, then replay with a lower --rate.")
        sent += len(batch)
        time.sleep(max(0.0, sent / rate - (time.time() - t0)))
    print(f"sent {sent:,} readings of {stream} to {out['StreamName']} in {time.time() - t0:.0f}s")


def verify(session, stream: str, wait_s: int = 300) -> bool:
    out = _outputs(session.client("cloudformation"))
    table = session.resource("dynamodb").Table(out["TableName"])
    s = data.load_series(stream)
    deadline = time.time() + wait_s
    while True:  # wait for the Lambda to reach the last reading
        item = table.get_item(Key={"pk": stream, "sk": "state"}).get("Item")
        last = json.loads(item["state"])["last_i"] if item else -1
        if last == len(s.frame) - 1 or time.time() > deadline:
            break
        print(f"  waiting: processed {last + 1:,} of {len(s.frame):,}")
        time.sleep(10)
    resp = table.query(KeyConditionExpression="pk = :p AND begins_with(sk, :s)",
                       ExpressionAttributeValues={":p": stream, ":s": "page#"})
    cloud = sorted(int(i["i"]) for i in resp["Items"])
    th = _threshold()
    norm = normalize(RollingZ().score(s.values, s.probation), s.probation)
    alarm = alarms(norm, th, s.probation)
    offline = np.flatnonzero(pages(alarm)).tolist()
    c = count(s, alarm, strict=True)
    ok = cloud == offline
    print(f"cloud pages:   {cloud}")
    print(f"offline pages: {offline}")
    print(f"{'MATCH' if ok else 'MISMATCH'}; offline scoring of these pages: {c.tp} of {c.tp + c.fn} incidents "
          f"caught early, {c.fp} false pages")
    return ok


def reset(session, stream: str) -> None:
    out = _outputs(session.client("cloudformation"))
    table = session.resource("dynamodb").Table(out["TableName"])
    items = table.query(KeyConditionExpression="pk = :p", ExpressionAttributeValues={":p": stream})["Items"]
    with table.batch_writer() as batch:
        for it in items:
            batch.delete_item(Key={"pk": it["pk"], "sk": it["sk"]})
    print(f"deleted {len(items)} items for {stream}")


def main() -> None:
    import boto3

    p = argparse.ArgumentParser(prog="streamanomaly.aws.cli")
    p.add_argument("cmd", choices=["replay", "verify", "reset"])
    p.add_argument("--stream", default=DEFAULT_STREAM)
    p.add_argument("--rate", type=int, default=RATE, help="readings per second (max 900)")
    args = p.parse_args()
    session = boto3.Session()
    arn = session.client("sts").get_caller_identity()["Arn"]
    if arn.endswith(":root"):
        raise SystemExit("Refusing to run as the root user: 'aws login' as WillieMaize.")
    if args.cmd == "replay":
        replay(session, args.stream, args.rate)
    elif args.cmd == "verify":
        raise SystemExit(0 if verify(session, args.stream) else 1)
    else:
        reset(session, args.stream)


if __name__ == "__main__":
    main()
