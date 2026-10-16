#!/usr/bin/env bash
# Code bucket, Lambda zip, then the app stack (Kinesis, Lambda, DynamoDB, SNS). Safe to re-run.
# Optional: PAGE_EMAIL=you@example.com sends each page by email (confirm the SNS subscription first).
# Costs ~$0.015/hour while deployed (one shard): tear down with deploy/down.sh when done. See COSTS.md.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
require_iam_user

# shellcheck disable=SC2046
aws cloudformation deploy --stack-name "$ARTIFACTS_STACK" --template-file "$ROOT/infra/artifacts.yaml" \
  --no-fail-on-empty-changeset --tags $(tags app)
BUCKET=$(out "$ARTIFACTS_STACK" BucketName)

# The Lambda is one pure-Python file; a fixed mtime keeps the zip (and its hash) reproducible.
BUILD="$ROOT/build/lambda"
rm -rf "$BUILD" && mkdir -p "$BUILD"
cp "$ROOT/src/streamanomaly/aws/handler.py" "$BUILD/"
(cd "$BUILD" && touch -t 202001010000 handler.py && zip -qX ../lambda.zip handler.py)
HASH=$(sha256sum "$ROOT/build/lambda.zip" | cut -c1-12)
CODE_KEY="code/lambda-$HASH.zip"
aws s3 cp "$ROOT/build/lambda.zip" "s3://$BUCKET/$CODE_KEY" --only-show-errors

THRESHOLD=$("$PY" -c "
import json; print(json.load(open('$ROOT/reports/results/benchmark.json'))['detectors']['rolling_z']['strict_threshold'])")

# shellcheck disable=SC2046
aws cloudformation deploy --stack-name "$APP_STACK" --template-file "$ROOT/infra/app.yaml" \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset --tags $(tags app) \
  --parameter-overrides CodeBucket="$BUCKET" CodeKey="$CODE_KEY" Threshold="$THRESHOLD" \
    AlertEmail="${PAGE_EMAIL:-}"

echo
echo "Stream:  $(out "$APP_STACK" StreamName)   threshold $THRESHOLD"
echo "Replay:  PYTHONPATH=src .venv/bin/python -m streamanomaly.aws.cli replay"
echo "Verify:  PYTHONPATH=src .venv/bin/python -m streamanomaly.aws.cli verify"
echo "Down:    deploy/down.sh   (the stream costs ~\$0.36/day while it exists)"
