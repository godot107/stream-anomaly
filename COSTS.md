# What the AWS stack costs

Region us-east-1. Rates were checked on 2026-10-16 against AWS pricing pages and third-party summaries (links
at the bottom). Re-check them in the [AWS Pricing Calculator](https://calculator.aws/) before a long-running
deployment.

## Bottom line

| Scenario | Estimated cost |
|---|---|
| **Demo session:** deploy, replay the default stream (4,032 readings), verify, tear down within ~2 hours | **about $0.03–0.05** |
| **Replay all 58 NAB streams** (365,558 readings, ~12 minutes at 500/s) in the same session | **under $0.10** |
| **Forgotten:** the stack left deployed and idle for a month | **about $11/month**, almost all of it the Kinesis shard |
| Budget stack (notifications only), code bucket after teardown | $0 (bucket: a few KB, expires in 30 days) |

The one thing that costs money while idle is the **provisioned Kinesis shard, billed per hour whether or not
data flows**. Everything else is pay-per-request and costs nothing at rest. `deploy/down.sh` removes it.

## Line by line

| Service | What it does here | Rate (us-east-1) | Demo session | All 58 streams | Idle month |
|---|---|---|---|---|---|
| Kinesis Data Streams, 1 provisioned shard | carries the readings | $0.015 per shard-hour | $0.03 (2 h) | +$0.003 (12 min) | **$10.95** (730 h) |
| Kinesis PUT payload units | 1 unit per reading (123-byte records, 25 KB units) | $0.014 per million | <$0.001 | $0.005 | $0 |
| Lambda (arm64, 256 MB) | the detector, ~0.08 s compute per 500 readings | $0.0000133334 per GB-s + $0.20 per million requests | <$0.001 | ~$0.001 | $0 |
| DynamoDB on-demand | per-stream state (≤17 KB during warm-up, ~2 KB after) and pages | ≤$1.25 per million write units, $0.25 per million read units | <$0.001 | ~$0.01 | $0 (KB of storage) |
| SNS email (optional) | one email per page | first 1,000 emails/month free, then $2 per 100,000 | $0 (1 page) | $0 (203 pages) | $0 |
| CloudWatch Logs | Lambda logs, 7-day retention | $0.50 per GB ingested | $0 | $0 | $0 |
| KMS, AWS-managed key `aws/kinesis` | stream encryption at rest | no key fee; $0.03 per 10,000 requests | <$0.001 | <$0.001 | <$0.01 |
| S3 code bucket | one ~2 KB zip | $0.023 per GB-month | $0 | $0 | $0 |
| AWS Budgets | $5/month alert on `project=stream-anomaly` | free without budget actions | $0 | $0 | $0 |

Lambda's polling of the Kinesis shard is not billed separately; only invocations and compute are. Usage this
small also falls inside the Lambda free tier where it applies.

## Design choices that keep it cheap

- **Provisioned, not on-demand, Kinesis.** On-demand mode charges per stream-hour plus per GB, so it costs
  more than one provisioned shard at this volume. One shard takes 1,000 records/s; the replay sends 500/s.
- **Default 24-hour retention.** Longer retention is billed per shard-hour on top.
- **Lambda on arm64 with 256 MB.** The detector is pure Python with no numpy, so the package is one file.
- **DynamoDB on-demand, no indexes, no point-in-time recovery.** A secondary index would multiply writes.
- **7-day log retention**, and an expiry rule on the code bucket.
- **A $5 budget** on the project tag. It alerts at 50% of actual spend and at 100% of forecast spend, so a
  forgotten shard is flagged within days. The tag key `project` is already an active cost allocation tag.

## Guardrails

- `deploy/deploy.sh` refuses to run as the root user, and prints the teardown command and the hourly cost.
- **CloudBurn** (`cloudburn scan infra`, also in CI) finds no high-severity issues. Its one medium finding,
  `CLDBRN-AWS-S3-2` (match storage class to access pattern), does not apply to one small zip that expires
  after 30 days.
- CloudBurn's template rules can't see a stack left running. The budget alert is the backstop for that.

## Sources

- [Amazon Kinesis Data Streams pricing](https://aws.amazon.com/kinesis/data-streams/pricing/): shard-hour and PUT
  payload unit rates; on-demand vs provisioned.
- [Trek10: on-demand vs provisioned Kinesis cost comparison](https://www.trek10.com/blog/amazon-kinesis-data-streams-on-demand-vs.-provisioned-billing-mode-cost-comparison)
- [AWS Budgets pricing](https://aws.amazon.com/aws-cost-management/aws-budgets/pricing): budgets without actions
  are free; action-enabled budgets beyond two cost $0.10/day.
- [CloudBurn: Amazon DynamoDB pricing](https://cloudburn.io/blog/amazon-dynamodb-pricing): on-demand rates
  and the secondary-index trap. Sources disagree on the post-November-2024 write price ($0.625 vs $1.25 per
  million); the higher one is used here.
- [AWS Lambda pricing](https://aws.amazon.com/lambda/pricing/), [Amazon SNS pricing](https://aws.amazon.com/sns/pricing/),
  [Amazon CloudWatch pricing](https://aws.amazon.com/cloudwatch/pricing/), [AWS KMS pricing](https://aws.amazon.com/kms/pricing/).
