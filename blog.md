# I tested five anomaly detectors against a coin flip

*Two of them beat it. Then I scored them the way an on-call engineer would actually experience them, and a
one-line rule caught up.*

In 2022, studying for an AWS machine-learning certification, I built a small lab. A Python script pushed
fake sensor readings into Amazon Kinesis, and a SQL query ran Kinesis's built-in `RANDOM_CUT_FOREST`
function over the stream. Out came a column of anomaly scores. I took screenshots, ticked the card off, and
moved on.

What I never found out was whether those scores were any good. Nothing in the lab said which readings were
*actually* anomalous, so there was nothing to check against. This project goes back and does the check, on
real data where people marked the real incidents, with the algorithm from that lab and four others. Code,
results and two executed notebooks: [github.com/godot107/stream-anomaly](https://github.com/godot107/stream-anomaly).

## The setup

The [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) (NAB) is a standard test set: 58 streams of
real and synthetic data, including AWS server metrics, ad-exchange prices, a failing industrial machine,
highway traffic and Twitter mention counts. Each incident has a labelled moment and a **window** around it,
and an alarm anywhere in the window counts as catching it.

I compared five detectors:

- **A rolling z-score:** "how many standard deviations is this reading from the last day's average?" It
  takes one line of pandas.
- **Isolation Forest:** strange patterns can be singled out with fewer random cuts than normal ones.
- **Random Cut Forest:** the same idea, but the forest keeps updating as data streams in. It is the
  algorithm from my 2022 lab, and the one in Kinesis and SageMaker.
- **An LSTM autoencoder:** a small neural network learns to compress and rebuild normal patterns. When it
  rebuilds a pattern badly, the pattern is strange.
- **A random detector:** pure noise. This is the one that matters most.

The ground rules were strict, because anomaly detection is easy to fool yourself with:

- **No detector may see the future.** The score at 3:05 pm uses data up to 3:05 pm only. A test changes
  future values and checks that past scores don't move.
- **Detectors learn only from a warm-up period**, the first 15% of each stream, which is never scored.
- **Thresholds are chosen on one third of the streams and reported on the other two thirds.** Tuning on the
  streams you report on is a common shortcut that flatters every result.

## Surprise one: two detectors were no better than random

On the first run, scoring each incident as caught or missed and each burst of false alarms as one false
alarm, the rolling z-score scored an F1 of 0.11. So did Isolation Forest. The random detector scored 0.10.

The reason is the windows. NAB sizes them so they add up to about 10% of each stream, split across its
incidents. A typical window is about 240 readings long, nearly a day of 5-minute data. A detector that
alarms on just 1 reading in 400, completely at random, still has roughly a coin-flip chance of landing at
least one alarm in a 300-reading window.

So one random run is not a fair yardstick; it might be lucky or unlucky. I reran the random detector with 200
different seeds, each tuned and tested exactly like a real detector, and asked whether the real detectors
beat **all** of them.

![Chance band](https://raw.githubusercontent.com/godot107/stream-anomaly/main/reports/figures/chance_band.png)

In the left panel, the grey bars are the 200 random runs. The rolling z-score and Isolation Forest sit at
the median of luck. Random Cut Forest (0.24) and the LSTM autoencoder (0.25) clear the best random run
(0.17) comfortably. So the algorithm from my 2022 lab was, in fact, doing something real. Good.

## Surprise two: the score papers report can't see any of this

Many anomaly-detection papers report **point-adjusted F1**. Under it, if any single point in a window is
flagged, the whole window counts as detected, point by point. Researchers have warned for a few years that
this lets random guessing look good (Kim et al., 2022).

The right panel shows how bad it is on NAB. Across 200 seeds, the random detector scores anywhere from 0.04
to 0.78. Every real detector, including the two that genuinely beat luck, sits inside that range. If I had
only reported point-adjusted F1, I would have had no way to tell the useful detectors from noise. With one
unlucky seed, the coin flip would even have "won".

## Surprise three: scored like a pager, the simple rule catches up

Event-level scoring still isn't how anomaly alerts are lived with. On call, two things matter:

- **Was I warned *before* the incident?** An alarm after the fact is not much use.
- **How often did my phone go off for nothing?** And when the system alarms continuously for an hour, I
  don't get sixty pages. A sensible pager sends one and then stays quiet for a while.

So I added a strict mode. An incident only counts as caught if a page arrived between the start of its
window and the labelled moment. After a page, the pager stays quiet for a day, then pages again if the alarm
is still on.

My first version of that rule was wrong in an instructive way. Instead of a cooldown, I merged alarm bursts
that were close together. The random detector promptly scored **0.98**. At a low enough threshold, its
alarms covered the whole stream and merged into one giant burst. That burst overlapped every window, so it
"caught" every incident and never counted as a false alarm. A scoring rule that rewards an always-on alarm
is broken. The cooldown version fixes it, because an always-on alarm now sends a page every day, and every
page outside an incident counts against it. There is a test for exactly that case now.

With the corrected strict scoring (middle panel):

| Detector | Event-level F1 | Strict (pager) F1 |
|---|---|---|
| Random, best of 200 seeds | 0.17 | 0.12 |
| Rolling z-score | 0.11 | **0.20** |
| Isolation Forest | 0.11 | 0.13 |
| Random Cut Forest | 0.24 | **0.21** |
| LSTM autoencoder | 0.25 | **0.19** |

The one-line rule jumped from the middle of the random pack to a tie with the forest and the neural
network. To check that this isn't noise, I resampled the 39 test streams 2,000 times and recomputed each
difference. Under strict scoring, every gap between those three straddles zero; the data can't tell them
apart. Under event-level scoring, the same test says the learned detectors really are better.

Why the change? The rolling z-score **chatters**. Near anything unusual it fires many short, separate bursts
of alarms, and event-level scoring counts every burst outside a window as a false alarm. A one-day cooldown
collapses that chatter into a single page. Much of what made the learned detectors look better was simply
that they raise fewer duplicate alarms, and a cooldown rule gives the simple detector that for free.

## One stream, up close

The walkthrough notebook follows one stream end to end: a temperature sensor on a large industrial machine
that eventually failed.

![One stream](https://raw.githubusercontent.com/godot107/stream-anomaly/main/reports/figures/detector_trace.png)

It shows the problems in miniature:

- **Random "catches" all three scored incidents, by paging 62 times**, 56 of them false.
- **The rolling z-score clearly reacts to the December crash**, but one threshold has to serve all 58
  streams, and a jump that is huge here is ordinary noise elsewhere. So it never pages.
- **The LSTM gives early warning of two of the three incidents** at the cost of six false pages. At least
  one of those false pages is on a dip that looks real but has no label.

## What the benchmark itself taught me

Looking at the data before trusting any score turned up three more things:

- **Most incidents are the most extreme point in their stream.** In 43 of 52 streams, the highest value, the
  lowest value or the biggest jump falls inside a labelled window, against about 30% by chance. Finding the
  incident is not the hard part; staying quiet through ordinary noise is. This echoes Wu & Keogh's (2021)
  argument that many benchmark anomalies are trivial.
- **Some labels look wrong.** A few windows contain nothing visible, and some obvious dips are unlabelled.
  That puts a ceiling on every detector's score, which is part of why all the numbers here are low.
- **Incidents are not bunched at the end of streams.** Some benchmarks have that bias, which lets a
  detector win by alarming late. NAB doesn't.

## What I'd tell a team choosing an anomaly detector

1. **Score against a random detector, over many seeds.** If you can't say how often luck would match your
   number, you don't know what the number means.
2. **Don't accept point-adjusted F1 on its own.** On this benchmark it ranks a coin flip alongside
   everything else.
3. **Score with the rule your on-call team will actually live with:** early warnings, deduplicated pages. The
   ranking of detectors changed when the scoring did.
4. **Try the simple baseline with a cooldown first.** Here it matched a streaming forest and a neural
   network. It costs nothing to run and anyone can explain it.

**Limits, plainly:**
- This is one benchmark with 81 test incidents.
- Each detector used one threshold for all streams; per-stream thresholds would help every detector, and
  probably the simple one most.
- The detectors used default settings.
- Next steps: NAB's own scoring function, so the numbers can be compared with published results, and
  replaying a stream through a current AWS streaming service. The Kinesis SQL feature from my 2022 lab was
  retired in January 2026; AWS now points to Managed Service for Apache Flink.

*References:*
- Lavin & Ahmad (2015), the Numenta Anomaly Benchmark.
- Guha et al. (2016), Robust Random Cut Forest.
- Liu, Ting & Zhou (2008), Isolation Forest.
- Malhotra et al. (2016), LSTM encoder-decoder anomaly detection.
- Wu & Keogh (2021), "Current Time Series Anomaly Detection Benchmarks are Flawed".
- Kim et al. (2022), "Towards a Rigorous Evaluation of Time-series Anomaly Detection".
