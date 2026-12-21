# Module 4: evaluation, observability and production

**Course:** Production AI Agents for Generative Media (DataTalks.Club and Nebius)
**Module:** 4, Evaluation, Observability and Production
**Homework:** none. Module 4 has no form; it is applied in the capstone.
**Capstone:** attempt 1 on 16 January 2027, attempt 2 on 30 January 2027

Module 3 was about making the batch. Module 4 is about deciding whether
the batch is good enough to ship: how often the judge accepts the assets,
where the time and the money went, and what has to be true before the
factory is let near a customer.

This document is the walkthrough of the four lessons, written for this
project. The numbers come from the run of 21 December 2026, which is in
the repository at
[data/own_runs/factory_2026-12-21](../data/own_runs/factory_2026-12-21),
and every one of them is produced by a command, so none of them is typed
in by hand.

## The five commands

```bash
mediagen factory traces --run-dir "$RUN_DIR"
mediagen factory slo --run-dir "$RUN_DIR" --check
mediagen factory secrets-scan --run-dir "$RUN_DIR"
mediagen factory evals --run-dir "$RUN_DIR"
mediagen factory publish --run-dir "$RUN_DIR" --target "s3://$BUCKET" --endpoint-url "https://storage.eu-north1.nebius.cloud"
```

Each of them writes its result into the run folder, and the run folder is
the evidence that a reviewer opens.

## 4.1 The golden set, the labels and the baseline

**The golden set is the course's own.** The three judge fixtures with
the three reference verdicts are human labels: a person looked at each
image and said whether it met the brief. They are kept as data in
[data/eval/golden_set.csv](../data/eval/golden_set.csv), and a test holds
them to the reference verdicts of the Module 2 runner, so they cannot be
quietly changed.

**The agreement of the judge with the labels is a measurement, and it is
only reported when the judge has run.** `mediagen factory evals --judge`
runs the judge on the golden set, five times per asset, with the
course's own brief, and writes the verdicts next to the labels. The
agreement is the share of the calls that match the label.

Today that number is not there, and the reason is written down rather
than papered over: the Token Factory balance behind the key is empty,
and the endpoint answers `402 credit_balance_exhausted`. The judge runs
from any OpenAI-compatible endpoint with a vision model, through
`MEDIAGEN_LLM_BASE_URL` and `MEDIAGEN_LLM_API_KEY`.

**The baseline of the run has two halves that do not need each other.**
The judge says whether an asset meets the brief. The checks say whether
the file is a whole picture of the right size rather than a truncated
write or a flat canvas. The checks are not a judge and are never counted
as one; they are what can be measured without a model, and a run whose
judge has not run still gets a baseline from them.

| Check | What it looks at |
| --- | --- |
| `png_header` | the size of the picture is the size the stage writes: 512 by 512 for the illustration, 832 by 480 for the frame |
| `complete` | the file ends with the end marker of a whole picture, so a write that was cut short is caught |
| `not_flat` | the file is larger than a flat canvas of that size, so an empty picture is caught |
| `full_bleed` | the delivered frame has no dark edge, which is the defect the Nyeri card had |

The bleed check belongs to the frame and not to the illustration: the
frame is what the roaster receives, and the padding of an illustration is
cut away by the crop that makes the frame. The illustration of the run
of 21 December is padded on both sides, and the frame of the same record
is not, which is the fix working.

## 4.2 Fine-tuning for a consistent style: not done, and why

The lesson is optional and it is the most expensive one in the module:
it trains a LoRA and generates the golden set with the base model and
with the tuned one, and it needs a GPU and a place to keep the result.

The style is already handled, and it is handled where it is cheapest. The
prompts are derived from the record, so a shared style suffix across all
ten records is the cheap half of consistency, and a fixed seed per
record makes a rerun the same picture. A LoRA would buy a stronger
consistency than a suffix does, and it would cost a training run and a
regression gate to keep.

The gate is the part that matters, and it is worth saying out loud: a
tuned model is only kept if it is better on the rubric, the prompt
adherence and the cost. This project cannot run that gate, because the
judge cannot run while the balance is empty, so a LoRA would be adopted
on faith. The decision recorded here is not to train one until the gate
can be run.

## 4.3 The traces and the three numbers

**A trace per record.** `mediagen factory traces` writes one trace per
record into `traces.jsonl`, and the fixed cost of the run into a trace
of its own, because the startup of a machine and the load of a model
belong to no record. Each trace carries the stages of the record, the
seconds of each stage, the cost of each stage, the verdict of the judge
and the attempt the record was made in.

**The three numbers come out of the traces**, so the traces and the
numbers cannot drift apart:

| Number | Definition | The run of 21 December |
| --- | --- | ---: |
| Success rate | the assets the judge accepted over the assets the run drew | 0.0 (the judge has not run) |
| p95 time per asset | the p95 of the time the worker spent on a record | 196.19 s |
| Cost per accepted asset | the whole bill over the assets the judge accepted | not measured, nothing was accepted |

Two more numbers come with them: the **fixed cost share**, which is 0.166
for this run, and the **rejected GPU share**, the share of the GPU time
that went on assets the judge sent back.

The bill of the traces is the bill of the run: $0.416752 against the
$0.4168 of the summary, to the last figure the two engines carry.

**The time per asset is the time of every stage of a record**: the
illustration, the frame cropped out of it and the clip, for a record that
was animated. The definition is written down because a number without a
definition cannot be argued with.

**A tracing server is optional.** The traces are a file of the run, and
they can be read without anything installed. With `--mlflow` they also go
into MLflow, one nested run per record under one run for the batch, so
the dashboard shows the batch and the records under it. The server is
read from `--tracking-uri`, and the default is a SQLite database next to
the run. The client is an optional extra:

```bash
pip install "mediagen[tracing]"
mediagen factory traces --run-dir "$RUN_DIR" --mlflow
```

## 4.4 The targets, the readiness review and the decision

**An SLO is three targets, and each of them needs a reason.** They are
in [data/slo.json](../data/slo.json), and a test holds that each one has
a bound and a reason, because a target with no reason behind it is a
guess and a guess that happens to pass is worse than no target at all.

| Target | Bound | Why |
| --- | --- | --- |
| Success rate | at least 0.8 | the judge is the only thing between the factory and the publisher |
| p95 time per asset | at most 240 s | the clip takes about 190 s on this card, so the bound leaves room for the illustration and the crop |
| Cost per accepted asset | at most $0.05 | at $0.65 per hour that is 277 s of GPU time per accepted asset |

**A target that cannot be shown fails.** That is the rule of the check,
and it is why the run of 21 December fails two of the three: the judge
has not run, so the success rate is zero and the cost of an accepted
asset cannot be computed. A missing number is not a pass and not a skip.

```bash
mediagen factory slo --run-dir "$RUN_DIR" --check
```

The check writes its table into `slo.md` and keeps whatever was written
underneath it, so the decision a person writes there survives a re-run.

**The secrets scan is part of the readiness evidence.** A run folder is
shared, and a key in it is a published key. The scan looks for the
shapes a credential takes and reports them by file, line and rule, with a
fingerprint instead of the value: a report that quotes the secret is a
second copy of the secret. The scan of the run of 21 December is clean
over 31 files.

**The readiness review** is in [readiness.md](readiness.md), and the
decision with it. The rule is the one of the course: go if the SLO
passes and no row is red, go with conditions if the SLO passes and every
red row has an owner and a date, and otherwise no-go.

The decision today is **no-go**, and the three things that turn it into a
go are named, dated and owned in the readiness review. The check did its
job before anything shipped, which is the point of running it.

## The media in object storage

The capstone scores media that is stored in object storage, and the
storage of the course is an S3-compatible endpoint: Nebius object
storage answers the same API as S3, with its own endpoint URL and its
own credentials.

```bash
mediagen factory publish --run-dir "$RUN_DIR" --target "s3://$BUCKET" --endpoint-url "https://storage.eu-north1.nebius.cloud"
```

**The key of an asset says the record and not the shard**, so the shape
of a run does not leak into the storage:

```text
runs/<run_id>/cards/<record_id>/<file>
```

The manifest is written next to the run and holds the key, the size and
the sha256 of every file. It is the evidence that the media is in the
storage, and it needs no key to read. The client is an optional extra:

```bash
pip install "mediagen[storage]"
```

The local backend has the same shape and needs no account, so the path
is tested on a laptop:

```bash
mediagen factory publish --run-dir "$RUN_DIR" --target ./bucket --backend local
```

## What is not measured yet

Two things are open, and both of them are the same thing: the judge has
not run against a real model.

| What | Why | What unblocks it |
| --- | --- | --- |
| The agreement of the judge with the labels | the Token Factory balance is empty and the endpoint answers `402 credit_balance_exhausted` | credit in the Token Factory balance, or any OpenAI-compatible endpoint with a vision model |
| The pass rate of the run and the cost of an accepted asset | the same | the same, and then `mediagen factory judge` and a re-run of the summary |

Neither is a defect in the code: the judge command is written and has
been run, and what it found was the balance and not a bug. Every other
number of this module is measured, and it is in the run folder.
