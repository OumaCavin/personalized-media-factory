# Module 3 homework answers

**Course:** Production AI Agents for Generative Media (DataTalks.Club and Nebius)
**Module:** 3, Batch Media Generation at Scale
**Homework deadline:** 22 December 2026, 02:59 (account timezone)
**Capstone:** attempt 1 on 16 January 2027, attempt 2 on 30 January 2027
**Mode:** practice. The answers are saved as they are given and are not scored.

## Which questions are being answered

Ten questions about one run of this project. Every answer is written by
`mediagen factory summary` out of the files the run itself produced, and
the table of the answers is
[homework-3-answers.generated.md](homework-3-answers.generated.md).

| # | Question | Options in the form | Where the answer comes from |
| --- | --- | --- | --- |
| 1 | Predicted and actual wall time, in minutes | free text | the prediction of the plan and the clock of the event logs |
| 2 | How many Jobs ran in parallel at peak | 10, 5-9, fewer than 5 | the event logs: the busiest moment of the run |
| 3 | Total cost of the run, in USD | free text | the billable seconds of the event logs, at the published rate |
| 4 | Cost per accepted asset, in USD | free text | the total cost over the assets the judge accepted |
| 5 | What spot saved against on-demand, in USD | free text | the same billable seconds at both rates |
| 6 | Items done before the kill that were made again | free text | the attempt numbers in the event logs |
| 7 | Which 3.3 setting gave the lowest cost per accepted asset | one record per Job, several records per model load, all records in one Job, other | the cost of each shape of the run, from the plan |
| 8 | p50 and p95 generation time per image, in seconds | free text | the illustration events of the event logs |
| 9 | Judge pass rate, in percent | free text | the verdicts of the run |
| 10 | Median generation time in Homework 1 and now | free text | the metrics file of the Module 1 run and the event logs |

## The run has not been made yet

The machinery is here and it is tested, but the run itself is not. This
project has no serverless GPU account: the homework wants ten preemptible
VMs, ten disks and the matching allocations in one region, and a new
account starts with two. The GPU this project has is the KENET CHUI
cluster, with one NVIDIA L40S per job and a queue that waited four hours
and thirty-nine minutes for one run and forty-four hours and forty-five
minutes for another.

So the run of this module is made on the cluster, and it is made by hand,
from the login node, because that is where the weights are fetched and
where the judge can reach the language model. The walkthrough is
[module-3-walkthrough.md](module-3-walkthrough.md), and it is five
commands.

What is in the repository now is the part that does not need a GPU: the
plan, the progress log, the limits, the judge, the summary and the tests
that check the resume proof.

## How this project runs the homework

The homework has a shape of its own, and this project runs the same shape
on different hardware and with different records. The differences are
named here, because an answer that does not say what it was measured on is
not an answer.

| Part | The homework | This project |
| --- | --- | --- |
| Records | 200 rows of `kids.csv` (id, name, age, wishlist) | 10 rows of `data/origins.csv` (id, origin, county, altitude, varietal, process, tasting notes, scene). The factory is built around records, not around one idea, so a CSV of records is all it needs |
| Jobs | 10 preemptible Jobs in parallel | a Slurm job array: one shard per element, 5 shards over 10 records by default |
| The GPU | spot GPUs on Nebius | one NVIDIA L40S per job on the `gpulong` partition of the KENET CHUI cluster, 2 cards per node |
| Assets per record | card text, image and voice, video for a 10 record sample | illustration for every record, clip for a 10 record sample picked with the fixed seed 42 |
| Models | Sana, Kokoro-82M and Wan2.2-I2V-A14B | Sana for the illustration and Wan2.2-TI2V-5B for the clip, the two models of Module 1 |
| The cost | what Nebius bills | what Nebius would bill: the published rates of the comparable GPU applied to the seconds the job really ran. A cluster does not bill |
| The kill | `nebius ai job cancel` on one Job | `scancel` on one array element, or the wall clock of the job |
| The judge | the rubric of lesson 2.5 | the judge of Module 2, with this project's own brief |

Two of those rows are worth more than the rest.

**The records.** The factory never looks at what a record means. It reads
a CSV, splits the rows over shards, and makes one asset per row, so the
records of the course and the records of this project are the same kind of
thing with different columns. The course's `kids.csv` has a name, an age
and a wishlist; this project's `origins.csv` has a county, an altitude and
tasting notes. The prompt is built from the row either way.

**The cost.** A cluster does not bill, so every dollar figure in the
summary of this module is an estimate: the seconds are the measurement,
and the price is the published rate of the card the job ran on, read from
the price snapshot of 2026-11-23. The L40S is $1.35 per hour on demand and
$0.65 per hour preemptible, and the L40S preemptible price is a flat rate
that is not a moving spot price. The difference between the two is what
the preemptible price saved, which is the answer to Q5.

## The summary of the run

The homework asks for a `summary.json` with the records, the jobs, the
completed ones, the dead-lettered ones, the total cost, the cost of one
accepted asset, what spot saved against on-demand, the p50 and the p95 time
per asset, the judge pass rate and the resume proof. The summary of this
project holds all of those, and a few more:

| Field | What it holds |
| --- | --- |
| `records`, `jobs`, `completed`, `dead_lettered` | the shape of the run and what it finished |
| `peak_parallel_jobs` | how many shards were working at the same time, read off the log |
| `fixed_s`, `generation_s`, `gpu_seconds` | the seconds the jobs spent before they made anything, the seconds they spent making assets, and the two together |
| `total_cost_usd`, `cost_at_on_demand_usd`, `saved_vs_on_demand_usd` | the bill at both rates |
| `cost_per_accepted_asset_usd` | the bill over the assets the judge accepted |
| `image_p50_s`, `image_p95_s`, `p50_s`, `p95_s` | the times per image and per record, by the nearest rank |
| `judge_pass_rate` | the share of the judged assets that passed |
| `resume` | the records done before the interruption and the records made again after it |
| `stop_reason`, `breaches` | why the run stopped, if it did |
| `prediction` | what the plan said would happen, next to what happened |

Every number in it is read out of the run's own files: the plan says what
was intended, the event logs say what happened, and the verdicts say what
was good enough.

## The prediction comes before the run

The homework asks for the prediction before the launch, so that the
difference between the prediction and the run is a measurement. The
prediction is not a guess: it is the plan of the run, made with the
startup, the model loads and the per record times of the Module 1 run of
this project, which are read out of
[data/own_runs/chui_l40s_2026-12-02.json](../data/own_runs/chui_l40s_2026-12-02.json).

| Measurement | Seconds | Where it comes from |
| --- | --- | --- |
| Startup of the machine | 423 | the second run of Module 1, the cold one |
| Load of Sana | 58.237 | the same run |
| Load of the clip model | 171.537 | the same run |
| One illustration | 1.355 | the same run |
| One first frame | 0.177 | the same run |
| One clip | 186.781 | the same run |

The formula is the course's: every job pays its own startup and model
load, the assets inside a job run one after another, and there are no idle
gaps. The jobs run at the same time, so the wall clock of the run is the
slowest job and the bill is the sum of all of them.

## The limits of a run

Lesson 3.4 sets three limits, and this project checks all three of them
between records, because a record is the unit of work and a run that stops
in the middle of one throws away the work it did.

| Limit | How it is checked | Where |
| --- | --- | --- |
| `budget_usd` | the seconds the log says were spent, at the price of the GPU that spent them | `src/mediagen/factory/limits.py` |
| `timeout_s` | the clock of the job, from the moment it started | `src/mediagen/factory/limits.py` |
| `min_acceptance_rate` | the verdicts the judge has written so far | `src/mediagen/factory/limits.py` |

The acceptance rate is the limit that needs something from outside the
job. The compute nodes of this cluster have no route out to the internet,
so the judge cannot run there: it runs on the login node, writes its
verdicts next to the assets, and the worker reads them between records.
That is what makes the acceptance rate a limit of the run and not a report
about it afterwards.

A run that stops says why. The reason is written to the event log, read
back by the summary, and it is in the `stop_reason` of the summary.

## The proof of the resume

The homework asks how many items that were done before the kill were made
again after the resume, and the number has to be zero.

The proof is in the event log. Every event carries the attempt number of
the job that wrote it, so the records that were finished before the kill
carry attempt 1 and the records finished after the resume carry attempt 2.
A resumed shard asks the log what is already there before it makes
anything, and a record that is in the log and on disk is not made again.

Two things make it true rather than likely. The assets are written under a
name of their own and renamed into place, so a job that is killed in the
middle of a write leaves a half file that the resume does not mistake for a
finished one. And the check is a test: `tests/test_factory.py` writes a
run that was killed half way, resumes it, and asserts that nothing was
made twice, and it also writes a run where a record was made twice, so
the check is known to be able to fail.

## The answers of the homework

The answers are written by the run, and the file that carries them is
generated:

```bash
python -m mediagen factory summary --run-dir "$RUN_DIR" \
  --answers docs/homework-3-answers.generated.md
```

The file is not in the repository yet, because there is no run to generate
it from, and a number that was typed in by hand would be a number nobody
can check. The command above writes it, and the ten answers come with it.

What can be said now, from the numbers this project already measured, is
the prediction of the run. The plan of the default shape, five jobs over
the ten origins with every record animated, is this, and it is the number
the plan writes down before the launch:

| Quantity | Predicted | Where it comes from |
| --- | --- | --- |
| Wall clock of the run | 17.2 min | the slowest of the five jobs |
| Billable time | 1.4297 node hours | the five jobs together |
| Total cost | $0.9293 | at the preemptible rate of $0.65 per hour |
| The same time on demand | $1.9301 | at $1.35 per hour |
| What the preemptible rate saved | $1.0008 | the difference of the two |

The first half of Q1 is the first row of that table, and the other half is
the clock of the run.

**Q7 is decided by the cost model, and the answer is a number.** The
summary computes the cost of an accepted asset for every shape of the run,
and the cheapest one is the shape with the fewest jobs, because the startup
and the model loads are paid once per job:

| Shape | Records per job | Wall clock | Cost per accepted asset |
| --- | --- | --- | --- |
| All records in one Job | 10 | 42.3 min | $0.022895 |
| Several records per Job, two Jobs | 5 | 26.6 min | $0.028785 |
| Several records per Job, five Jobs | 2 | 17.2 min | $0.046465 |
| One record per Job, ten Jobs | 1 | 14.0 min | $0.075935 |

So the answer to Q7 is **all records in a Job share one model load**, and
the other half of the trade is the wall clock: the cheapest shape is the
longest one, and the parallelism is what keeps the run inside the timeout
of the job. That is the choice the homework leaves open, and this project
makes it with the numbers in the table above.

The remaining six answers need the run: the actual wall clock, the actual
cost, the cost per accepted asset, what the preemptible rate saved on it,
the peak number of jobs, the pass rate of the judge, and the median times
of the run next to the medians of Module 1.

## Learning in public

The homework asks for a short post about the run. The draft for Module 3
is in [learning-in-public.md](learning-in-public.md), and it is written
after the run, because every number in it comes from the run.

## Submission details

| Field | Value |
| --- | --- |
| Homework URL | <https://github.com/OumaCavin/personalized-media-factory> |
| The `summary.json` | the file the run writes, in the run directory of the cluster |
| Learning in public link | the post of the run, drafted in [learning-in-public.md](learning-in-public.md) |
| Time spent on lectures | _your number_ |
| Time spent on homework | _your number_ |

## What to run, and when

| Step | Command | Needs |
| --- | --- | --- |
| The plan and the prediction | `python -m mediagen factory plan` | nothing |
| The run | `sbatch --array=0-4 scripts/run_factory_chui.sh` | the cluster and a queue wait |
| The judge, while the run is going | `python -m mediagen factory judge --run-dir "$RUN_DIR" --watch` | an LLM key and the login node |
| The summary and the answers | `python -m mediagen factory summary --run-dir "$RUN_DIR"` | the run |
| The whole walkthrough | [module-3-walkthrough.md](module-3-walkthrough.md) | |

The homework is practice mode for this cohort, so the answers are not
scored, and the run is worth making anyway: the same run is the capstone
report, and the capstone is scored.

