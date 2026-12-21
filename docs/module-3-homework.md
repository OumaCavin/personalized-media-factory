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

## The run

The machinery was built before the run, and the run was made on the KENET
CHUI cluster on 21 December 2026: the ten origins of this project split
over five jobs, one per shard, every job writing down what it finished
after every stage. One shard was killed half way through and submitted
again with the same run id, so the run has a resume in it. It is in the
repository, with its own README, at
[data/own_runs/factory_2026-12-21](../data/own_runs/factory_2026-12-21).
The run of 15 December 2026, which was never interrupted, is beside it at
[data/own_runs/factory_2026-12-15](../data/own_runs/factory_2026-12-15).

| | The run |
| --- | --- |
| Records / jobs | 10 / 5, two records each, and one replacement |
| Completed / dead-lettered | 10 / 0 |
| Jobs working at the same time at peak | 2 |
| Wall clock | 41.5 min, from the first job that started to the last that finished |
| Billable time | 2308.2 s, of which 383.1 s is startup and model loads |
| Total cost | $0.4168 at $0.65 per hour, $0.8656 on demand, $0.4488 saved |
| p50 / p95 per image | 1.41 s / 4.34 s |
| The interruption | shard 0, killed with `scancel` and submitted again as attempt 2 |
| Pictures saved before the kill / drawn again | 4 / **0** |
| Records finished before the kill / made again | 1 / 0 |

**The prediction was right about the work and wrong about the machine.**
The plan puts five jobs in parallel and predicts a wall clock of 17.2 min,
which is the wall clock of the slowest job. The run took 41.5 min, because
the cluster gave the elements of the array one at a time and the queue
between them, and the peak of the run was two jobs working at the same
time: the replacement of the killed shard started while another element
was still running. The billable time of the run, 2308 s, is close to what
the prediction said it would be, and the run cost $0.4168 against the
$0.9293 of the prediction. The difference is the part a job pays once per
job: the prediction used the cold startup of the Module 1 run (423 s) and
the clip model load of that run (171.5 s), and this run's jobs started in
1 to 4 s and loaded the clip model in 15.4 to 129.3 s. A prediction made
from one run's startup is a prediction about a cold filesystem cache, and
the cluster decides when the cache is cold.

**The kill, and what the replacement did with it.** Shard 0 was killed
with `scancel` while its second record was inside the clip model. Four
pictures were saved before the kill, and one record was finished. The
replacement came back as attempt 2, skipped both picture stages and the
clip that was already there, and made the one clip that was missing, so it
drew **no** picture that had been saved. That is the number the
submission form asks for, and it is in the run's own files rather than in
a test.

**What the run does not have.** No verdicts: the judge has not looked at
these assets, so the pass rate and the cost of an accepted asset are not
measured.

That is one command away, and the walkthrough has it: the judge of a
finished run is `mediagen factory judge` without the watcher, and the
summary that reads the verdicts afterwards is `mediagen factory summary`.
Both write into the run directory, and the repository copy of the run and
of the answers are regenerated from the run's own files, so the numbers in
[homework-3-answers.generated.md](homework-3-answers.generated.md) are the
run's and can be checked by anybody.

The assets of the run are in the repository: the ten illustrations are in
[the contact sheet of the run](../data/own_runs/factory_2026-12-21/assets/contact-sheet.png),
and one complete origin, with its illustration, its first frame and its
clip, is in [assets/o01](../data/own_runs/factory_2026-12-21/assets/o01).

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
| `resume` | the records done before the interruption, the records made again after it, and the same count in pictures: the pictures saved before the kill and the pictures drawn again |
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

The plan of the run of 21 December 2026 wrote this down before the launch,
and it is what the run was measured against:

| Quantity | Predicted | What the run did |
| --- | --- | --- |
| Wall clock of the run | 17.2 min | 41.5 min, because the jobs ran one at a time and the queue waited between them |
| Billable time | 5147 s (1.4297 node hours) | 2308.2 s |
| Total cost | $0.9293 | $0.4168 |
| The same time on demand | $1.9301 | $0.8656 |
| What the preemptible rate saved | $1.0008 | $0.4488 |

The billable time came out lower than the prediction because the startup of
a job is not a constant: the prediction used the cold startup of the Module
1 run, and these jobs started in 1 to 4 s. The bill of the run also carries
the price of the recovery, which the prediction does not have: the
replacement paid its startup and the load of the clip model again, because
a worker loads the model before it asks the disk what is already there.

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

**And the run of 21 December 2026 is the proof, not a test.** Shard 0 was
killed with `scancel` while its second record was inside the clip model.
Four pictures were saved before the kill and one record was finished. The
replacement came back as attempt 2 and its own log says what it did:

```text
events: ... (8 already there)
illustration: already on disk, skipping
first_frame: already on disk, skipping
clip model loaded in 28.878 s
clip o01 already done, skipping
clip o06 190.854 s
```

It skipped both picture stages, skipped the clip that was already there,
and made the one clip that was missing. So the summary counts:

| | |
| --- | ---: |
| Pictures saved before the kill | 4 |
| Pictures drawn again by the replacement | **0** |
| Records finished before the kill | 1 |
| Records made again after the resume | 0 |

The two counts are different on purpose. A record that was interrupted in
the middle of its clip is made again after the resume, and the picture
under that clip is not: the worker asks the disk before it draws, so a
picture that is already there is not drawn again, and the clip of an
interrupted record is made again. The submission form asks about the
pictures, and the answer is zero.

## The answers of the homework

The answers are written by the run, and the file that carries them is
generated:

```bash
python -m mediagen factory summary --run-dir "$RUN_DIR" --answers docs/homework-3-answers.generated.md
```

The file is in the repository, and it was generated from the run of 21
December 2026: [homework-3-answers.generated.md](homework-3-answers.generated.md).
A test regenerates it and holds the committed file to it, so a number in it
cannot drift away from the run it came from.

| # | Answer | Where it comes from |
| --- | --- | --- |
| 1 | **17.2 min predicted, 41.5 min actual** | the plan of the run against the span of the event logs |
| 2 | **2** (fewer than 5) | the busiest moment of the log: the replacement of the killed shard started while another element was still running |
| 3 | **$0.4168** | 2308.2 s of billable time at the preemptible rate of $0.65 per hour, the recovery included |
| 4 | not measured yet | the judge has not looked at these assets, so no asset is accepted and none is rejected |
| 5 | **$0.4488** | the same billable time at $1.35 per hour on demand, against $0.65 preemptible |
| 6 | **0**, out of 1 done before the interruption | the attempt numbers in the event logs: one record was finished before the kill and nothing was made again |
| 7 | **all records in a Job share one model load** | the cost of every shape of the run, below |
| 8 | **1.41, 4.34** | the p50 and the p95 of the ten illustrations, by the nearest rank |
| 9 | not judged yet | the judge has not looked at these assets |
| 10 | **1.355 s in Homework 1, 1.41 s now** | the median of the Module 1 run against the median of this run |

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

The two answers that are still empty are the two that need something the
run does not have yet: a verdict from the judge for Q4 and Q9. The judge
is one command on the login node, and the walkthrough has it.

The file is regenerated, not edited. After the judge has run:

```bash
python -m mediagen factory judge --run-dir "${RUN_DIR}"
python -m mediagen factory summary --run-dir "${RUN_DIR}" --answers docs/homework-3-answers.generated.md
```

and the two answers that were empty carry the pass rate and the cost of an
accepted asset of this run. The sixth answer is the one that needs a run
that was interrupted, and that is the capstone of 16 January 2027.

## The four answers of the submission form

The form of the course asks **four** questions, and they are four of the
ten above in the wording of the form. The answers are the same numbers,
read out of the same run, and the file that carries them is written by the
same command:

```bash
python -m mediagen factory summary --run-dir "${RUN_DIR}" --answers docs/homework-3-answers.generated.md --form-answers docs/homework-3-form-answers.generated.md
```

The file is in the repository:
[homework-3-form-answers.generated.md](homework-3-form-answers.generated.md),
and a test regenerates it and holds the committed file to it, so a number
in it cannot drift away from the run it came from.

| Form | Question | Answer | Where it comes from |
| --- | --- | --- | --- |
| 1 | How many minutes elapsed from the first Job submission to the end of your run? | **41.5** | the span of the event logs, from the first job that started to the last that finished |
| 2 | What was the highest number of Spot Jobs running at the same time? | **2** | the busiest moment of the log: the replacement of the killed shard started while another element was still running |
| 3 | What was the estimated cost of the illustration run, including recovery and reviews, in USD? | **$0.4168** | 2308.2 s of billable time at $0.65 per hour. The recovery Job is part of that figure: it paid its startup and the load of the clip model again, because a worker loads the model before it asks the disk what is already there. No review was paid for, because the judge has not looked at the assets |
| 4 | How many previously saved pictures did the replacement Job draw again? | **0** | the attempt numbers in the event logs: four pictures were saved before the kill and the replacement drew none of them again |

**The fourth answer is the count of the pictures the replacement Job drew
**again**, and it has to be zero: the replacement makes the pictures that
are missing and skips the ones that are already on disk. The worker asks
the disk before it draws anything, so a picture that is already there is
not drawn again, and the summary counts the pictures that were drawn again
and the ones that were saved before the kill. This run answers it with
**zero**, out of the four pictures that were saved before the kill.

**How the kill was made, and how to make it again.** The steps are in the
walkthrough, and they are four commands:

```bash
# 1. a fresh run, with an id of its own
RUN_ID=factory-$(date -u '+%Y%m%d-%H%M%S'); RUN_DIR="${MEDIAGEN_SCRATCH_ROOT:-/scratch/lustre/users/$USER/mediafactory}/factory/${RUN_ID}"
python -m mediagen factory plan --run-id "${RUN_ID}" --run-dir "${RUN_DIR}" --shards 5 --video-count 10
sbatch --export=ALL,RUN_ID="${RUN_ID}" --array=0-4 scripts/run_factory_chui.sh

# 2. kill that one element, when its first clip is done and its second
#    one is running: the counter reads 1 then
squeue -u $USER -o "%.12i %.9T %.9M"
scontrol show job <the running element> | tr ' ' '\n' | grep -E '^(JobId|ArrayJobId|ArrayTaskId)='
cat "${RUN_DIR}"/shard-0.events.jsonl 2>/dev/null | grep -c '"stage": "clip"'
scancel <the job id of that element>

# 3. submit that one element again, with the same run id
sbatch --export=ALL,RUN_ID="${RUN_ID}" --array=N-N scripts/run_factory_chui.sh

# 4. the summary reads the attempt numbers and writes the answer
python -m mediagen factory summary --run-dir "${RUN_DIR}" --answers docs/homework-3-answers.generated.md --form-answers docs/homework-3-form-answers.generated.md
```

Where the kill lands decides what the resume has to do. The pictures of a
shard are made in its first minute, a clip takes about three minutes, and a
shard of two records finishes its first record after four to six minutes.
A kill while the second record is inside the clip model leaves the first
record finished and the pictures of the second one saved on disk, which is
the case the question is about: the replacement makes the clip that is
missing and draws no picture again.

**Only the killed element goes back into the queue.** The replacement is
one element of the array with the same run id, not the whole array: four
finished shards back in the queue would pay their startup and their model
loads again, and that would land in the bill of the run and in the answer
to the question about the peak. The `scancel` takes the job id of **one
element**, and this cluster gives every element its own id: the array of
21 December 2026 was 69064, its first element ran as job 69065, and
`scancel 69065` killed that element alone and left the other four
running. The array id itself kills all five, which is the opposite of what
the homework wants, and `scontrol show job` says which id is which: the
`ArrayTaskId` of a job is the shard it is responsible for, and the shard
is the number the resubmission takes.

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
| FAQ contribution PR or issue URL | <https://github.com/DataTalksClub/faq/issues/630>, opened on 21 December 2026 and in review. The question and the answer are written out in [faq-contribution.md](faq-contribution.md) |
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

