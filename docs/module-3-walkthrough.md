# Module 3 walkthrough: a batch run that survives being killed

**Module:** 3, Batch Media Generation at Scale
**What it builds:** the factory of this project, run over its own records,
split over parallel jobs, interrupted half way and resumed.

Every command below is run from the checkout, and the commands that need
the cluster are run from the login node. The walkthrough of Module 1,
which fetches the weights and checks the environment, is
[module-1-walkthrough.md](module-1-walkthrough.md), and it is worth doing
first: the weights are fetched there, and a compute node cannot fetch
anything.

## 0. The environment

```bash
cd ~/personalized-media-factory-workspace
source "${MEDIAGEN_SCRATCH_ROOT:-/scratch/lustre/users/$USER/mediafactory}/chui_env.sh"
```

The environment file is written by `scripts/setup_chui.sh`. It sets the
scratch root, the Python environment and the path of the weights cache.

## 1. The plan

The plan says which record goes to which job, before anything runs. It is
written on the login node, because it reads the measurements of the
earlier run out of the repository and because the compute nodes have no
route out to the internet.

```bash
RUN_ID=factory-$(date -u '+%Y%m%d-%H%M%S')
RUN_DIR="${MEDIAGEN_SCRATCH_ROOT:-/scratch/lustre/users/$USER/mediafactory}/factory/${RUN_ID}"

python -m mediagen factory plan --run-id "${RUN_ID}" --run-dir "${RUN_DIR}" --shards 5 --video-count 10
```

It prints the prediction and writes three things into the run directory:

| File | What it is |
| --- | --- |
| `plan.json` | the records, the shards, the video sample and the measurements the prediction is made with |
| `shard-0.csv` ... `shard-4.csv` | the records of each job, so a job only ever reads its own |
| nothing else yet | the event logs appear when the jobs run |

The prediction is the answer to the first half of Q1, and it is written
down now, before the run, because a prediction made after the run is a
description and not a prediction.

The measurement it is made with is the Module 1 run of this project, read
out of `data/own_runs/chui_l40s_2026-12-02.json`: a startup of 423 s, a
Sana load of 58.237 s, a clip model load of 171.537 s, and medians of
1.355 s per illustration and 186.781 s per clip.

**Keep the output.** The numbers it prints are what Q1 is compared against.

## 2. The run

Five jobs, one shard each, all at the same time:

```bash
sbatch --export=ALL,RUN_ID="${RUN_ID}" --array=0-4 scripts/run_factory_chui.sh
```

The array is the shape of the homework: ten preemptible Jobs in parallel
there, one array element per shard here. Each element

- asks for one GPU and one L40S,
- runs the `l40s` profile, because the clip model has to fit the card and the
  H100 clip model asks for 80 GB while these cards have 48,
- reads the shard of records it is responsible for,
- writes its own progress log, `shard-N.events.jsonl`,
- writes its assets into `shard-N/cards/<record>/`,
- logs every record as it finishes it, and flushes the log to the disk
  after every record.

The log is the reason the run is cheap to resume. A JSON Lines file is
appended to, so a job that is killed leaves the lines it had already
written, and a reader can read a half written run without failing on the
last line.

**The queue.** The GPU partitions of this cluster are busy: the two runs of
Module 1 waited four hours and thirty-nine minutes and forty-four hours
and forty-five minutes. The run of this module is a batch of five jobs,
and every one of them waits its own turn. Start it first and do the rest
of the module while it waits.

## 3. The judge, while the run is going

The judge is a second model with one job: to say whether an image meets
the brief. It cannot run on a compute node, because the compute nodes have
no route out to the internet, so it runs here, on the login node, and
writes its verdicts into the run directory.

**The judge needs a language model key**, and on a shared cluster the key
belongs in a file outside the checkout rather than in the shell history.
[llm-key.md](llm-key.md) has the whole of it: where the key comes from,
how it is stored, and the three checks that say whether it works.

```bash
# once per shell, on the login node
export MEDIAGEN_LLM_API_KEY="$(cat ~/scratch/mediafactory/secrets/token_factory_key)"

python -m mediagen factory judge --run-dir "${RUN_DIR}" --watch --interval 60
```

Before the run starts, it is worth checking that the key can pay for a
call. The listing of the models is free and says nothing about the
balance: a key with an empty balance lists the models as happily as a
key with a full one. The check that shows the balance makes one call
that costs almost nothing, and it is the same command for every
endpoint:

```bash
curl -sS https://api.tokenfactory.nebius.com/v1/chat/completions -H "Authorization: Bearer ${MEDIAGEN_LLM_API_KEY}" -H "Content-Type: application/json" -d '{"model":"zai-org/GLM-5.3-Flash","messages":[{"role":"user","content":"ping"}],"max_tokens":1}'
```
It judges the assets that are there and waits for the ones that are not.
Every verdict is appended to `verdicts.jsonl`, and the worker reads that
file between records, so the minimum acceptance rate is a limit of the run
and not a report about it afterwards.

Stop the watcher with ctrl-c. It can be started again at any time: the
verdicts are appended to, not rewritten, and the last verdict of a record
is the one that counts.

**The judge of a run that has already finished** is the same command
without `--watch`: it judges the ten assets that are there and writes the
verdicts, and the summary then knows the pass rate and the cost of an
accepted asset.

## 4. The interruption

About half way through, kill one job of the array:

```bash
# the elements of the array, and the shard the working one is responsible for
squeue -u $USER -o "%.12i %.9T %.9M"
scontrol show job <the running element> | tr ' ' '\n' | grep -E '^(JobId|ArrayJobId|ArrayTaskId)='

# how far that shard is: the counter reads 1 when its first clip is done
# and its second one is running
cat "${RUN_DIR}"/shard-0.events.jsonl 2>/dev/null | grep -c '"stage": "clip"'

# kill that one element
scancel <the job id of that element>
```

This cluster gives every element of an array a job id of its own, so the
array 69064 of the run of 21 December 2026 ran as 69064_0 to 69064_4, and
its first element had the job id 69065. `scancel 69065` killed that
element alone and left the other four running. The array id itself kills
all five, which is the opposite of what the homework wants, and the
`ArrayTaskId` of a job is the shard it is responsible for, which is the
number the resubmission takes.

The element that is killed stops in the middle of a record. What it had
already finished is in its log, and the files of the assets it had already
made are on disk.

**Where the kill lands decides what the resume has to do.** The pictures
of a shard are all made in its first minute or two, and a clip takes about
three minutes, so the interesting moment is a kill while the *second*
clip of a shard is running: the first record is finished, the pictures of
the second are saved, and the clip of the second is missing. The counter
of clip lines in the shard's log reads 1 at that moment, and 0 while the
first clip is still running.

That is the case the question is about. The resume has to make the clip
and not make a single picture again.

The records that were finished before the kill carry attempt 1 in the
log. The next run of that shard is attempt 2, and it skips them.

## 5. The resume

Submit the array again with the same run id:

```bash
sbatch --export=ALL,RUN_ID="${RUN_ID}" --array=0-4 scripts/run_factory_chui.sh
```

The attempt number of a shard is read from its own log, so the shard that
was killed comes back as attempt 2 and the shards that were never
interrupted stay attempt 1. No argument is needed, and the wrong attempt
number cannot be typed in by accident.

A resumed shard makes the records that are missing and skips the ones that
are there. A record is skipped when the log says it was finished **and**
the file is on disk, because the log can survive a file that was removed
and a file can survive a job that was killed before it wrote the log. The
assets are written under a name of their own and renamed into place, so a
half written file is never mistaken for a finished one.

The proof of the resume is in the log, and the summary reads it: the
records done before the interruption, and the records made again after it.
The second number has to be zero.

## 6. The summary

```bash
python -m mediagen factory summary --run-dir "${RUN_DIR}" --answers docs/homework-3-answers.generated.md --form-answers docs/homework-3-form-answers.generated.md
```

It reads the plan, the event logs and the verdicts, and writes
`summary.json` into the run directory. Nothing in it is typed in.

The answers of the ten questions are written next to it, in the file the
homework asks for, and the four answers of the submission form are written
in the file beside it.

## 7. The shapes of the run

The homework asks which setting of lesson 3.3 gave the lowest cost per
accepted asset. The answer is a number, and it is in the summary:

```bash
python -c "
import json
summary = json.load(open('${RUN_DIR}/summary.json'))
for row in summary['configurations']:
    print(row['jobs'], 'jobs,', row['records_per_job'], 'records each,',
          row['predicted_wall_min'], 'min,',
          '\$' + format(row['cost_per_accepted_asset_usd'], '.6f'), 'per accepted asset')
"
```

The trade is in the two columns at once. The fewest jobs is the cheapest
per asset, because the startup and the model loads are paid once per job,
and it is also the longest, because the one job has to make every record
itself. The parallelism is what keeps the wall clock inside the timeout of
the job, and the timeout is what the homework asks for.

## What the run leaves behind

| Path | What it is |
| --- | --- |
| `${RUN_DIR}/plan.json` | the plan of the run |
| `${RUN_DIR}/shard-N.csv` | the records of one job |
| `${RUN_DIR}/shard-N.events.jsonl` | the progress log of one job |
| `${RUN_DIR}/shard-N/` | the assets, the metrics and the timings of one job |
| `${RUN_DIR}/verdicts.jsonl` | the verdicts of the judge |
| `${RUN_DIR}/summary.json` | the summary of the run |

The whole directory is what the homework submits as `summary.json`, and it
is what the capstone report is made of.

## Judging a run that has already finished

A run that is over does not need the watcher. The judge looks at the
assets that are there, writes its verdicts next to them, and the summary
then knows the pass rate and the cost of an accepted asset:

```bash
RUN_DIR="/home/couma/scratch/mediafactory/factory/factory-20261221-071720"
python -m mediagen factory judge --run-dir "${RUN_DIR}"
python -m mediagen factory summary --run-dir "${RUN_DIR}" --answers docs/homework-3-answers.generated.md --form-answers docs/homework-3-form-answers.generated.md
```

The judge finds the assets by itself: it looks in the run directory and in
each shard's own directory, because a run that is split over jobs keeps
the assets of a job in the directory of that job.

## When the judge does not answer

A judge that fails is a run without verdicts, and the summary then says
that nothing was judged. The failures are few, and each of them says
what it is in the message:

| What happens | What it means | What to do |
| --- | --- | --- |
| `credit_balance_exhausted`, status 402 | the key is good and the balance behind it is empty | the command prints the steps itself: see [llm-key.md](llm-key.md) |
| `token is not present`, status 401 | the header never reached the endpoint | the key is not exported in this shell, or the command was pasted without the `-H` header |
| the judge answers `error` | the model does not read images | it cannot be the judge: give a vision model with `--judge-model` |
| the judge hangs | it is waiting for an endpoint that answers slowly | the judge runs on the login node; a compute node has no route out to the internet |
| the summary says that nothing was judged | there is no `verdicts.jsonl` in the run directory | the judge writes it next to the assets; the summary reads that file and nothing else |
| the judge fails on the first asset and on no other | the model answered in the wrong shape | the validator asks again and then gives up; run the command again |
## Bringing a run back into the repository

The repository keeps the run of this project, so that the answers in
`docs/homework-3-answers.generated.md` are the run's own numbers and can
be checked by anybody. A run that has been judged has two more files than
the one in the repository, and the copy in the repository has to be made
again with them:

| File | What it is |
| --- | --- |
| `verdicts.jsonl` | the verdicts of the judge, one line per asset |
| `summary.json` | the summary of the run, with the pass rate in it |

The two files are enough to regenerate the committed ones, and the assets
are only needed if the run made assets the repository does not have yet:

```bash
# on the cluster, the two files the judge and the summary wrote
cp "${RUN_DIR}/verdicts.jsonl" "${RUN_DIR}/summary.json" /tmp/

# into the checkout, over the run the repository keeps
cp /tmp/verdicts.jsonl /tmp/summary.json data/own_runs/factory_2026-12-21/

# regenerate the committed summary and the answers from the run's own files
python -m mediagen factory summary --run-dir data/own_runs/factory_2026-12-21 --answers docs/homework-3-answers.generated.md --form-answers docs/homework-3-form-answers.generated.md
```

The assets are copied the same way, one file at a time, and the hashes in
the metrics file of the shard say which file is which:

```bash
cp "${RUN_DIR}/shard-0/cards/o01/illustration.png" data/own_runs/factory_2026-12-21/assets/o01/
```

A test holds the committed answers to what the engine writes, and another
one holds the committed summary and the committed asset to the run's own
files, so a number cannot be edited by hand without a test failing.

**The summary writes into the run directory, and the run of this project
is inside the repository.** The command above therefore changes a tracked
file, `data/own_runs/factory_2026-12-21/summary.json`, and a `git pull`
after it stops with "Your local changes to the following files would be
overwritten by merge". The local copy is the same run, summarised by the
code of the day, and the committed one is the same file with the same
numbers: nothing is lost by throwing the local copy away.

```bash
# the pull, after the summary has been run in the checkout
cd ~/personalized-media-factory-workspace
git checkout -- data/own_runs/factory_2026-12-21/summary.json
git pull origin main
```

The same is true of the plan: it names the records file the way the
repository writes it, so the plan of the run is the same file on every
machine, and the judge finds the records wherever the repository is
checked out.

