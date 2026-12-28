# Living Origin Cards

Batch generative media on serverless GPUs, with the unit economics attached.

Ten Kenyan coffee origins go in. Ten animated origin cards come out, plus a
cost model that says what one card costs, what 1,000 cards cost, and from how
many cards it is cheaper to rent a GPU than to pay per call.

This is the Module 1 deliverable for **Production AI Agents for Generative
Media** (DataTalks.Club and Nebius). It is built to grow: Module 2 adds an
agent loop, Module 3 adds batch scale, Module 4 adds evaluation and tracing.

**Track: Research.** The capstone is submitted on the research track:
**what decides the cost of a batch on a shared cluster**. Two runs of the
same pipeline, on the same records, with the same seeds, four days apart:
the ten clips came out byte for byte identical, the cost of an asset moved
by 0.26%, and the fixed part of the bill moved by a factor of 2.35. The
question, the hypothesis, the measurements and the limits are in
[docs/research-project.md](docs/research-project.md).

**For a reviewer.** The run instructions are in the walkthroughs,
[module 1](docs/module-1-walkthrough.md),
[module 2](docs/module-2-walkthrough.md),
[module 3](docs/module-3-walkthrough.md) and
[module 4](docs/module-4-observability.md). The evidence is in the
repository: the run folders under [data/own_runs](data/own_runs) with
their own event logs, metrics and assets, the
[readiness review](docs/readiness.md), the
[capstone brief](docs/capstone-brief.md) and the
[submission document](docs/capstone-submission.md).

Picking this up for the first time? Start with the
[Module 1 walkthrough](docs/module-1-walkthrough.md). It turns the course's
Module 1 README, its Setup section and the capstone proposal template into the
concrete steps for this repository, and it covers the two things the course
team added by email on 23 November 2026: redeeming the Nebius credits, and
running Homework 1 on your own GPU instead of on Nebius.

---

## The idea

A specialty roaster sells origin, not just coffee. The origin story is the
product: which county, which varietal, what it tastes like, and a picture of
the place the cherry grew. A small roaster can draw one origin card by hand.
It cannot draw two hundred.

So: a record per origin, an illustration of that origin's landscape, and five
seconds of that illustration coming alive, as a silent loop for social. The
illustration is drawn with **Sana**; the animation is **Wan2.2 image-to-video**.
Both run in one batch on one GPU.

The question this repository answers is not "can it make a card". It is
**"what does one card cost, and when is renting a GPU better than paying per
call?"**

## Results at a glance

This repository's own runs: ten origins, one NVIDIA L40S, one Slurm job on a
shared HPC cluster, made twice four days apart. The times are measured, and
the figures are the median of the two runs, because one run is one sample of
a quantity the cluster decides. The dollar figures use Nebius's published
rate for the same card, because a shared cluster has no price list of its
own.

| | |
| --- | --- |
| Model | Wan2.2-TI2V-5B (image to video), fed by a Sana illustration |
| Run on | Two Slurm jobs, one NVIDIA L40S 48 GB each, nodes `hpc-icolo-11` and `hpc-icolo-01` |
| Median generation time per asset | **186.7 s** for the clip, 188.2 s for the whole card |
| Marginal compute cost per asset, `c` | **$0.0700** at $1.35/GPU-hour |
| Fixed cost per run, `F` | **$0.1588** (264 s startup + 159.6 s of model load) |
| Per call API compared | **fal.ai**, same model, **$0.15** per clip |
| Self host breakeven | **2 assets per run** |
| The ten origins | **$0.83** on the warm run and **$0.96** on the cold one, against $2.59 for the same ten on a serverless H100 |

The ten frames that were animated are in the repository, so the run can be
looked at rather than taken on trust:

![The ten frames the run animated](data/own_runs/assets/contact-sheet.png)

The course's published H100 run is kept beside it in `data/reference_runs/` and
in [docs/cost-model.md](docs/cost-model.md), because the comparison is the
point: the H100 path is faster per clip and more than three times the price
per hour, and the shared cluster still wins because there is no 126 GB weight
download to pay for. The load time is the number the course does not publish
for this model on this card, and the two runs measured it: 147.6 s and
171.5 s.

What the two runs show is worth more than either of them alone. The ten clips
are byte for byte identical, because the seeds are fixed, and the marginal
cost moved by 0.26% between the runs, while the startup moved from 105 s to
423 s because the second run read the environment from the shared filesystem
with a cold cache. The 186.7 s above is the median of the twenty
measurements of the two runs, which is the same statistic the course uses on
a single run. The load of the clip model into GPU memory was 147.566 s
and 171.537 s, a median of 159.552 s. **On a shared cluster the cost of a run
is decided by how warm the filesystem cache is, and the cost of an asset is
not.**

A spot price is a moving target: the H100 in eu-north1 was $0.79 per GPU hour
at 04:11 UTC on 23 November 2026 and $2.37 at 20:57 UTC the same day, and the
breakeven moved from 2 assets per run to 6 over that window with no change to
the model, the code or the run. Quote the price of the region you actually
used, and date it. `mediagen spot-price` reads the live price and prints what
it does to this run.

Cost of one asset as the batch grows, on the H100 reference run:

| Assets per run | 1 | 10 | 100 | 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Cost per asset | $1.6004 | $0.2463 | $0.1109 | $0.0973 |

At N = 10 the fixed part is 61.1% of the bill. At N = 1,000 it is 1.5%. The
optimisation target inverts between those two points, which is the single most
useful thing this repository teaches.

Full derivation, sources and caveats: [docs/cost-model.md](docs/cost-model.md).
Copy-paste answers for the homework form, with a table mapping every question
of the course's homework instructions and of the submission form onto the
place this repository answers it: [docs/module-1-homework.md](docs/module-1-homework.md).
Step-by-step for the course's own instructions: [docs/module-1-walkthrough.md](docs/module-1-walkthrough.md).

## How it runs

```text
data/origins.csv
        |
        v
  +-------------------------------------------+
  |  One batch on one GPU                     |
  |  a Nebius Serverless AI Job on an H100,   |
  |  or a Slurm job on an L40S, same worker   |
  |                                           |
  |  1. illustration  Sana        512x512    |  GPU   ~1.3 s each
  |  2. first frame   Pillow      832x480    |  CPU   ~0.2 s each
  |  3. clip          Wan2.2 I2V  832x480    |  GPU  186.7 s each
  |           121 frames at 24 fps = 5.04 s   |
  +-------------------------------------------+
        |
        v
  /data/runs/<run id>/cards/<origin id>/{illustration.png,first_frame.png,clip.mp4}
  /data/runs/<run id>/metrics.json   <- every second spent, and where it came from
```

A Job, not an Endpoint. Nobody waits for any single card, so there is no reason
to keep a server warm, and a Job stops billing the moment the batch is done.

## Module 2: the agent

The agent is a loop of tools around the same GPU: it starts one, asks it for
images, and stops it. A judge sits between the agent and the expensive step,
so a keyframe that breaks the brief never becomes a video.

```text
  the brief
     |
     v
  +------------------------------------------------+
  |  media_agent         one model, with a fallback   |
  |    generate_keyframe_options   four images       |  GPU
  |    review_image                the judge         |  LLM
  |    generate_video              only after a PASS |  GPU
  +------------------------------------------------+
     |
     v
  a clip, or the reason there is none
```

The rules live in the tools and not in the prompt: at most four prompts per
call, at most two batches per card, one review per image, and no video from
a keyframe that did not get a PASS. The tests check them without a GPU and
without a language model.

On a cluster the GPU is a Slurm job. `MODE=endpoint` holds an L40S open until
the agent stops it, and `MODE=images` makes the four options in one GPU
start. The answers are in
[docs/module-2-homework.md](docs/module-2-homework.md), and the steps are in
[docs/module-2-walkthrough.md](docs/module-2-walkthrough.md).

## Module 3: the factory

A batch of records is split over parallel jobs, one shard each, and every
job writes down what it finished after every record. That log is what makes
an interrupted run cheap: a job that is killed is submitted again, asks the
log what is already there, and makes nothing twice.

```text
  200 records
     |
     v
  +------------------------------------------------+
  |  the plan        which record goes to which job    |
  |  the log         one line per finished record      |
  |  the limits      budget, timeout, acceptance rate  |
  |  the judge       is this asset worth keeping       |
  |  the summary     what it cost, and what it broke   |
  +------------------------------------------------+
     |
     v
  summary.json, and the ten answers of the homework
```

The plan is written before the run and says what the run will cost, made
with the startup and the model loads of this project's own earlier run. The
limits are checked between records, because a record is the unit of work.
The judge cannot run on a compute node, so it runs on the login node and
writes its verdicts next to the assets, and the worker reads them between
records: the minimum acceptance rate is a limit of the run and not a
report about it afterwards.

On the cluster the jobs are a Slurm array: one element per shard, each
element writing its own progress log. The run of 21 December 2026 is in the
repository with its own files, and it was interrupted: one shard was killed
half way and submitted again with the same run id, and the replacement drew
none of the pictures that were saved before the kill. The ten illustrations
the run made are in
[data/own_runs/factory_2026-12-21/assets/contact-sheet.png](data/own_runs/factory_2026-12-21/assets/contact-sheet.png).
The answers are in [docs/module-3-homework.md](docs/module-3-homework.md),
and the steps are in
[docs/module-3-walkthrough.md](docs/module-3-walkthrough.md).

Module 4 has no homework: it is the evaluation, the traces, the service
level objective and the go or no-go, and it is what the capstone is
scored on. The lessons are in
[docs/module-4-observability.md](docs/module-4-observability.md), the
review is in [docs/readiness.md](docs/readiness.md), and the brief the
reviewers read is in [docs/capstone-brief.md](docs/capstone-brief.md).


## Repository layout

```text
src/mediagen/          the package
  specs.py              pinned models, GPU platforms, run profiles and settings
  records.py            the ten origins and the prompts built from them
  worker.py             the GPU worker that runs inside the Job
  metrics.py            the metrics schema and the provenance rules
  costs.py              the fixed and marginal cost model
  spotprice.py          the live preemptible prices, read from the public API
  cli.py                plan, analyze, report, compare, spot-price, agent,
                        factory, verify
  agent/                Module 2: the agent, its tools and its judge
    card.py             the run's memory, and the rule that keeps a video
                        behind a review
    judge.py            the judge: a second model with one job
    tools.py            the six tools, and the rules they enforce
    runner.py           the six questions of the homework, and their answers
    models.py           the models, and the one that has no fallback
    backends.py         the protocol of a GPU, and the replay of a recording
    cluster.py          the backend that turns a Slurm job into a GPU
    server.py           the endpoint: a GPU that waits for requests
    jobs.py             the GPU jobs: keyframe options, and one clip
  factory/              Module 3: the batch factory
    plan.py             which record goes to which job, and what it costs
    events.py           the progress log: one line per finished record
    limits.py           the budget, the timeout and the acceptance rate
    quality.py          the judge of a run, and the verdicts it writes
    summary.py          the summary of a run, and the answers of the homework
data/
  origins.csv           the ten records
  reference_runs/       published course measurements, with provenance sidecars
  prices/               dated price snapshots for GPUs and per call APIs
  house-rules.json      the rules 'mediagen verify' checks the repository against
docker/                 the worker image
scripts/                build the image, run the Job, re-derive the numbers
  run_job.sh            the Nebius Serverless AI Job
  setup_chui.sh         the KENET CHUI cluster setup
  run_pipeline_chui.sh  the KENET CHUI cluster batch job
  run_agent_job_chui.sh the agent's GPU job on the cluster: endpoint, options,
                        and one clip
  run_factory_chui.sh   the batch factory: one array element per shard, with
                        the resume
  fetch_weights.py      the model weights, fetched where there is internet
  analyze.sh            re-derive every number in docs/ from the data files
tests/                  315 tests, including cross checks against published results
docs/
  module-1-walkthrough.md   the course instructions as concrete steps
  module-1-homework.md      the answers, with provenance, and the mapping
                            from each question to where it is answered
  module-2-walkthrough.md   the agent's homework as concrete steps
  module-2-homework.md      the six answers, and what each one was measured from
  module-3-walkthrough.md   the factory's homework as concrete steps
  module-3-homework.md      the ten answers, and the shape of the run behind them
  module-4-observability.md the Module 4 lessons applied to this project
  readiness.md              the five rows of the readiness review, with the decision
  capstone-brief.md         the one page the capstone reviewers read
  capstone-submission.md    the fields of the capstone form, and what is missing
  research-project.md      the research track: the question, the two runs and the measurements

  homework-3-answers.generated.md      the ten answers, generated from the run
  homework-3-form-answers.generated.md the four answers of the submission form
  llm-key.md                the language model key: where it comes from, where it
                            lives on a shared cluster, and how to check it
  cost-model.md             the F/N + c derivation, sources and caveats
  capstone-proposal.md      the Module 1 capstone proposal
  learning-in-public.md     post drafts and the seven links to collect
  faq-contribution.md       the FAQ contribution, opened as issue 630
```

## Running it

The parts that need a GPU need a GPU. The parts that explain the money do not,
and they are the ones worth running first.

```bash
# 1. See the ten records and the prompts they turn into. No GPU, no account.
python -m mediagen plan

# 2. Read the live preemptible price for a platform and region.
python -m mediagen spot-price --platform gpu-h100-sxm --region eu-north1

# 3. Re-derive every number in docs/ from the data files.
./scripts/analyze.sh

# 4. Check the repository against its own house rules.
python -m mediagen verify

# 5. Plan a batch run and see what it will cost. No GPU, no account.
python -m mediagen factory plan --run-dir runs/demo --shards 5
```

The parts that call a language model need a key. On a shared cluster the key
goes into a file outside the checkout, never into the shell history and
never into the repository: [docs/llm-key.md](docs/llm-key.md) has the steps
and the three checks that say whether it works.

If the endpoint answers `credit_balance_exhausted`, the key is good and the
balance behind it is empty. The same document says where each of the two
Nebius balances is, which one of them pays for the calls, and how to point
the judge at another endpoint when the credit sits in the other one.

To make the assets for real:

```bash
# Build and push the worker image. The Job can only pull from a registry.
PUSH=1 REGISTRY=<your docker hub user> ./scripts/build_image.sh

# Run it as one Job on Nebius Serverless AI.
export WORKER_IMAGE=<your docker hub user>/living-origin-cards:0.1.0
export BUCKET=<your object storage bucket>
DRY_RUN=0 ./scripts/run_job.sh

# Fill in the machine startup from the Job metadata. The worker cannot see it:
# the worker is inside the container and the Job is outside it.
nebius ai job get <job id>
python -m mediagen annotate-startup --metrics <metrics.json> --created-at <created_at> --started-at <started_at>

# Now every number above is your own.
python -m mediagen analyze --metrics <metrics.json>
```

### Or on the KENET CHUI cluster

The same worker, the same metrics file and the same cost engine, run as a
Slurm batch job on a shared cluster instead of as a Nebius Job. The clip model
changes, because Wan2.2-I2V-A14B asks for 80 GB of VRAM and a KENET L40S has
48 GB: the 48 GB path uses Wan2.2-TI2V-5B, which the course measured on an
L40S at 157.49 s per clip and a 27.89 GB peak. fal.ai sells that same model
at $0.15 per video, so the comparison stays like for like.

This repository's own runs on that cluster are in `data/own_runs/`. They
measured the clip at 186.305 s and 186.781 s, the load of the clip model into
GPU memory at 147.566 s and 171.537 s and the startup at 105 s and 423 s, and
the answers are built from the medians of those. The file each job wrote is
kept byte for byte next to its analysis input in `data/own_runs/raw/`, and
the differences between the two are documented in
`data/own_runs/README.md`.

The run also made the assets, and they are in the repository too. These are
the ten frames it animated, one per origin:

![The ten frames the run animated](data/own_runs/assets/contact-sheet.png)

```bash
# 1. Clone the repository into your workspace folder.
#    The repository is public, so no token goes into the URL and none is
#    written to .git/config in your home directory on a shared cluster.
cd /home/$USER
git clone https://github.com/OumaCavin/personalized-media-factory.git personalized-media-factory-workspace

# 2. On the login node: build the environment and fetch the weights. The
#    compute nodes have no route out to the internet, so the weights are
#    fetched here.
cd personalized-media-factory-workspace
./scripts/setup_chui.sh

# 3. Submit the batch job.
sbatch scripts/run_pipeline_chui.sh

# 4. When it finishes, the same analysis reads your own measurements.
./scripts/analyze.sh --metrics ~/scratch/mediafactory/runs/chui-<date>/metrics.json
```

Step 4 analyses your new run **together with** the runs already in the
repository, because the answers are the median of them: a `--metrics` on the
command line adds a run to the set rather than replacing it. The same file
twice is still one run, and so is a copy of it: the file the job wrote on the
cluster and the analysis input in the repository carry the same run id, so
pointing at the copy on scratch does not count that run twice. To analyse a
different set, set `METRICS` instead, which replaces it:
`METRICS=<file> ./scripts/analyze.sh`.

Every later run is the same five steps in the same order. The repository is
pulled first, so the scripts that run are the ones you just pulled, and the
weights are in place before the job is submitted, because the job checks them
before it starts:

```bash
# 1. update the checkout
cd ~/personalized-media-factory-workspace
git pull origin main

# 2. refresh the environment and fetch the weights if they are missing
./scripts/setup_chui.sh --no-gpu-check

# 3. submit the batch job
sbatch scripts/run_pipeline_chui.sh

# 4. watch it
squeue -u $USER
tail -f ~/scratch/mediafactory/logs/pipeline_<jobid>.out

# 5. turn the measurements into the cost table. It adds the new run to
#    the runs already in the repository, so the answers are the median of all
#    of them.
./scripts/analyze.sh --metrics ~/scratch/mediafactory/runs/chui-<date>/metrics.json
```

The setup script is safe to run again. It reuses the conda environment on
scratch instead of rebuilding it, it leaves the previous run's outputs in
place, and it verifies the weights rather than downloading them a second
time. `--no-gpu-check` drops the `srun` check that asks for a compute node,
which is worth minutes of queueing when the environment has not changed
since the last run; drop the flag when the environment is new. Nothing has
to be sourced by hand, because the batch job reads
`~/scratch/mediafactory/chui_env.sh` itself. Sourcing it is only needed to
run `scripts/fetch_weights.py` or `mediagen` by hand on the login node.

### When the weights are missing

The job checks the weights before it starts, and that check reads the cache
on scratch and nothing else, because a compute node has no route out to the
internet. A cache that genuinely does not hold the weights ends the job with
the command that fills it; a check that could not be answered warns and lets
the stages report a missing file by name.

The transfer of the weights themselves is long enough to be cut. The Hub
library keeps what it has fetched, so running it again continues from where
it stopped, and the setup script retries it three times. Running it detached
keeps a closed shell from ending it. **Do this before step 3**, because the
job needs the weights to be there when it starts:

```bash
cd ~/personalized-media-factory-workspace
source ~/scratch/mediafactory/chui_env.sh

# fetch them detached, so a closed session does not end the transfer
nohup python scripts/fetch_weights.py > ~/scratch/mediafactory/logs/fetch_weights.log 2>&1 &
tail -f ~/scratch/mediafactory/logs/fetch_weights.log

# check what is in the cache, without touching the network
python scripts/fetch_weights.py --check-only
```

`the weights are in the cache` means both models are there and the job can
load them. `not cached: <model>@<revision>` names the model that is missing.

### Where the weights are

They are on scratch, not in the home directory, and they are stored once and
shared by every run rather than copied per run:

```bash
echo "$HUGGINGFACE_HUB_CACHE"        # .../scratch/mediafactory/cache/huggingface/hub
ls -1 "$HUGGINGFACE_HUB_CACHE"       # the two model folders
du -sh "$HUGGINGFACE_HUB_CACHE"/*    # how much each one took
```

The bytes live in `blobs/` and the model folders hold symlinks into it, so
the folder sizes are small next to the total. `du -sh "$HUGGINGFACE_HUB_CACHE"`
gives the whole cache.

The workspace folder can be called anything: both cluster scripts find the
repository relative to their own path, so the name is yours to choose.

Everything large goes to `~/scratch`, which is the cluster's
`/scratch/lustre/users/$USER` linked into the home directory; the home
directory keeps only the checkout. The setup script finds the GPU partitions
with `sinfo` and checks the job's wall clock against the limit the partition
allows.

The steps are resumable, so a job that hits the wall clock can be submitted
again and continues where it stopped. A node whose driver cannot see its own
card is skipped the same way: the job ends where `nvidia-smi` reports the
problem, naming the node, and submits itself again without it. The walkthrough
has the detail:
[Running on the KENET CHUI cluster](docs/module-1-walkthrough.md#running-on-the-kenet-chui-cluster).

## The cost model in one box

```text
cost of one asset in a run of N assets  =  F / N  +  c

F  = (startup + model load) x price per second      paid once per run
c  = median generation time x price per second       paid once per asset

breakeven N  =  ceil( F / (p - c) )      p = the per call API price per asset
```

If `p <= c` there is no breakeven: the API is cheaper per asset than it costs
to generate one, and no batch size fixes that. The convention here is `0`.

## Provenance

Every metrics file says where it came from, and the analysis refuses to
pretend otherwise.

- `own-run` — measured by this project. The L40S run of 29 November 2026 is
  one of these, and the answers are built from it.
- `course-reference-run` — measured by the course authors and published under
  the MIT licence. The H100 figures are these, and they are kept because the
  comparison against a serverless GPU is the point.

`mediagen analyze` prints a warning for anything that is not an `own-run`, and
`docs/` states the provenance of every figure it quotes. Running
`scripts/run_job.sh` replaces the reference data with your own measurements and
no code change.

## Status

| Module | Topic | State |
| --- | --- | --- |
| 1 | Make it work | done and scored: pipeline, measurements, cost model, homework answers. 7 of 7 |
| 2 | Media Agent | in progress: the agent, its tools, the judge and the six answers |
| 3 | Make it scale | planned: batch size, spot capacity, checkpointing |
| 4 | Make it production ready | planned: evaluation, tracing, runbooks |

## Licence

MIT, Copyright (c) 2026 Cavin Otieno. See [LICENSE](LICENSE).

The measurement files under `data/reference_runs/` are MIT licensed, Copyright
(c) 2026 Nebius and DataTalks.Club, copied from the course repository at the
pinned commit `b417a3f5`. See
[data/reference_runs/README.md](data/reference_runs/README.md).

Model weights are Apache-2.0 (Sana, with the Gemma terms for its text encoder;
Wan2.2). The application links to each model's own licence.
