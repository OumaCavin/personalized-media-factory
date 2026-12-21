# Module 1 walkthrough

The course's Module 1 README, its Setup section and the capstone proposal
template are the canonical instructions. This document is the translation of
those instructions into steps that work in this repository, plus the two
instructions the course team added by email on 23 November 2026: how to redeem
the Nebius credits, and what to do if you ran Homework 1 on your own GPU.

Read this once before you start. It is deliberately ordered the way you will
work, and every step says which artefact in this repository it produces.

## What this guide adds to the course materials

The course documents are complete for someone who follows the lessons in
order. Three things were still open when this repository was written, and
this guide closes them.

The first is the gap between the course's setup and the concrete decisions
this repository makes: which region, which platform, which image, which
command. The course assumes eu-north1 and the reference H100 run; a project in
another region has to work that out from live prices.

The second is the provenance of every number. The timings committed here are
the course's published measurements, not a run of your own, and the repository
is built so that swapping in your own run changes nothing but the data.

The third is the two instructions from the course team's email on 23 November
2026, which are not in the lesson files: the credit redemption path and the
own-GPU path.

## Course access and Nebius credits

Course approval and Nebius credits are two separate things, and the second one
sends two emails.

Approval of the course application unlocks homework and project submissions
on the platform. The Nebius account is independent: you apply to the
[AI Builder Program](https://dev.nebius.com/builders) separately, and being
approved for the course does not approve the Builder Program application.

After the Builder Program welcome email, the promo codes arrive in **separate
emails**: an **AI Cloud** code and a **Token Factory** code. They can arrive at
different times, sometimes a day apart.

- **AI Cloud code** is the one for this module. It pays for GPU Jobs and
  Endpoints, which is everything in Module 1.
- **Token Factory code** is for LLM API usage. Module 1 does not use it.

Redeem the AI Cloud code like this:

1. Open the AI Cloud promo code email and follow its setup instructions.
   Setting up your account creates a tenant and a project in the
   [Nebius console](https://console.nebius.com/).
2. In the console, go to **Manage -> Billing -> Payments**.
3. Select **Apply promo code**.
4. In the **Top up balance** dialog, choose **With promo code**, paste the
   code, and select **Apply promo code**.
5. Check **Billing -> Transactions** to confirm the credit landed.

**You do not need a bank card for the course code.** If the console asks for
one, go back to the AI Cloud email and look for the **With promo code**
option in the Top up balance dialog. If you already added a card, Nebius adds
the $25 it charges to your AI Cloud balance, which is in the transactions list
and usable for GPU workloads.

If something is wrong:

| Situation | What to do |
| --- | --- |
| Welcome email arrived, but a code is missing | Count two days from the welcome email. If the AI Cloud or Token Factory code is still missing, DM Mikhail Rozhkov in the course Slack with the email address you applied with and which code is missing |
| Builder Program application was rejected, or you got credit through an earlier event | DM Mikhail with your application email and the context, so the team can check your case |
| The code was rejected in Billing | Check which product the email names. AI Cloud and Token Factory use separate codes and separate balances. If the AI Cloud code itself fails, send the error message in the DM without sharing the code |
| You already applied and it is still under review | Do not apply again. A second application can be flagged as a duplicate |

The Slack channel is `#course-ai-mediagen`
([C0CEG1BUDKL](https://app.slack.com/client/T01ATQK62F8/C0CEG1BUDKL)) in the
workspace `T01ATQK62F8`.

## Region and platform

This is the decision the course leaves open, and it is the one that most
changes the numbers.

The console in the screenshot shows a project called
`default-project-eu-west2`. The course's own reference measurements were taken
in **eu-north1** on an H100, and the course materials identify eu-north1 as
the region offering the L40S Intel option used in the examples. Spot prices
are published **per region**, and a platform only appears in the price list
when there is preemptible capacity for it, so an absent platform is a capacity
signal rather than a missing price.

Two facts constrain the choice for this pipeline.

Wan2.2-I2V-A14B asks for at least 80 GB of VRAM, so the clip model runs on an
H100 or an H200 and never on an L40S. Sana alone would fit an L40S, but the
asset in this pipeline is the clip. The smaller Wan2.2-TI2V-5B model does fit
an L40S and is the model the KENET path in this guide uses; the H100 path
keeps the A14B model, because that is the one the course measured.

Spot prices move. On 23 November 2026 the H100 in eu-north1 was $0.79 per
GPU hour at 04:11 UTC and $2.37 at 20:57 UTC, a factor of three inside one
day, with no change to the model, the code or the run. Over that window the
breakeven against the fal.ai price moved from 2 assets per run to 6.

So read the price before you commit, and quote the price of the region you
actually ran in. The course team asks for exactly that: use the rate for the
Nebius GPU and region you used to project the cost per asset at 1,000 assets.

```bash
# every preemptible price right now
python -m mediagen spot-price

# one platform, and what it does to this run
python -m mediagen spot-price --platform gpu-h100-sxm --region eu-north1 --metrics data/reference_runs/course_h100_20kids_2026-11-14.json --n 10
```

The command prints the live price, the effective timestamp, every region that
currently publishes a price for that platform, and the projected run cost and
breakeven at that price. If the table comes back empty, there is no
preemptible capacity for that platform in that region right now: pick another
region, pick the on-demand price, or check the **Capacity dashboard** in the
console before starting a run.

To run somewhere other than the default, set the environment variables that
`scripts/run_job.sh` reads:

| Variable | Default | Notes |
| --- | --- | --- |
| `PLATFORM` | `gpu-h100-sxm` | The GPU type. Wan2.2 needs 80 GB, so H100 or H200 |
| `PRESET` | `1gpu-16vcpu-200gb` | vCPU and memory for the VM |
| `REGION` | `eu-north1` | Where the reference measurements were taken |
| `PRICE_MODE` | `preemptible` | `preemptible` or `on-demand` |
| `DISK_SIZE` | `500Gi` | The weights are about 126 GB and a bigger disk writes faster |
| `TIMEOUT` | `2h` | Ten origins take about 35 minutes on one H100 |

```bash
REGION=eu-west1 PLATFORM=gpu-h200-sxm PRESET=1gpu-16vcpu-200gb DRY_RUN=0 ./scripts/run_job.sh
```

If you switch region, expect the startup and load times to differ from the
reference run. The 157.7 s startup and the 1,046 s weight download were
measured in eu-north1, and download speed to the region is part of both.

## Repository setup

The course's setup steps 4 and 5 are: clone the course repository, install
`uv`, and start Jupyter from the repository root. That path is for the
lessons and the notebooks.

For this repository the Job path does not need Jupyter or a notebook kernel.
The worker runs inside the container, and the analysis runs anywhere. What you
need locally is Python 3.10 or newer, and Docker for the image build.

```bash
git clone https://github.com/OumaCavin/personalized-media-factory.git
cd personalized-media-factory

# look at the ten records and the prompts they become
python -m mediagen plan

# check the repository against its own house rules
python -m mediagen verify
```

Install the package into a virtual environment if you prefer, so `mediagen`
is on the path rather than `python -m mediagen`:

```bash
uv venv && uv pip install -e ".[dev]"
mediagen plan
```

The one thing the course's Setup needs you to have that this does not replace
is Docker. The course FAQ is explicit that Docker is used to build the
container for Module 1.

## Container image and registry

A Job can only pull an image from a registry, so a local build is not enough.

```bash
# build only
IMAGE=living-origin-cards:0.1.0 ./scripts/build_image.sh

# build and push
PUSH=1 REGISTRY=<your docker hub user> ./scripts/build_image.sh
```

Build for `linux/amd64`, which the script does by default. A Job that fails
right after `IMAGE_PULLING` is usually the wrong architecture or a private
image that the platform cannot pull.

If you use the Nebius Container Registry instead of Docker Hub, push there
and set the registry credentials on the Job with `--registry-username` and
`--registry-password`.

## Object storage bucket

The worker writes its output through a bucket mounted at `/data`. It never
uploads anything itself; it writes ordinary files into the mounted folder.

```bash
nebius storage bucket create --name <your-bucket>

aws s3 cp data/origins.csv s3://<your-bucket>/inputs/origins.csv --endpoint-url https://storage.eu-north1.nebius.cloud
```

The storage endpoint follows the region: `https://storage.eu-west2.nebius.cloud`
for an eu-west2 bucket. The access key goes in the AWS CLI configuration; it
never goes in the repository or in a chat.

## Running the batch

The launcher validates the request without creating anything first, which is
worth the ten seconds it saves.

The shape of the run is the shape the homework asks for: one startup, one load
of the model that makes the asset, and ten generations of it, all in one Job.
Sana is loaded once as well, because the clip is image-to-video and needs a
generated first frame, so the extra load is for the intermediate illustration
and never for the asset. Load once per model, never once per asset.

```bash
export WORKER_IMAGE=<your docker hub user>/living-origin-cards:0.1.0
export BUCKET=<your-bucket>
export RUN_ID=job-001

# dry run by default: prints the request, creates nothing
./scripts/run_job.sh

# create it for real
DRY_RUN=0 ./scripts/run_job.sh
```

Watch it:

```bash
nebius ai job get <job id>
nebius ai job logs <job id> --follow
```

The Job ends by itself. Its lifecycle is
`PROVISIONING -> STARTING -> IMAGE_PULLING -> RUNNING -> COMPLETED`, and a
preempted Job ends in `ERROR` instead and is not retried. A preempted run
pays the startup and the weight download again and starts again from the first
origin, so record the Job's `created_at` and `started_at` before you lose
them:

```bash
python -m mediagen annotate-startup --metrics <metrics.json> --created-at "2026-11-23T18:00:00Z" --started-at "2026-11-23T18:02:38Z"
```

The startup is the time between creating a Job and the container running. The
worker cannot measure it, because the worker is inside the container and the
Job is outside it.

## Measuring the cost

Once the run has finished, the numbers come out of the data, not out of prose:

```bash
python -m mediagen analyze                 # cost table and breakeven
python -m mediagen report                  # the homework answers, generated
python -m mediagen compare --runs ...      # the same step on several GPUs
./scripts/analyze.sh                       # regenerate the generated answers file
```

Each of these takes a `--metrics` path, and the three commands point at
exactly the file you name, so the whole document set is re-derived from your
run. The script is the exception: its `--metrics` adds a run to the runs
already in the repository, because the answers are the median of them. Set
`METRICS=<your file>` to replace that set instead, which is what a run on a
different GPU or a different model needs.

The three quantities to be able to explain are the marginal cost `c` (the
price of one more asset), the fixed cost `F` (the startup and the weight
download, paid once per run), and the breakeven `ceil(F / (p - c))` against
the per call API price. [cost-model.md](cost-model.md) derives all three.

## Submitting the homework

The form is at
[courses.datatalks.club](https://courses.datatalks.club/production-ai-agents-generative-media/homework/module1)
and the deadline is **12 December 2026 at 02:59** in your account timezone. It
was 1 December, it was 8 December, and it was extended again, so there is
room to submit early and to improve the repository afterwards. The form does
not accept late homework once it closes, which is the only reason to hurry.
This homework was submitted and scored: **7 of 7**, every question of the
form marked correct.

The rest of the course, from the same page, all in your account timezone:

| Module or project | Deadline |
| --- | --- |
| Module 1: Make it work | 12 December 2026, 02:59 |
| Module 2: Media Agent | 15 December 2026, 02:59 |
| Module 3: Factory Scale Challenge | 22 December 2026, 02:59 |
| Module 4: Make it production ready | 28 December 2026, 02:59 |
| Capstone project, attempt 1 | 16 January 2027, 02:59 |
| Capstone project, attempt 2 | 30 January 2027, 02:59 |

The platform page shows these in the timezone it detects, which is the same
moment one to three hours earlier than the account timezone.

| Form field | Where the answer comes from |
| --- | --- |
| Homework URL | This repository: <https://github.com/OumaCavin/personalized-media-factory> |
| Learning in public links | Up to seven. Drafts for three channels are in [learning-in-public.md](learning-in-public.md), and the last section lists the seven links worth posting as they happen |
| Time spent on lectures | Your own number. The course asks for hours, not an estimate of theirs |
| Time spent on homework | Your own number |
| FAQ contribution PR or issue URL | <https://github.com/DataTalksClub/faq/issues/630>, opened on 21 December 2026 and in review. A new FAQ entry is an issue, opened from the proposal template of the FAQ repository: <https://github.com/DataTalksClub/faq/issues/new?template=faq-proposal.yml>. The question and the answer are written out in [faq-contribution.md](faq-contribution.md) |

Note on the FAQ link: issue 281 in that repository is a question about the
number of results in a hybrid search setup, in the llm-zoomcamp course,
opened by another user and closed. It is not a contribution to this course's
FAQ, and linking it will read as though it is. The contribution of this
project is a new issue, opened on 21 December 2026 and in review:
<https://github.com/DataTalksClub/faq/issues/630>.

A new FAQ entry is an **issue** opened from the proposal template of the FAQ
repository, not a file added by hand: the bot behind the repository drafts the
entry and a maintainer reviews it. The question and the answer are written out
in [faq-contribution.md](faq-contribution.md), written from this project's own
runs, so opening the issue is pasting two blocks of text. Open it before the
deadline rather than on it, because a proposal is reviewed by a person.

The answers themselves are in
[module-1-homework.md](module-1-homework.md), with the numbers generated rather
than typed, and a table there maps every question of the course's homework
instructions and of the submission form onto the place this repository
answers it. Read that table before you submit: the form has been seen in a
seven-question and an eight-question version, and the table is keyed by the
text of the question, so it answers whichever one you are given. The modality
and the N = 1000 projection are only in the seven-question version.

## Running on your own GPU

The course team wrote on 23 November 2026: local runs are accepted. State that
you ran it locally, name the GPU, and estimate the cost using the rate for a
comparable GPU in Nebius AI Cloud. The team has not yet confirmed how to
record a local run in the execution field, and asks you to follow the
[homework discussion](https://datatalks-club.slack.com/archives/C0CEG1BUDKL/p1795425054477079)
for an update.

Running it here is the same worker with a local output directory:

```bash
# needs a CUDA GPU with enough memory for the clip model
python -m mediagen.worker --records data/origins.csv --out runs/local --n 10 --gpu "NVIDIA H100 80GB" --region local --platform local --preset local --billing local

# or just the illustration stage, which fits in about 11 GB
python -m mediagen.worker --records data/origins.csv --out runs/local --n 10 --step illustration,first_frame
```

The worker writes the same `metrics.json`, so the cost engine reads it
unchanged.

What to write in each field for a local run:

| Field | What to write |
| --- | --- |
| How did you run it | The closest option on the form, plus a sentence saying it was a local GPU and not Nebius. The form's options are Endpoint, Job, and JupyterLab on a GPU, and the team is still working out the exact wording for a local run |
| Which GPU | The name of your card |
| Median generation time per asset | Your measured median, from your own `metrics.json` |
| Marginal compute cost per asset | Your median time multiplied by the Nebius rate for a comparable GPU, not by your own electricity or rental cost. The course asks for the comparable Nebius rate |
| Per call API compared | Unchanged: fal.ai, the same model, $0.2025 per 480p clip |
| Self host breakeven N | The same formula, with your median time and the comparable Nebius rate |

Two cautions. The dollar figure for a local run is an estimate against a
published rate, not an invoice, and the form asks for exactly that. And the
startup and load times are not the same on a local machine: there is no Job
to start and no 126 GB download, so the fixed part is smaller and the
breakeven is lower than the Nebius numbers in this repository.

## Running on your own GPU

The course team wrote on 23 November 2026: local runs are accepted. State that
you ran it locally, name the GPU, and estimate the cost using the rate for a
comparable GPU in Nebius AI Cloud. The team has not yet confirmed how to
record a local run in the execution field, and asks you to follow the
[homework discussion](https://datatalks-club.slack.com/archives/C0CEG1BUDKL/p1795425054477079)
for an update.

Running it here is the same worker with a local output directory:

```bash
# needs a CUDA GPU with enough memory for the clip model
python -m mediagen.worker --records data/origins.csv --out runs/local --n 10 --gpu "NVIDIA H100 80GB" --region local --platform local --preset local --billing local

# or just the illustration stage, which fits in about 11 GB
python -m mediagen.worker --records data/origins.csv --out runs/local --n 10 --step illustration,first_frame
```

The worker writes the same `metrics.json`, so the cost engine reads it
unchanged.

What to write in each field for a local run:

| Field | What to write |
| --- | --- |
| How did you run it | The closest option on the form, plus a sentence saying it was a local GPU and not Nebius. The form's options are Endpoint, Job, and JupyterLab on a GPU, and the team is still working out the exact wording for a local run |
| Which GPU | The name of your card |
| Median generation time per asset | Your measured median, from your own `metrics.json` |
| Marginal compute cost per asset | Your median time multiplied by the Nebius rate for a comparable GPU, not by your own electricity or rental cost. The course asks for the comparable Nebius rate |
| Per call API compared | Unchanged: fal.ai, the same model, $0.2025 per 480p clip |
| Self host breakeven N | The same formula, with your median time and the comparable Nebius rate |

Two cautions. The dollar figure for a local run is an estimate against a
published rate, not an invoice, and the form asks for exactly that. And the
startup and load times are not the same on a local machine: there is no Job
to start and no 126 GB download, so the fixed part is smaller and the
breakeven is lower than the Nebius numbers in this repository.

## Running on the KENET CHUI cluster

The KENET path is the same pipeline, the same worker and the same
`metrics.json`, run as a Slurm batch job on a shared cluster instead of as a
Nebius Job. It is worth doing for two reasons. It produces an **own run**,
which is what the homework asks for and what this repository otherwise only
carries the course's reference data for. And it produces the numbers that
show where the cost actually is: on Nebius the fixed cost `F` is dominated by
starting a machine and pulling 126 GB of weights, and on a cluster where the
weights are already on the shared filesystem that part almost disappears.

### The model has to change, and why

Wan2.2-I2V-A14B asks for at least 80 GB of VRAM. A KENET node has 2 L40S
cards with 48 GB each, so the A14B clip model does not fit and never will.

The clip model that fits is **Wan2.2-TI2V-5B** (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`,
Apache-2.0, revision `b8fff7315c768468a5333511427288870b2e9635`). It takes a
text prompt and a first frame in one pipeline, so the illustration still
conditions the clip and the consistency of the set is unchanged. The course
measured it on an L40S and published the numbers:

| Measurement | Value |
| --- | --- |
| Peak VRAM | 27.89 GB, which fits the 48 GB of an L40S |
| Time per clip | 157.49 s at 832x480, 121 frames, 50 steps |
| Length of the clip | 5 s at 24 fps |

This project measured it twice, and the numbers are the ones the analysis
uses: the median of the two runs, with the range beside it.

| Measurement | Median of two runs | Run 1, `hpc-icolo-11` | Run 2, `hpc-icolo-01` |
| --- | ---: | ---: | ---: |
| Startup, job started to worker launched | 264 s | 105 s | 423 s |
| Load of the Sana illustration model | 60.322 s | 62.406 s | 58.237 s |
| Load of the clip model into GPU memory | 159.552 s | 147.566 s | 171.537 s |
| Median clip | 186.7 s | 186.305 s | 186.781 s |
| Median illustration | 1.33 s | 1.310 s | 1.355 s |
| Median first frame | 0.18 s | 0.175 s | 0.177 s |

The clip is slower here than the course's published median, 186.7 s against
157.49 s, and the load of the clip model into GPU memory is a number the
course does not publish at all. That load is what the breakeven turns on,
and it is why the fixed part of the run matters even though there is no
weight download and no machine to start.

The two runs are four days apart and on two different nodes, and they agree
on the marginal cost to within 0.26% while disagreeing on the startup by a
factor of four. The reason is in the log of the second run: importing torch
took 373 s against 27 s in the first, because the environment was read from
the shared filesystem with a cold cache, and the five checkpoint shards of
the clip model took 123 s against 99 s. The ten clips of the two runs are
byte for byte the same, because the seeds are fixed, so all of the
difference is in the machine and none of it is in the work.

#### The startup is the number that is easiest to get wrong

The run directory was written by three jobs, and only one of them did any
work. Job 63404 landed on `hpc-icolo-09`, whose driver cannot see its card,
and failed. Job 63500 landed on `hpc-icolo-11` and did all three stages, with
a startup of 105 s. Job 63564 came back afterwards, found every stage on disk,
skipped all of them, and still rewrote the metrics file, putting its own
startup of 93 s in it.

The file therefore described a startup that no work had paid for. The
difference is 12 s out of 252.566 s of fixed time, so the breakeven stayed at
2 assets either way, but the number in the file was still the wrong one, and a
run of 12 assets would have carried it.

Two things came out of it. The metrics file in `data/own_runs/` carries the
105 s of the job that did the work, and the raw file the job wrote is kept
byte for byte next to it in `data/own_runs/raw/`, with the difference
documented. And the worker now keeps the startup of the job that produced the
measurements when a later job only finds the work done, which
`tests/test_worker.py` holds in place.

The startup is also the number that moves the most between runs, and the
second run is the proof: 423 s against 105 s, on another node, four days
later. Nothing about the pipeline changed. What changed is whether the
filesystem cache was warm when the job started, and on a shared cluster
that is the single biggest thing that decides what a run costs.

The run is recorded with the preset `1gpu-8vcpu-32gb` and the billing
`on-cluster`. The preset names the Nebius platform the card belongs to, which
is how the price is found; the billing says where the machine actually was,
which was a Slurm job on this cluster. The cluster has no price list of its
own, so the dollar figures use the published Nebius rate for the same card,
which is what the course asks for on a run that is not on Nebius. It is an
estimate against a published rate, not an invoice.

The comparison against a per call API stays a model comparison, because fal.ai
sells the same model: `fal-ai/wan/v2.2-5b/image-to-video` at **$0.15 per
video** for up to 161 frames. That is a flat price per clip rather than a
price per second, and it is the price the analysis uses for this path.

#### What the run produced

![The ten frames the run animated](../data/own_runs/assets/contact-sheet.png)

The ten frames above are the ones that were animated, one per origin, in the
order of `data/origins.csv`. The animation for Nyeri is in the repository as
`data/own_runs/assets/o01/clip.mp4`, and these are its first, its middle and
its last frame:

![Three frames of the Nyeri clip](../data/own_runs/assets/o01/clip-frames.png)

Look at the left-hand clip. Nyeri came out with black bars down both sides.
Sana composed it in portrait inside the 512x512 canvas it was given and
padded the sides with black, and the crop into the clip's 832x480 shape kept
that padding: 107 pixels on the left and 126 on the right of the first frame.
The other nine illustrations fill the canvas edge to edge, so this is one
origin in ten and not a fault of the pipeline.

The crop has been changed since that run. It now cuts the padding off before
it takes the frame, on the axis the crop keeps, so a picture with a dark sky
at the top keeps its sky and only a solid bar is cut. A later run of the same
origins draws the same illustrations, with the same seeds, and the frames
come out without the bars. The card in this repository is the one the run of
29 November made, because that is what the run made.

Drawing the illustration at the shape of the clip rather than in a square
would remove the cause instead of the symptom, and it is the better fix for
a pipeline that will keep running: the model fills the frame it is given and
there is nothing to crop. It changes the model settings, so it is a decision
for Module 2 rather than a correction to this one.

### The three steps

Everything large goes to the scratch filesystem. The cluster banner asks for
the calculations to run from `/scratch/lustre/users/$USER`, which is also
linked as `scratch` in the home directory, so the two spellings are the same
place. The setup script uses the link in the home directory when it is
there, because that is the form a project on this cluster has already run
end to end with, and the canonical path is the fallback. The home directory
keeps only the checkout, because the cluster asks for nothing large to be
stored at home and the home quota is a few hundred megabytes.

```bash
# 1. clone the repository into your workspace folder.
#    The repository is public, so no token goes into the URL and none is
#    written to .git/config in your home directory on a shared cluster.
cd /home/$USER
git clone https://github.com/OumaCavin/personalized-media-factory.git personalized-media-factory-workspace

# 2. on the login node: build the environment and fetch the weights
cd personalized-media-factory-workspace
./scripts/setup_chui.sh

# 3. submit the batch job
sbatch scripts/run_pipeline_chui.sh

# 4. when it finishes, turn the measurements into the cost table
scripts/analyze.sh --metrics ~/scratch/mediafactory/runs/chui-<date>/metrics.json
```

That last command analyses the new run **together with** the runs already
in the repository, because the answers are the median of them: a `--metrics`
on the command line adds a run to the set rather than replacing it. The same
file twice is still one run, and so is a copy of it: the file the job wrote
on the cluster and the analysis input in the repository carry the same run
id, so pointing at the copy on scratch does not count that run twice. To
analyse a different set, set `METRICS` instead, which replaces it:

```bash
METRICS=~/scratch/mediafactory/runs/chui-<date>/metrics.json ./scripts/analyze.sh
```

The workspace folder can be called anything: both cluster scripts find the
repository relative to their own path, so the name is yours to choose, and a
test in `tests/test_chui_scripts.py` checks that.

The setup script does the things a cluster needs and a laptop does not:

- it redirects every cache into scratch **before** the first download, because
  the home directory of a CHUI account has a quota of a few hundred megabytes
  and the CUDA stack alone is about three gigabytes;
- it finds the GPU partitions with `sinfo` instead of assuming a name, and
  writes the one it found into the environment file;
- it verifies the install on a compute node through `srun`, because the login
  node has no GPU;
- it fetches the model weights **on the login node**, because the compute
  nodes have no route out to the internet. A job that tries to download a
  model it does not have dies after four minutes of retries with a message
  that names neither the node that failed nor the one that would have worked.

The fetcher keeps two questions apart, because they are asked on different
kinds of node. "Are the weights in the cache?" is asked by the batch job,
on a compute node that cannot reach the internet and that sets
`HF_HUB_OFFLINE=1` because of it, so it is answered from the local cache
alone. "Can the Hub be reached?" is asked by the setup script, on the login
node, and only when something has to be downloaded.

Asking the Hub first, on a node that cannot reach it, cost a run. The check
read `offline mode is enabled` as "the Hub is unreachable" and ended a job
whose weights were in the cache, and it made the setup script report a
working login node as a dead one and stop before the download, so a fresh
machine never fetched the weights at all. A check that asks the wrong node
learns nothing about the thing it is checking.

The transfer itself is another matter. Sixty gigabytes over a route that a
shared cluster can cut is a long time to stay connected, and the first
attempt here ended at two gigabytes out of nineteen with "your connection to
the remote server has been terminated". The Hub library keeps what it has
already fetched, so the next attempt continues from there, and the setup
script now retries the transfer instead of treating a cut connection as a
dead machine. Two things make it steadier: running it detached, so that a
closed shell cannot end it, and a Hugging Face token, because an anonymous
download is rate limited and a throttled one is likelier to be cut. The
token is exported in the shell and never written to the repository.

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

### Every later run

Only the first run needs the clone. After that the repository is pulled, the
setup script is run again, the job is submitted and the result is read back.
The order matters, and it is the same on every run:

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

# 5. turn the measurements into the cost table
./scripts/analyze.sh --metrics ~/scratch/mediafactory/runs/chui-<date>/metrics.json
```

`git pull` comes first on purpose, so that the scripts which run are the ones
that were just pulled. The weights are in place before the job is submitted,
because the job checks them in its preflight and a compute node cannot fetch
them. The setup script is safe to run again, which matters because a run is
repeated more than once:

- the conda environment on scratch is **reused**, not rebuilt. The
  `rm -rf` of the environment is behind `--recreate` and does not happen by
  default;
- the `runs` and `logs` links into the repository are re-pointed only when
  they point somewhere else, and the directory they point at is never
  touched, so the previous run's outputs survive;
- the weights are checked against the cache rather than downloaded again, and
  the home directory caches are cleared by the script itself, so the
  `rm -rf ~/.cache/pip ~/.conda/pkgs` of the troubleshooting table is not
  needed here.

`--no-gpu-check` skips the `srun` verification, which asks for a compute node
and therefore queues for one. It is worth skipping on a later run, where the
environment has not changed, and worth keeping on the first one. The switch
also has an environment equivalent, `SKIP_GPU_CHECK=1`, and the two are the
same thing.
Nothing has to be sourced by hand. The batch job reads
`~/scratch/mediafactory/chui_env.sh` itself, which is why it knows where the
environment and the caches are. Sourcing the file is only needed to run
`scripts/fetch_weights.py` or `mediagen` by hand on the login node.

The scripts keep their executable bit in git, so a `git pull` does not need
a `chmod` afterwards.

### How the job finds the repository

Slurm copies the batch script into its own spool directory and runs it from
there, so the path of the script is not the path of the checkout. A script
that looks for the checkout by its own path finds the spool directory
instead, and the job is then handed a records path of `/data/origins.csv`
because the repository is part of the path. That is what happened to the
first job that reached the GPU on this cluster: it allocated both L40S
cards, reported them, and failed in its first minute on a path that had
nothing to do with the model.

Two other places know the answer, and the job uses both. Slurm records the
directory the job was submitted from in `SLURM_SUBMIT_DIR`, and the setup
script writes the path of the checkout into the environment file, which the
job reads before it looks. A candidate is only accepted when it holds the
files the pipeline reads, so a directory that merely has the right name is
never mistaken for the repository. Submitting the job from the checkout
therefore works, and so does running it from anywhere else as long as the
environment file is there.

### A node without a usable GPU

A shared cluster keeps its broken nodes in the pool. One of them, hpc-icolo-09,
reported no devices to nvidia-smi while Slurm counted a card on it, and a job
that landed there died in its first minute. The same node was picked again by
the next submission.

Two things came out of it. The job now ends where nvidia-smi answers, rather
than ninety seconds later inside the first stage where PyTorch reports the
same fact in a form that names neither the node nor the reason, and the
failure prints what the allocation said, what the environment said and what
the node exposed, because a card that Slurm counted and a card the driver
cannot open look the same from the outside.

And the job submits itself again, without that node. The nodes that have
failed this way are kept in `broken_nodes` on scratch and are left out of
every later submission, so the second attempt of a chain does not land on the
node that broke the first one. The chain is capped at three attempts, so a
cluster where nothing works stops instead of looping.

The setup script reads the same file, so it prints the command that skips
the node, ready to be copied:

```
  # the nodes below could not see their own card, so they are left out
  #   hpc-icolo-09
  # sbatch --exclude=hpc-icolo-09 scripts/run_pipeline_chui.sh
```

### Where the weights are

They are on scratch, not in the home directory, and they are stored once and
shared by every run rather than copied per run. The path is in the
environment file, so it does not have to be remembered:

```bash
source ~/scratch/mediafactory/chui_env.sh
echo "$HUGGINGFACE_HUB_CACHE"        # .../scratch/mediafactory/cache/huggingface/hub
ls -1 "$HUGGINGFACE_HUB_CACHE"       # the two model folders
du -sh "$HUGGINGFACE_HUB_CACHE"/*    # how much each one took
```

The bytes live in `blobs/` and the model folders hold symlinks into it, so a
model folder measures far less than the model is worth. The whole cache is
what the line `du -sh "$HUGGINGFACE_HUB_CACHE"` gives, and on this cluster it
is about fifty gigabytes for the two models.

### The partitions

Every partition on the cluster carries L40S cards, and they differ only in
the wall clock they allow. This is the table the cluster reports, and the
setup script prints it and checks the job's request against it:

| Partition | Nodes | Wall clock | GPUs per node |
| --- | ---: | --- | --- |
| `test` | 3, 1, 8 | 1 minute | 1 shared, or 2 exclusive |
| `debug` | 3, 1, 8 | 30 minutes | 1 shared, or 2 exclusive |
| `gpu1` | 3, 1, 8 | 1 day | 1 shared, or 2 exclusive |
| `normal` (the default) | 3, 1, 8 | 1 day | 1 shared, or 2 exclusive |
| `gpulong` | 3, 1, 8 | 4 days | 1 shared, or 2 exclusive |
| `cpulong` | 3, 1, 8 | 8 days | 1 shared, or 2 exclusive |

The batch job asks `gpulong` for eight hours, which fits inside every one of
the day-long and longer partitions. Slurm refuses a request that is larger
than the partition allows, and clamps one that is close, and a job that is
killed at the limit leaves an incomplete run behind, so the setup script
compares the two before the run starts and says so if they do not fit.

Two details in that table are traps worth knowing about. Slurm marks the
default partition with a trailing asterisk, and the asterisk is part of the
field, so `normal*` has to be trimmed before it can be used as a partition
name. And a limit under a day is written `MM:SS`, not `HH:MM:SS`, so
`30:00` on the debug partition is thirty minutes and not half an hour in
seconds. The scripts handle both, and `tests/test_chui_scripts.py` pins them
against the real table.

There is a third one, and it cost a run. **This cluster's `sinfo` prints a
header line above its rows**, and the header names the columns rather than
holding values. A check that read the first line of `sinfo -o '%G'` therefore
read the word `GRES`, decided the partition had no GPU in it, and ended a job
that had two L40S cards on it. Two things changed because of it. Everything
the scripts need to know about a partition now comes from `scontrol`, whose
output is `Name=value` pairs and has no header, and the resources check
**warns instead of ending the run**: the authoritative answer to whether
there is a GPU here is `nvidia-smi`, which has already run by that point and
said there were two. A scheduling query that cannot be parsed is not a
reason to kill a job that is demonstrably working.

The job script also checks that the partition it landed on has a GPU in it
before it uses it, and the setup script's partition choice can be overridden
with `VERIFY_PARTITION=<name>`.

The job script then checks all of that before it allocates the GPU: the
environment, the packages, and the weights cache. Each stage writes its
timings next to the assets it produced, so a job that hits the wall clock can
be submitted again and picks up where it stopped. The metrics file is merged
across the stages, so after the last stage it describes the whole run.

### What the cluster facts change in the cost model

| Number | Nebius Job on an H100 | KENET Slurm job on an L40S |
| --- | --- | --- |
| Startup | 157.7 s: the machine starts and the container pulls the image | 105 s and 423 s: there is no image to pull, so what is left is reading the environment off the shared filesystem |
| Weight download | 1,046 s for the clip model | None: the weights were fetched on the login node. The 147.6 s and 171.5 s of load are the weights being read into GPU memory, not a download |
| Cost basis | The Nebius rate for an H100 | The Nebius rate for a comparable GPU, an L40S |

The course asks for a run on someone else's GPU to be costed at the rate of a
comparable GPU in Nebius AI Cloud, so the L40S run is priced at the
`gpu-l40s-a` rate and the dollar figures are an estimate against a published
price rather than an invoice. The breakeven against fal.ai's $0.15 is
computed from your own measured median and load times, so the number in your
submission is yours and not the course's.

The queue time is reported but not costed: waiting for a node is not using
one. It is worth having though, and the run of 29 November 2026 shows what it
is worth: the job was submitted at 11:25 and started at 16:04, so it waited
**4 hours and 39 minutes** for a node. The job could not report that itself,
because this cluster answers a submit time of zero, and the accounting
database has it:

```bash
sacct -j <jobid> --format=JobID,Partition,AllocTRES%40,Elapsed,Submit,Start,End,MaxRSS,TotalCPU,State
```

The batch job now asks `sacct` for the submit time when its own metadata has
none, so a later run reports the wait without anyone having to go and look.
The run of 2 December 2026 was made before that fix was in the checkout it
ran, so its log says the wait cannot be reported; the accounting database
still has it. It waited **44 hours and 45 minutes**: submitted on the Monday
evening, started on the Wednesday afternoon, against 4 hours and 39 minutes
for the first run. The sixfold difference is the queue of a shared cluster
over two days, and it is the strongest argument in this document for
submitting early.

The same record says what the job actually held: 16 CPUs, one L40S, 64 GB of
memory and one node, for 36 minutes and 56 seconds on the first run and 42
minutes and 36 seconds on the second, with a peak resident memory of
**47.54 GiB** on the first and 47.51 GiB on the second, which is 74% of the
memory they asked for.

The two records do not agree on the wall clock, and the difference is three
hours. Job 63500 logged its own start at 16:04:52, which is exactly what
`sacct` reports. Job 63600 logged 13:52:24, because the node it landed on
reports UTC while the accounting database reports the cluster's local time.
Neither measurement is wrong and neither is affected, because the startup of
a run is a difference inside one job, 13:52:24 to 13:59:27 for the 423 s the
worker reported, and the wait of a run is a difference inside `sacct`. What
would be wrong is subtracting a timestamp of one source from a timestamp of
the other, which would be wrong by three hours. The card has
48 GB of VRAM and the clip model peaks at 27.89 GB of it, but the worker also
holds the weights in RAM before it moves them onto the card, so an allocation
of 48 GB would have failed. The CPU time is 2,274 seconds of the 35,456 CPU
seconds the allocation held, which is 6.4%: this is a GPU job, and the
sixteen cores are there to feed it.

### Running it again, and why a week is worth it

Two runs of the same pipeline, four days apart, are what the answers are
built from, and the second one is worth more than the first. The marginal
cost of an asset moved by 0.26% between them, so it is settled. The startup
moved by a factor of four, so it was never a single number at all, and the
answers now carry the median and the range beside it.

A third run tightens the range around the fixed cost, which is the part the
breakeven turns on, and it costs nothing but the queue wait. Nothing about
the pipeline has to change to run it again.

The run directory is named after the date, so a later run lands beside the
first one rather than over it, and the first run keeps its measurements:

```bash
cd ~/personalized-media-factory-workspace
git pull origin main
sbatch scripts/run_pipeline_chui.sh
```

Two things to know before you submit the numbers. The queue wait was four
hours and thirty-nine minutes for the run of 29 November, so a job started on
Monday may not start until Tuesday: submit early, and leave room for the
wait. And the job takes its queue time from the accounting database, so a run
made with the current checkout states the wait in its log instead of saying
that it cannot be reported. The run of 2 December was made before that fix
was in its checkout, so it has to be read out of `sacct` by hand.

To see two runs side by side, the comparison command takes both of them:

```bash
python -m mediagen compare --price-per-hour 1.35 --api-price 0.15 --runs l40s-2026-11-29=data/own_runs/chui_l40s_2026-11-29.json --runs l40s-2026-12-02=data/own_runs/chui_l40s_2026-12-02.json
```

Each run reads its own startup from its own metrics file, so the two are
priced as they were measured.

### What to write in the homework for a cluster run

| Field | What to write |
| --- | --- |
| How did you run it | A batch job. The form's closest option is Job, and a sentence saying it was a Slurm batch job on the KENET CHUI cluster rather than a Nebius Job |
| Which GPU | NVIDIA L40S, 48 GB |
| Median generation time per asset | Your measured median, from your own `metrics.json` |
| Marginal compute cost per asset | Your median time multiplied by the Nebius L40S rate |
| Per call API compared | fal.ai, `fal-ai/wan/v2.2-5b/image-to-video`, $0.15 per video, the same model |
| Self host breakeven N | The same formula, with your median time and the L40S rate |

## Capstone proposal

The template is
[projects/proposal-template.md](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/projects/proposal-template.md)
in the course repository, and it is unchanged since the commit this
repository pins. It has five sections: problem and user, input records, GPU
media models, pipeline and quality checks, and an initial budget estimate.

A filled version is already in
[capstone-proposal.md](capstone-proposal.md), built on this repository's own
measurements: the same ten origins extended to 100 records, a deterministic
ten record sample escalated to video, and a budget computed with the cost
engine rather than estimated by hand.

Two things in the template come straight from the code rather than from
prose. The model IDs, revisions and licences in section 3 are pinned in
`src/mediagen/specs.py`, so they cannot drift between the proposal and the
container. The budget in section 5 is produced by `mediagen analyze` on the
reference run.

The capstone itself is due on 15 January 2027 and is peer reviewed against
eight rubric areas. What this repository already covers, and what the later
modules add:

| Rubric area | Covered here | Later |
| --- | --- | --- |
| System | The batch path end to end: records in, media out, on Nebius Serverless AI | The agent that orchestrates it (Module 2) |
| Agent | Nothing yet | Module 2 |
| Media | Two GPU models, image and video, with assets written to object storage | Audio as the third modality |
| Cost | A cost report with a per-asset and per-run breakdown, and the price sources dated | Per accepted asset, with retries (Module 4) |
| Reliability | The run is idempotent per record and the metrics survive a restart | Resume without redoing finished work (Module 3) |
| Observability | A metrics file per run with a provenance block | A trace per record that answers why it cost and why it took that long (Module 4) |
| Reproducibility | Pinned revisions, pinned seeds, derived prompts, dated prices | The full golden set and baselines |

The capstone needs 100 image and audio records and 10 video records, so the
records file and the budget both need to grow before 15 January. That is the
natural Module 3 job.

## Cleanup and billing

A Job stops billing when it ends. A DevLab does not: it bills its disk until
you delete it. An Endpoint bills while it is `RUNNING`, idle or not.

```bash
nebius ai job list
nebius ai endpoint list
nebius ai devlab list
```

Then check **Billing -> Usage** the next day to confirm nothing is still
billing, and delete the bucket data you no longer need. This applies to
failed runs too: a Job that ended in `ERROR` still needs checking, and a
Devlab you left running keeps charging for its disk.

## Troubleshooting

| Symptom | Cause | What to do |
| --- | --- | --- |
| The spot price table is empty for a platform | No preemptible capacity for it in that region right now | Another region, another platform, the on-demand price, or the Capacity dashboard |
| Job stuck in `PROVISIONING`, then `ERROR` with `NotEnoughResources` | No capacity in that region | Another region, `PRICE_MODE=on-demand`, or try later |
| Job ends in `ERROR` after a while | Preempted, or a spot price moved above a pricing policy cap | Run it again, and record the new startup |
| Job fails right after `IMAGE_PULLING` | Wrong architecture, or a private image it cannot pull | Build for `linux/amd64`, or pass the registry credentials |
| `QuotaExceeded` | New accounts have small quotas | One GPU, and check your quotas |
| `CUDA out of memory` in the clip stage | The clip model on a GPU with less than 80 GB | Use an H100 or an H200 |
| The Job ends before the assets are done | The weight download plus the clips exceeded the timeout | Raise `TIMEOUT` |
| `COMPLETED` but the bucket is empty | Output written outside `/data` | Check `--out` and the `--volume` mount |
| The cost numbers look wrong | The startup was never filled in | `mediagen annotate-startup` |
| The numbers say `course-reference-run` | You are still reading the reference data | Point `--metrics` at your own metrics file |
| `Disk quota exceeded` during the cluster setup | A cache landed in the home directory | `rm -rf ~/.cache/pip ~/.conda/pkgs`, then re-run `./scripts/setup_chui.sh` |
| The cluster job fails in the first minutes with a download error | The weights were not fetched on the login node | `source <scratch>/chui_env.sh && python scripts/fetch_weights.py`, then submit again |
| The cluster job says `the driver on this node reports no usable GPU` | The card or the driver of that node is not healthy | The job submits itself again without that node. If it does not, skip the node by hand: `sbatch --exclude=<node> scripts/run_pipeline_chui.sh` |
| The stage dies with `CUDA is not available` or `CUDA unknown error` | The node had no usable GPU | Pull the current repository: the job now ends where nvidia-smi reports the problem, naming the node |
| The cluster job says `the repository could not be found` | The job was submitted from somewhere that is not the checkout, and the environment file was not readable | Submit the job from the checkout: `cd ~/personalized-media-factory-workspace && sbatch scripts/run_pipeline_chui.sh` |
| The cluster job fails on `/data/origins.csv` | The job did not find the checkout | Pull the current repository: the job now finds the checkout through Slurm's submit directory and the environment file |
| The weight transfer stops with "Your connection to the remote server has been terminated" | The cluster cut the transfer, or the shell that started it went away | Run it again: the Hub library keeps what it fetched, so the next attempt continues. Run it detached so a closed session does not end it, and follow the log |
| The cluster job says `offline mode is enabled` and ends | The cache check asked the Hub, which a compute node cannot reach | Pull the current repository: the check reads the cache and nothing else |
| The setup says `The Hugging Face Hub cannot be reached (exit 4)` | Exit 4 means the cache does not hold the weights yet | Pull the current repository: exit 4 is now reported as "not cached yet" and the fetch continues |
| The cluster job says `nvidia-smi is not available` | The job ran on a partition without a GPU | `sbatch --partition=<gpu partition> scripts/run_pipeline_chui.sh`; `scontrol show partition` lists every partition and the `Gres` it holds, without a header |
| The cluster job is killed before the clips are done | The wall clock ran out | The stages are resumable: submit the same job again and it continues |

## Where each piece of this lives

| Step | Artefact |
| --- | --- |
| The ten records and their prompts | `data/origins.csv`, `src/mediagen/records.py` |
| The container | `docker/Dockerfile`, `docker/requirements.txt` |
| The Job | `scripts/run_job.sh`, `src/mediagen/worker.py` |
| The cluster run | `scripts/setup_chui.sh`, `scripts/run_pipeline_chui.sh`, `scripts/fetch_weights.py` |
| The measurements | `src/mediagen/metrics.py`, the `metrics.json` the worker writes |
| The cost model | `src/mediagen/costs.py`, [cost-model.md](cost-model.md) |
| The live prices | `src/mediagen/spotprice.py`, `data/prices/` |
| The homework answers | [module-1-homework.md](module-1-homework.md), `docs/homework-answers.generated.md` |
| The capstone proposal | [capstone-proposal.md](capstone-proposal.md) |
| The learning in public drafts | [learning-in-public.md](learning-in-public.md) |
| The repository house rules | `data/house-rules.json`, `mediagen verify` |
