# Learning in public

The course asks for a short post about the asset and the idea behind it, with
`@DataTalksClub` and `@Nebius` tagged. Drafts for three channels.

Everything published should carry the provenance note. The numbers below are
from this project's own run, on one NVIDIA L40S on a national HPC cluster, and
saying which GPU and which card the money was spent on is more interesting
than claiming otherwise.

## The provenance line to include

```text
Timing and cost figures are from my own run on the KENET CHUI cluster, one
NVIDIA L40S, ten origins, re-derived with my own cost engine; the engine
reproduces the course's published breakevens on three GPUs. The dollar
figures use Nebius's published rate for the same card, because a shared
cluster has no price list of its own.
```

## LinkedIn

```text
Completed Module 1 of Production AI Agents for Generative Media.

I am building "Living Origin Cards" for a Kenyan specialty coffee roaster: for
each coffee origin, a painterly illustration of where the cherry grew, animated
into a 5 second silent loop for social. I picked it because origin storytelling
is how a small roaster sells a commodity, and because 200 origins is a batch
problem, not an image problem.

The run: Wan2.2 image-to-video on one NVIDIA L40S, as a single Slurm job on a
national HPC cluster. One startup, one model load, ten animations, and the job
releases the node when it is done.

  186.7 s  median generation time per asset
  $0.0700  marginal compute cost per asset
  $0.15    what fal.ai charges per call for the same model
  2        assets per run before self hosting beats the API

The part I did not expect: the breakeven is decided by the fixed cost, not the
marginal one, and on a shared cluster the fixed cost is almost nothing. There
is no 126 GB weight download when the weights are already on the filesystem.
What is left is the load of the model into GPU memory, and the course does not
publish that number for this model on this card, so I measured it: 147.6 s
on the first run and 171.5 s on the second. That one measurement is what turns
a range into "2 assets per run".

I ran it twice, four days apart, and that turned into the finding I did not
expect at all. The ten clips came out byte for byte identical, because the
seeds are fixed. The cost of an asset moved by 0.26%. The cost of the run
moved by a factor of two: the second job read the environment from the shared
filesystem with a cold cache, so it spent 423 s starting up against 105 s. On
a shared cluster, what the machine did before your job arrived is part of
what your job costs.

The same ten origins cost $2.59 on a serverless H100. These cost $0.83 on
the warm run and $0.96 on the cold one, on a card that is more than three
times cheaper per hour. The first waited 4 hours and 39 minutes for a node
and the second waited 44 hours and 45 minutes, and neither wait is billed
and neither is in the cost.

Code, the measurements and the full cost model:
https://github.com/OumaCavin/personalized-media-factory

@DataTalksClub @Nebius
```

## X

```text
Module 1 of Production AI Agents for Generative Media is done.

Ten Kenyan coffee origins, ten animated origin cards, one Slurm job on one
NVIDIA L40S on a national HPC cluster.

186.7 s per card. $0.0700 each in marginal compute. A per-call API charges
$0.15 for the same model, so self hosting pays off from 2 cards per run.

The fixed cost decides that number, not the marginal one, and the course does
not publish the model load time for this card, so I measured it: 147.6 s and
171.5 s in two runs.

https://github.com/OumaCavin/personalized-media-factory

@DataTalksClub @Nebius
```

## Short form, for a comment or a Slack message

```text
Module 1 done. Built "Living Origin Cards": an illustration plus a 5 second
loop per Kenyan coffee origin, Wan2.2 image-to-video on one NVIDIA L40S as a
Slurm job on a shared HPC cluster. 186.7 s per asset, $0.0700 marginal cost,
$0.15 for the same model per call on fal.ai, so self hosting breaks even at 2
cards per run. Cost model and code:
https://github.com/OumaCavin/personalized-media-factory
```

## Details you may want to pull out, one per post

- **The load time is the answer.** 147.566 s and 171.537 s to load the clip
  model into GPU memory on an L40S, in two runs four days apart. The course
  publishes a time per clip for this card and not the load, and the load is
  what the breakeven turns on.
- **The fixed cost nearly disappears on a shared cluster.** 424 s of fixed time
  against 1,203.7 s on Nebius, because the weights are already on the
  filesystem and there is no machine to start.
- **The cache is part of the cost.** The second run spent 423 s starting up
  against the 105 s of the first, because importing torch read the
  environment from the shared filesystem with a cold cache. The ten clips
  were byte for byte identical, and the marginal cost moved by 0.26%, so the
  whole difference was in the machine and none of it in the work.
- **The wait is not the cost.** The first run queued for 4 hours and 39
  minutes and the second for 44 hours and 45 minutes. Neither is billed,
  neither is in `F`, and both are the reason a batch of ten is worth more
  than ten single assets, and the reason the form is worth filling in
  before the job is submitted.
- **The memory is the limit, not the card.** The clip model peaks at 27.89 GB
  of VRAM, but the worker holds the weights in RAM first, and the job peaked
  at 47.54 GiB of the 64 GB it asked for. An allocation of 48 GB would have
  failed.
- **One asset in ten came out wrong.** Sana composed one origin in portrait
  inside a square canvas and the crop kept the padding, so that one card has
  black bars down both sides. It is in the repository with the other nine and
  it is called out rather than quietly fixed.

## Module 2: the agent

The Module 2 post is about the agent, and the course's own template for it
is in the homework instructions:

@@@text
Completed Module 2 of Production AI Agents for Generative Media!

I gave an agent its own GPU: it starts a serverless Endpoint, generates an image and stops it,
or runs a Job that makes several images and stops by itself. One image from a Job cost $<X>.

Then a separate judge checks each image against a brief before anything is kept.
On my own idea, the judge <caught / missed>: <one thing>.

My code: <LINK>

@DataTalksClub @Nebius
@@@

This project runs the GPU on a national HPC cluster instead of on Nebius, so
the endpoint is a Slurm job that holds an L40S open until the agent stops it,
and the Job is a Slurm job that makes the four options in one GPU start and
ends by itself. The post says so, because the cost of an image then depends
on the price of a comparable GPU in AI Cloud rather than on a rate card, and
saying which is which is more interesting than claiming otherwise.

The numbers to fill in are in @@docs/homework-2-answers.generated.md@@, and
they come from a run rather than from a prose.

### LinkedIn

@@@text
Completed Module 2 of Production AI Agents for Generative Media!

I gave an agent its own GPU. The agent starts it, asks it for images and
stops it, and it decides that for itself: start, generate, stop. The GPU is
a Slurm job on a national HPC cluster, one NVIDIA L40S, so the "endpoint" is
a job that holds the card open until the agent stops it, and the "Job" is a
job that makes four keyframe options in one GPU start and then ends.

  3         tool calls the agent made
  4         keyframe options the Job made
  $0.03     what one image of that Job cost
  2/3       test images the judge passed with the short brief
  15/15     verdicts of the judge that matched the reference

Most of a Job is the start and the model load, not the images: the course
measured 210 s for a Job that made four options in 8 s of generation. That
is why the agent asks for four options in one call and not one option four
times.

Then a separate judge checks every keyframe against the brief before
anything expensive happens. The judge is a different model, on purpose, and
it is pinned: a fallback would mean a verdict came from a model that was not
being measured. The rules are in the tool code and not in the prompt: at most
four prompts per call, at most two batches per card, one review per image,
and no video from a keyframe that did not get a PASS. A keyframe that breaks
the brief never becomes a 5 second clip.

On my own idea, the judge <caught / missed>: <one thing>.

My code: https://github.com/OumaCavin/personalized-media-factory

@DataTalksClub @Nebius
@@@

### X

@@@text
Module 2 of Production AI Agents for Generative Media is done.

I gave an agent a GPU and let it decide when to have one: it starts it,
asks for images and stops it. On a national HPC cluster the GPU is a Slurm
job, so the endpoint is a job that holds the card open and the Job is a job
that makes four keyframe options in one start.

<$X> per image, and most of that is the start and the model load rather than
the image.

A separate judge model checks each keyframe against the brief before the
expensive step starts, and the rules live in the tool code: no video from a
keyframe that did not get a PASS.

https://github.com/OumaCavin/personalized-media-factory

@DataTalksClub @Nebius
@@@

### Short form

@@@text
Module 2 done. Gave an agent its own GPU: it starts it, asks it for images
and stops it. On a national HPC cluster the GPU is a Slurm job, so the
endpoint is a job that holds the card open and the Job makes four keyframe
options in one GPU start. A separate pinned judge model checks every
keyframe against the brief, and no video starts without a PASS. Code:
https://github.com/OumaCavin/personalized-media-factory
@@@

### The links to collect for Module 2

1. The generated answers, @@docs/homework-2-answers.generated.md@@.
2. The gallery of the keyframe options with the verdict of the judge on
   each one.
3. The post about what the judge caught, or missed, on your own idea.
4. The post about the cost of one image, and how much of it is the start.

## Rules

- Tag `@DataTalksClub` and `@Nebius`.
- No credentials, no Endpoint tokens, no bucket keys, and no run IDs that are
  still billing. Stop or delete every Endpoint, Job and DevLab first, then
  check Billing to Usage the next day to confirm nothing is still billing.
- The cluster has no Endpoint to stop and no bucket to empty, but the run
  directory on scratch holds the ten clips and can be deleted when they are no
  longer wanted.
- Post after the cleanup, not before.

## Useful progress links to collect

The submission form takes up to seven public links. These are the ones worth
posting as they happen:

1. The repository, once the first commit is pushed.
2. The generated cost table, `docs/homework-answers.generated.md`.
3. A short post with the cost-versus-batch-size curve.
4. A post on the spot price versus regular price comparison.
5. A post on the `F / N + c` model applied to a model I did not measure.
6. The cross-check that my engine reproduces the published breakevens.
7. The contact sheet of the ten cards, `data/own_runs/assets/contact-sheet.png`,
   and the post about the load time that the course does not publish.
