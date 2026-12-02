# The cost model

How much does one animated origin card cost, and when is it cheaper to rent a
GPU than to pay a per call API? This document is the whole derivation. Every
figure in it is produced by `scripts/analyze.sh` from the files in `data/`, and
the test suite checks the engine against published results before it is used
for anything new.

## The shape of the problem

A run has two kinds of cost and they behave completely differently.

```text
cost of one asset in a run of N assets  =  F / N  +  c
```

`F` is the fixed part, paid once per run: the machine starts, the container is
pulled, the model weights are downloaded and loaded. It does not care how many
assets the run makes, so spread over `N` assets it contributes `F / N` to each
one.

`c` is the marginal part, paid once per asset: the generation itself. It is the
same for asset 1 and asset 10,000.

Three things get confused with each other, so they are worth naming:

| Term | What it actually is | Measured as |
| --- | --- | --- |
| Startup | Creating the Job until the container is running | Job `created_at` to `started_at` |
| Load | Getting the weights into GPU memory | wall clock around `from_pretrained` |
| Readiness | The server answering requests | `GET /v1/models` returning a model list |

Startup is not visible to the worker: the worker is inside the container and
the Job is outside it. It is measured from the Job metadata afterwards and
added to the run with `mediagen annotate-startup`. In the course's own cost
tables it is **157.7 s**, measured by the course authors on one H100 Job on
2026-11-14. Every run of this project carries the startup it measured
itself, and where several runs are analysed together the startup is the
median of them, because one run is one sample of a quantity the cluster
decides.

## The numbers for one run

Ten origins, one H100, one Job. The clip stage is the asset, because it is
what the per call API also sells.

| Quantity | Value | Where it comes from |
| --- | ---: | --- |
| Startup | 157.7 s | `data/reference_runs/course_startup_h100_2026-11-14.json` |
| Clip model load | 1,045.976 s | `course_h100_20kids_2026-11-14.json`, step `clip` |
| Median clip | 76.675 s | same file, step `clip` |
| Median illustration | 0.784 s | same file, step `illustration` |
| Median CPU step | 0.361 s | same file, step `card` |
| H100 regular price | $4.50 per GPU hour | `data/prices/nebius_2026-11-23.json` |
| H100 live spot price | $0.79 per GPU hour | same file, read 2026-11-23 04:11 UTC |
| fal.ai 480p rate | $0.04 per video second | `data/prices/per_call_api_2026-11-29.json` |
| Video length | 81 frames / 16 fps = 5.0625 s | `mediagen.specs.VIDEO_SETTINGS` |

Derived at the regular price:

```text
c = 76.675 s x $4.50 / 3600        = $0.095844 per asset
F = (157.7 + 1045.976) s x $4.50 / 3600 = $1.504595 per run
```

| Assets per run | 1 | 10 | 100 | 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Cost per asset | $1.6004 | $0.2463 | $0.1109 | $0.0973 |
| Fixed part as a share | 94.0% | 61.1% | 13.6% | 1.5% |

The shape of that curve is the lesson. At N = 10 the fixed part is most of the
bill and the only thing worth attacking is the weight download. At N = 1,000
the fixed part is noise and the only thing worth attacking is the generation
time. **The optimisation target inverts.** A team that spends its time making
the model faster before it has solved the download has optimised the wrong
term for its batch size.

## The breakeven against a per call API

fal.ai sells the same model at the same resolution:
`fal-ai/wan/v2.2-a14b/image-to-video`, $0.04 per video second at 480p, 16
frames counted as one second. One clip is 5.0625 video seconds, so **$0.2025
per clip**.

```text
breakeven N = ceil( F / (p - c) )
            = ceil( $1.504595 / ($0.2025 - $0.095844) )
            = ceil(14.11)
            = 15 assets per run
```

| H100 price | `c` per asset | `F` per run | Breakeven N |
| --- | ---: | ---: | ---: |
| $4.50 regular (on demand) | $0.0958 | $1.5046 | **15** |
| $2.07 spot snapshot, 2026-11-14 | $0.0441 | $0.6921 | **5** |
| $0.79 live spot price, 2026-11-23 | $0.0168 | $0.2641 | **2** |

Two things fall out of that table, and both are counter-intuitive.

**The breakeven is set by `F`, not by `c`.** Moving from the regular price to
the spot price cuts `F` by 54%, and the breakeven falls from 15 to 5, because
the API price and the marginal cost barely move relative to the fixed part.
Making the model twice as fast halves `c`, from $0.0958 to $0.0479, and takes
the breakeven from 15 to 10. Taking the weight download away instead leaves
only the 157.7 s startup, $0.197 of fixed cost, and takes the breakeven to 2.
**Caching the weights moves it a lot; a faster model does not.**

**The same workload has three defensible answers.** The breakeven is not a
property of the model, it is a property of the model at a price at a batch
size. Spot prices are dynamic, they can change every 15 minutes, and they are
not capped above the regular price, so any published breakeven is a projection
against a dated snapshot. Use regular prices to compare and plan, and Billing
to Usage to find out what a run actually cost.

## Cross-checks

The engine was checked against results the course published, on three different
GPUs, before being used for anything here.

| GPU | Regular price | Median clip | Breakeven, this engine | Breakeven, published |
| --- | ---: | ---: | ---: | ---: |
| H100 | $4.50 | 76.7 s | 15 | 15 |
| H200 | $5.40 | 74.6 s | 12 | 12 |
| RTX PRO 6000 | $1.80 | 123.6 s | 3 | 3 |

It also reproduces the published $0.10 per clip at N = 200 on an H100, and the
published run cost of about $2.60 for ten cards at the regular price and about
$1.20 at the spot snapshot. These are in `tests/test_costs.py`, and they run on
a laptop in under a second.

## The same work on three GPUs

Cost per asset is price times time, so the cheapest GPU is not the fastest one.

| GPU | Price/h | Median clip | Load | `c` per asset | `F` per run | Cost at N = 20 | Breakeven N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | $4.50 | 76.7 s | 1,046.0 s | $0.0958 | $1.5046 | $0.1711 | 15 |
| H200 | $5.40 | 74.6 s | 533.9 s | $0.1119 | $1.0373 | $0.1637 | 12 |
| RTX PRO 6000 | $1.80 | 123.6 s | 531.3 s | $0.0618 | $0.3445 | $0.0790 | 3 |

The RTX PRO 6000 is 1.6x slower per clip than the H100 and 2.5x cheaper per
hour, so its clip is 54% cheaper at N = 20, and it breaks even three times
faster. The H200 is the fastest per clip and the most expensive per hour, and
it is beaten at small batches. Its advantage only shows up at large batches,
where the fixed part stops mattering and the marginal cost decides.

Reproduce it:

```bash
python -m mediagen compare \
  --runs gpu-h100-sxm=data/reference_runs/course_h100_20kids_2026-11-14.json \
  --runs gpu-h200-sxm=data/reference_runs/course_h200_20kids_2026-11-14.json \
  --runs gpu-rtx6000-a=data/reference_runs/course_rtxpro6000_20kids_2026-11-14.json \
  --startup-s 157.7
```

## The same pipeline on a 48 GB GPU

The H100 numbers above are the course's measured run. A 48 GB card changes
the arithmetic, because the model that fits on one is a different model with
a different per call price.

| Quantity | H100 path | 48 GB path |
| --- | --- | --- |
| Clip model | `Wan2.2-I2V-A14B-Diffusers`, 27B, needs 80 GB | `Wan2.2-TI2V-5B-Diffusers`, 5B, 27.89 GB peak |
| Clip length | 81 frames at 16 fps, 5.06 s | 121 frames at 24 fps, 5.04 s |
| Median clip | 76.675 s | 186.7 s (own runs; the course published 157.49 s) |
| Per call API | `fal-ai/wan/v2.2-a14b/image-to-video`, $0.2025 | `fal-ai/wan/v2.2-5b/image-to-video`, **$0.15 flat** |

The A14B model asks for at least 80 GB of VRAM, so it never fits a 48 GB
card. The TI2V-5B model does fit, and fal.ai sells the same model as a per
call endpoint at $0.15 for a whole clip, so the comparison stays a model
comparison rather than a quality comparison. The 5.04 s clip is inside the
endpoint's 161 frame limit.

The per asset marginal cost at the L40S on demand price, from the own runs on
the KENET CHUI cluster:

```text
c = 186.676 s x $1.35 / 3600        = $0.070003 per asset
c = 186.676 s x $1.5484 / 3600      = $0.080291 per asset
```

The clip takes more than twice as long as on the H100, 186.7 s against
76.675 s, and still costs **less** per asset than the H100's $0.095844,
because the L40S is more than three times cheaper per GPU hour. Speed is not
the thing to look at: price times time is.

The fixed cost is where the two paths really separate. On Nebius it was
1,203.7 s, made of a 157.7 s startup and a 1,046 s weight download. On a
shared cluster the weights are already on the filesystem, so the download is
gone and what is left in `F` is the startup and the load of the weights into
GPU memory.

**The load time was the one input the course does not publish for this model
on this card**, and the runs that measure it are the runs that produce the
breakeven to submit. The own runs measured it:

| Quantity | Median of two runs | The two runs |
| --- | ---: | --- |
| Startup, job started to worker launched | 264 s | 105 s and 423 s |
| Load of the Sana illustration model | 60.322 s | 62.406 s and 58.237 s |
| Load of the clip model into GPU memory | 159.552 s | 147.566 s and 171.537 s |
| Median clip | 186.7 s | 186.305 s and 186.781 s |

The median of two runs is the answer, because one run is one sample of a
quantity the cluster decides. The median is taken over the twenty
measurements of the two runs, so it is the same statistic the course uses on
a single run. The two runs are four days apart and on two different nodes,
and they agree on the marginal cost to within 0.26% while disagreeing on the
startup by a factor of four: the second run read the environment from the
shared filesystem with a cold cache, and importing torch took 373 s instead
of 27 s. **The cost of a run on a shared cluster is
decided by how warm the filesystem cache is, and the cost of an asset is
not.** The ten clips of the two runs are byte for byte the same, because the
seeds are fixed, so all of the difference is in the machine and none of it is
in the work.

The startup of the first run is also the number that is easiest to get
wrong. That run directory was written by three jobs and the last of them,
job 63564, skipped every stage, but it still rewrote the metrics file with
its own startup of 93 s. The difference is 12 s out of 252.566 s of fixed
time, so the breakeven is 2 assets either way, but the file in
`data/own_runs/` carries the 105 s and the raw file the job wrote is kept
next to it, byte for byte, so the difference is visible rather than silent.

so `F` is 423.552 s of fixed time, the median startup and the median load:

```text
F = (264 s + 159.552 s) x $1.35 / 3600      = $0.158832 per run
F = (264 s + 159.552 s) x $1.5484 / 3600    = $0.182174 per run
```

| N assets per run | Cost per asset at $1.35/h | Cost per asset at $1.5484/h |
| ---: | ---: | ---: |
| 1 | $0.228835 | $0.262466 |
| 10 | $0.085887 | $0.098509 |
| 100 | $0.071592 | $0.082113 |
| 1000 | $0.070162 | $0.080474 |

**The breakeven is 2 assets per run at $1.35 and 3 at $1.5484.** Read that
against the question the H100 table raises one section earlier, where the
optimisation target inverts with the batch size. Here the fixed part is
small enough that the breakeven is two or three assets whatever the load
time, because the API price of $0.15 is more than twice the marginal cost of
$0.070003. **A shared cluster with warm weights beats the per call API from
the second asset, and the batch size stops being the thing that decides it.**

Before the own runs, that section could only give a range, because the load
time was unknown: a table of breakevens against plausible loads of 120 s,
300 s and 600 s. The range was wide enough to matter, and it turned on the
difference between one asset and four. The measurements closed it.

Two cautions on those figures. The load time had to be measured, and the
figures above are from the runs in `data/own_runs/`, not from the course's
published data. And the dollar figures use the published Nebius rate for a
comparable GPU, which is what the course asks for on a run that is not on
Nebius, not an invoice.

The L40S on demand price is quoted twice by Nebius: $1.35 in the per platform
compute pricing table and "from $1.55" on the marketing price list. The
course's own lesson quotes $1.5484 per hour, read on 11 November 2026. Both
are in the tables above because the difference moves the cost per asset, and
at the lower preemptible rate the breakeven falls to a single asset.

The whole run is 2,216 s of node time on the first run and 2,556 s on the
second, which is what the cluster's accounting recorded for jobs 63500 and
63600: 0.6156 and 0.7100 node hours. At $1.35 per GPU hour that is $0.83 and
$0.96 for the ten origins, a median of $0.89. The first job also waited 4
hours and 39 minutes for its node before it started, and that wait is not in
the figure: waiting for a node is not using one.

## What the projection leaves out

Every number above is a projection from measured times and a published price.
What a run actually cost is in Billing to Usage. The gaps are:

- **The container disk.** It bills alongside the GPU. A 500 GB disk is about
  $0.05 per hour, around 1% of an H100 at the regular price.
- **The warm up.** The first asset of each model is several times slower than
  the rest. It is paid once per run, and it is one reason the median is the
  right statistic for the per asset time.
- **The wait for a node.** The own runs waited 4 hours and 39 minutes and 44
  hours and 45 minutes for their nodes. Neither wait is billed as GPU time
  and neither is in the fixed cost, but both are in the schedule, and they
  are why a batch of ten is worth more than ten single assets, and why the
  form is worth filling in before the job is submitted.
- **The cache.** The second own run started with a cold filesystem cache, and
  its startup was four times the first one's. Nothing about the model, the
  code or the records changed, and the ten clips came out byte for byte the
  same, so this belongs in the list of what a projection does not carry: on a
  shared cluster, what the machine did before your job arrived is part of
  what your job costs.
- **Everything around the run.** Failed runs, retries, engineering time, bucket
  storage and egress, and the difference in quality against an API. Each of
  these makes self hosting look cheaper than it is.
- **Interruption.** A preemptible Job that is preempted ends in `ERROR` and is
  not retried. The rerun pays the startup and the 1,046 s weight load again,
  and starts again from the first origin.
- **Spot prices move.** A projection against a snapshot is not a prediction of
  what the run paid, and a spot price can rise above the regular price during
  a run unless a pricing policy caps it.

## Region and price volatility

Every price in this document is for a **platform in a region**, and a spot
price is a moving target. Two facts make this more than a footnote.

First, spot prices differ by region for the same GPU, and a platform only
publishes a price when there is preemptible capacity for it. On 23 November
2026 the H100 published a price only in eu-north1, the H200 published prices in
eu-north1, eu-north2, eu-west1 and us-central1, and the L40S published none at
all because its preemptible rate is flat rather than dynamic.

Second, the same price moves within a day. The H100 in eu-north1 was $0.79
per GPU hour at 04:11 UTC and $2.37 at 20:57 UTC on 23 November 2026. Nothing
about the model, the code or the run changed, and yet:

| H100 price in eu-north1 | `c` per asset | `F` per run | Breakeven N | Run cost, 10 assets |
| --- | ---: | ---: | ---: | ---: |
| $0.79 at 04:11 UTC | $0.0168 | $0.2641 | 2 | $0.45 |
| $2.37 at 20:57 UTC | $0.0505 | $0.7924 | 6 | $1.37 |
| $4.50 regular, fixed | $0.0958 | $1.5046 | 15 | $2.59 |

The breakeven tripled inside sixteen hours. A single published breakeven is
therefore a statement about a moment, and the honest way to quote one is with
the price, the region and the date next to it. The course team asks for
exactly that: use the rate for the Nebius GPU and region you used to project
the cost per asset at 1,000 assets.

Read the live price rather than a stored one:

```bash
python -m mediagen spot-price
python -m mediagen spot-price --platform gpu-h100-sxm --region eu-north1 \
  --metrics data/reference_runs/course_h100_20kids_2026-11-14.json --n 10
```

Two regions is also a reason the reference numbers are region-specific. The
157.7 s startup and the 1,046 s weight download were measured in eu-north1,
and the download speed to the region is inside both. Running the same Job in
another region changes them.

## The prices, and where they come from

| Source | Read | Used for |
| --- | --- | --- |
| [Compute pricing](https://docs.nebius.com/compute/resources/pricing) | 2026-11-23 | H100 $4.50, L40S $1.35 on demand; H100 spot from $0.79; L40S preemptible flat $0.65 |
| [Nebius price list](https://nebius.com/prices) | 2026-11-23 | cross check |
| [Spot price API](https://api.nebius.cloud/billing/v1alpha1/spot-price) | 2026-11-23, 04:11 UTC and 20:57 UTC | two live readings, one per region set, showing the movement |
| [Nebius console](https://console.nebius.com/) | 2026-11-23 | cheapest preemptible price per GPU type with its region |
| [fal.ai model page](https://fal.ai/models/fal-ai/wan/v2.2-a14b/image-to-video) | 2026-11-23 | $0.04 per video second at 480p |
| [fal.ai 5B model page](https://fal.ai/models/fal-ai/wan/v2.2-5b/image-to-video) | 2026-11-29 | $0.15 per video, up to 161 frames, the per call equivalent of the 48 GB path |
| [fal.ai pricing](https://fal.ai/pricing) | 2026-11-23 | $0.001 per megapixel for Sana, $0.005 for Z-Image-Turbo, $0.003 for FLUX.1 schnell |
| [Replicate pricing](https://replicate.com/pricing) | 2026-11-23 | $0.025 for FLUX.1 dev, $0.04 for FLUX1.1 pro, $3.00 per 1,000 for schnell |
| [Course lesson 01](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/01-consistent-media-generation-on-serverless-gpus/01-landscape.md) | 2026-11-11 | the L40S reference measurements: 27.89 GB peak and 157.49 s per clip for Wan2.2-TI2V-5B, and the $1.5484 per hour L40S rate |

**One conflict worth recording.** Nebius publishes the L40S on demand price
twice: $1.35 in the per platform compute pricing table and "from $1.55" on the
marketing price list. The per platform table is used here because it names
each platform and its CPU and RAM components, while the marketing list quotes
the cheapest configuration in a family and carries no date. The same split
appears in the preemptible rate: $0.65 against "from $0.74". The H100 and H200
agree on both pages.

Billing granularity: one second, priced per hour, so a run is charged for
exactly the seconds it used.

## The other comparison worth having

The illustration stage is a second, smaller comparison. fal.ai sells Sana at
$0.001 per megapixel, which at 512x512 is a fraction of a cent per image.
Self hosting that stage on an H100 costs about $0.0010 per image in marginal
terms alone, so the per call API is already at or below the marginal cost of
generating it.

This is worth stating plainly rather than hiding: **for this one stage, the
per call API is simply the better deal, and self hosting it is not a cost
saving.** The pipeline still draws its own illustrations because the clip needs
a specific first frame, because the illustration and the clip have to match,
and because producing ten of them inside one run shares a single weight
download. Whether that sharing pays for itself is exactly what the breakeven
calculation answers.

## Reproducing everything here

```bash
./scripts/analyze.sh                 # regenerate docs/homework-answers.generated.md
python -m mediagen analyze           # the clip stage at the regular price
python -m mediagen analyze --price-per-hour 0.79
python -m mediagen compare --runs ... # the GPU table
python -m pytest tests -q            # 153 tests, including the cross checks
```
