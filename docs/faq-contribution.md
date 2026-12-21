# The FAQ contribution for this module

The submission form asks for a "FAQ contribution PR or issue URL", and the
link that was in the form, <https://github.com/DataTalksClub/faq/issues/281>,
is an issue opened by another user about a hybrid search setup in the
`llm-zoomcamp` course. It is closed and it is not a contribution to this
course's FAQ, so it should not be linked.

**The issue has been opened:** <https://github.com/DataTalksClub/faq/issues/630>,
"How do I cost a generative media run on a shared HPC cluster instead of
Nebius?", opened on 21 December 2026 and in review. That is the URL that
goes into the submission form, and the text below is what it carries.

A new FAQ entry is an **issue**, not a hand written file. The FAQ repository
asks for a proposal through a template, and the bot behind it drafts the
entry and a maintainer reviews it:

<https://github.com/DataTalksClub/faq/issues/new?template=faq-proposal.yml>

The proposal below is written from this project's own runs, so it is a
contribution that only someone who has run the pipeline on a cluster can
make. Open the link, pick the course, paste the question and the answer, tick
the two required boxes, and put the URL of the issue you opened into the
homework form.

## Course

`production-ai-agents-generative-media`

## Question

```text
How do I cost a generative media run on a shared HPC cluster instead of Nebius?
```

## Answer

```text
You can run the Module 1 pipeline as a Slurm batch job on any cluster that
gives you a GPU, and you cost it at the rate of a comparable GPU in Nebius AI
Cloud, not at your own electricity or rental cost.

What fits is decided by the card. Wan2.2-I2V-A14B needs at least 80 GB of
VRAM, so it runs on an H100 or an H200 and never on a 48 GB card. On a 48 GB
card the clip model becomes Wan2.2-TI2V-5B, which the course measured on an
L40S at 157.49 s per clip and a 27.89 GB peak
(https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/01-consistent-media-generation-on-serverless-gpus/01-landscape.md).
fal.ai sells that same model at $0.15 per video, so the comparison against a
per call API stays a model comparison and not a quality comparison.

I measured it on the KENET CHUI cluster: one Slurm batch job, one NVIDIA
L40S, one startup, one model load per model and ten animations in one job.
Two runs four days apart gave a median clip of 186.7 s, a marginal cost of
$0.0700 per asset at the $1.35 per GPU hour L40S rate, and a breakeven of 2
assets per run against the $0.15 endpoint, against 15 for the H100 path. The
load of the clip model into GPU memory is what the breakeven turns on, and
the course does not publish it for this model on this card; my two runs
measured 147.6 s and 171.5 s.

Three things cost me a run or a wrong number, so they are worth knowing
before you submit:

- Read the partition table with `scontrol show partition`, not `sinfo`.
  This cluster's `sinfo` prints a header line above its rows, and a check
  that reads the first line reads the header, decides the partition has no
  GPU in it and ends a job whose card `nvidia-smi` has already reported.
- Fetch the model weights on the login node. The compute nodes have no route
  out to the internet, so a job that tries to download them fails in its
  first minutes.
- The startup of a run is the time from the job starting to the worker being
  launched, and on a shared cluster it is mostly the cost of a cold
  filesystem cache: my two runs measured 105 s and 423 s of startup for the
  same pipeline, and the marginal cost barely moved. Take the median of
  several runs rather than quoting one.

The metrics file the job writes has the same schema as the Nebius one, so the
same cost engine reads either, and the analysis is the same command with the
file of your run.
```

## Checklist

- [x] I have searched existing FAQs and this question is not already answered
- [x] The answer provides accurate, helpful information
- [x] I have included any relevant code examples or links

The question is not one of the five entries already in `cost-and-gpus`: those
cover whether you need your own GPU, being locked into Nebius, special
hardware or Docker, the Builder Program review, and the cost of the course
itself. None of them answers how to run and cost a batch job on a shared
cluster.

## What to put in the homework form

| Field | Value |
| --- | --- |
| FAQ contribution PR or issue URL | <https://github.com/DataTalksClub/faq/issues/630> |

The issue is open and in review. A proposal is read by a maintainer, so
the URL is worth having in hand before the deadline rather than on it.
