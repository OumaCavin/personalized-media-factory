# Research project: what decides the cost of a batch on a shared cluster

**Course:** Production AI Agents for Generative Media (DataTalks.Club and Nebius)
**Track:** Research · **Attempt:** 0, due 12 January 2027 (review deadline)
**Repository:** <https://github.com/OumaCavin/personalized-media-factory>

## The question and the hypothesis

**Question.** On a shared HPC cluster, what decides the cost of a batch of
generative media: the speed of the models, or the state of the machine the
job runs on?

**Hypothesis.** The fixed part of a run, the startup of the machine and the
load of the model into GPU memory, is decided by the state of the shared
filesystem, and not by the model. A pipeline that is byte for byte the
same, on the same records, with the same seeds, costs more when that cache
is cold, and the change lands on the breakeven rather than on the cost of
an asset.

**The decision this informs.** How many records a Job should carry, and
what a batch of a given size costs on this kind of machine. A factory that
chases a faster model is optimising the wrong term if the term that moves
is the one paid once per Job.

## The baseline and the comparison

| | Run A, the baseline | Run B, the comparison |
| --- | --- | --- |
| Date | 29 November 2026 | 2 December 2026 |
| Slurm job | 63500 | 63600 |
| Node | hpc-icolo-11 | hpc-icolo-01 |
| Records | the ten origins of `data/origins.csv` | the same ten |
| Models | pinned to a revision, `src/mediagen/specs.py` | the same two |
| Seeds | one per record | the same |
| Outputs | ten clips, ten illustrations, ten frames | **byte for byte the same files** |
| Queue wait | 4 h 39 min | 44 h 45 min |

**The inputs are the same.** The same ten records, the same pinned
models, the same seeds, the same prompt templates, the same settings:
the two runs are one pipeline executed twice. The ten clips of the second
run have the sha256 hashes of the first, and a test holds them to it.

**The change that was tested** is the state of the shared filesystem when
the job started. It was not controlled directly, because it cannot be:
it is the property of the cluster that the experiment is about. Its effect
is read off the two measurements that are sensitive to it, the startup and
the load of the model into GPU memory.

**The differences that could not be controlled**, and what they do to the
reading:

- **The node.** The two jobs landed on different nodes of the same
  partition, and both reported one NVIDIA L40S of 48 GB.
- **The queue wait.** 4 h 39 min against 44 h 45 min. Neither wait is
  billed and neither is in the fixed cost, because waiting for a node is
  not using one, but both are in the schedule.
- **The calendar.** Four days apart, which is why the second run was made
  at all.
- **The clip itself.** The two runs produced identical bytes, so the
  quality of the media is held exactly constant and cannot explain the
  difference in cost.

## The experiment, and the sample

The sample is the ten origins of `data/origins.csv`: ten Kenyan coffee
origins with their county, altitude, varietal, process and tasting notes,
each of which becomes a painterly illustration animated into a five
second silent loop. Ten is a small sample and it is said so here: it is
large enough to put the fixed part and the marginal part in the same
bill, because the fixed part is paid once per Job and the marginal part
once per asset. It is not large enough to say anything about the
behaviour of a thousand-record run beyond the arithmetic of the model,
and the arithmetic of the model is what the experiment is about.

The assets of both runs are in the repository:

| | |
| --- | --- |
| The metrics file of run A | [chui_l40s_2026-11-29.json](../data/own_runs/chui_l40s_2026-11-29.json), with the file the job wrote kept byte for byte beside it |
| The metrics file of run B | [chui_l40s_2026-12-02.json](../data/own_runs/chui_l40s_2026-12-02.json), the same |
| The assets | [data/own_runs/assets](../data/own_runs/assets), the illustration, the frame and the clip of one origin, with the hashes of all ten clips |
| The contact sheet | the ten frames that were animated, one per origin |

## The measurements

**Quality is held constant, and it is measured rather than asserted.**
The ten clips of the two runs have the same sha256 hashes, so the two runs
produced the same pictures. There is no quality difference between them to
explain the difference in cost: the media is the same media.

**And the cost, the latency and the memory.** Every figure is read out of
the metrics files by the cost engine of this repository, with the price of
the comparable GPU at $1.35 per hour on demand and $0.65 preemptible:

| Measure | Run A, warm | Run B, cold | Change |
| --- | ---: | ---: | ---: |
| Startup of the job | 105.0 s | 423.0 s | **4.0 times** |
| Load of the clip model into GPU memory | 147.566 s | 171.537 s | 1.16 times |
| Fixed part of the bill, F | $0.094712 | $0.222951 | **2.35 times** |
| Marginal cost of an asset, c | $0.069864 | $0.070043 | **0.26%** |
| Cost of one asset at N = 10, F/N + c | $0.079335 | $0.092338 | **16.4%** |
| Breakeven against the $0.15 per call endpoint | 2 assets per run | 3 assets per run | one asset |
| Median time of a clip | 186.305 s | 186.781 s | 0.26% |
| Median time of an illustration | 1.310 s | 1.355 s | 3.4% |
| Peak resident memory of the job | 47.54 GiB | 47.54 GiB | none |

**The shape of the result is the finding.** The model did not get slower.
The clip is 0.26% slower in the second run and the illustration 3.4%,
which is noise, and the median of twenty measurements moves by that much.
The fixed part moved by a factor of 2.35, and it moved because the
startup of the job took 423 s instead of 105 s: importing the environment
from the shared filesystem with a cold cache takes four times as long as
with a warm one.

## The conclusions, and what they do not say

**On a shared cluster, the fixed part of a run is the part that moves.**
The cost of an asset did not change, and the cost of a run did. That
inverts the optimisation target that the rest of the course teaches: at a
small batch size the fixed part is most of the bill, so the thing worth
attacking is not the model but the machine around it.

**What follows for the design of the factory.** The fixed part is paid
once per Job, so the more records a Job carries, the more of it is
amortised: the cost of one asset at N = 10 is $0.0793 on the warm cache
and $0.0923 on the cold one, and both fall as N grows. The parallelism
that makes a batch finish sooner is paid for in exactly this term, which
is why the plan of this project prices every shape of a run and the
homework answers with the cheapest one.

**What this does not say.** It does not say that the cluster is slow: the
median clip of 186.7 s is 18% slower than the 157.49 s the course
published for the same model on the same card, and that gap is the price
of a shared filesystem. It does not say that a warm cache is available on
demand: it was not controlled, and the experiment is about what happens
when it is not. It does not say anything about a run on a managed
platform, where the startup is a constant and the weights are downloaded
once: there the fixed part is 1,203.7 s, and the shape of the argument
is the same but the numbers are not.

**The limits of the sample.** Two runs, on one partition, on one card,
with ten records, and a treatment that could not be set on purpose. A
third run would say whether the second was the cold outlier or the new
normal, and the run directory is named after the date so that a later run
lands beside the others rather than over them.

## The next experiment, which the cluster can run this week

The same ten records, three shapes, one change at a time:

| Shape | Records per Job | What it changes |
| --- | --- | --- |
| Baseline | 10 | one Job carries every record: the startup and the model loads are paid once |
| Comparison | 2 | five Jobs, two records each: the same work, five times the fixed part |
| | 1 | ten Jobs: the fixed part paid ten times |

The quality is held constant by construction, because the seeds are
fixed: the media of the three runs is byte for byte the same. The bill
and the wall clock are what move, and the plan already predicts all
three: $0.022895, $0.046465 and $0.075935 per accepted asset, with a
wall clock of 42.3, 17.2 and 14.0 minutes. The prediction is what the
experiment would test, and the cost of the three runs together is about
$1.00 at the preemptible rate.

```bash
python -m mediagen factory plan --run-id shape-1 --run-dir "$RUN_DIR_1" --shards 1
python -m mediagen factory plan --run-id shape-5 --run-dir "$RUN_DIR_5" --shards 5
python -m mediagen factory plan --run-id shape-10 --run-dir "$RUN_DIR_10" --shards 10
```

## Where each criterion is answered

| Criterion | Where |
| --- | --- |
| 1. Question and hypothesis | the top of this document, and the decision it informs |
| 2. Baseline and comparison | the table of the two runs, the controlled inputs and the confounders |
| 3. Executed experiment | the two metrics files, the assets of both runs and the sample of ten origins |
| 4. Measurements | quality held constant by the hashes, and the cost, the latency and the memory of both runs |
| 5. Reproducibility and conclusions | the repository, the pinned models, the locked environment and the limits above |
| 6. On Nebius Serverless AI | **not yet**: the runs were made on the KENET CHUI cluster, because there is no Nebius account. The Serverless AI path is in the repository and has not been exercised |
| 7. Sharing | the post is drafted in [learning-in-public.md](learning-in-public.md) and is not published yet |

**The two open rows are the two things that need something this
project does not have:** a Nebius account to run the experiment on the
platform, and a published link. Neither is a code change.