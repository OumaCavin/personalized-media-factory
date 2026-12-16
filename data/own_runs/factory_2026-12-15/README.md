# The Module 3 factory run, 15 December 2026

The run of the batch factory: ten origins split over five jobs, one job per
shard, every job writing down what it finished after every record.

| | |
| --- | --- |
| Run id | `factory-20261215-090753` |
| Cluster | KENET CHUI, partition `gpulong`, one NVIDIA L40S per job |
| Jobs | 5, one per shard, 2 records each |
| Assets | 10 illustrations with Sana, 10 first frames, 10 clips with Wan2.2-TI2V-5B |
| Wall clock | 37.6 min, from the first job that started to the last that finished |
| Billable time | 2184.1 s, of which 303.1 s is startup and model loads |
| Cost | $0.3944 at the preemptible rate of $0.65 per hour, $0.819 on demand |
| Provenance | `own-run` |

The files here are the run's own files, not a transcription of them.

| File | What it is |
| --- | --- |
| `plan.json` | the plan of the run: the records, the shards, the video sample and the measurements the prediction was made with |
| `shard-N.events.jsonl` | the progress log of one job, one line per finished record |
| `shards/shard-N/metrics.json` | the metrics file the worker of that job wrote |
| `shards/shard-N/steps/` | the timings of each stage of that job |
| `summary.json` | the summary of the run, written by `mediagen factory summary` |
| `assets/contact-sheet.png` | the ten illustrations, one per origin, in the order of `data/origins.csv` |
| `assets/o01/` | one complete origin: the illustration, the frame that was fed to the clip model, and the clip |

## What the run measured

| Quantity | The run |
| --- | ---: |
| Startup of the job | 0 to 3 s, median 1 s |
| Load of the Sana illustration model | 13.5 to 64.9 s, median 14.5 s |
| Load of the clip model | 13.7 to 119.1 s, median 14.4 s |
| One illustration | 1.33 to 3.80 s, median 1.39 s |
| One first frame | 0.10 to 0.25 s, median 0.14 s |
| One clip | 185.96 to 187.02 s, median 186.01 s |
| Billable time of the five jobs together | 2184.1 s |
| Wall clock of the run | 2258.4 s |

## Two things this run found

**The jobs did not run in parallel.** The plan puts five jobs in parallel and
predicts a wall clock of 17.2 min, which is the wall clock of the slowest
job. The cluster gave the five elements of the array one at a time: the
first started at 18:41:37 and the last finished at 19:19:29, so the run took
**37.6 min**, more than twice the prediction, and the peak of the run was
**one job working at a time**. The reason is in the logs: every element of
the array landed first on the node `hpc-icolo-04`, whose driver reports no
usable card, and each one submitted itself again without that node before it
started to work.

**The prediction was not wrong about the work, only about the queue and the
machine.** The billable time of the run, 2184 s, is what the prediction
said the run would take, and the run cost $0.3944 against the $0.9293 of
the prediction. The difference is the part of a job that is paid once per
job: the prediction used the cold startup of the Module 1 run (423 s) and
the clip model load of that run (171.5 s), and this run's jobs started in
0 to 3 s and loaded the clip model in 13.7 to 119.1 s. A prediction made
from one run's startup is a prediction about a cold filesystem cache, and
the cluster decides when the cache is cold.

## What this run does not have

**No interruption.** Every shard of this run is attempt 1: nothing was
killed, so the resume proof is empty, and the sixth question of the
homework has nothing to report yet. The machinery for the resume is tested
(`tests/test_factory.py` writes a run that was killed half way and resumes
it), but a run that was not killed is not a proof.

**No verdicts.** The judge has not looked at these assets yet, so the pass
rate and the cost of an accepted asset are not measured. The judge runs on
the login node, because the compute nodes have no route out to the
internet, and it writes its verdicts into the run directory as
`verdicts.jsonl`.

Both are one command away, and the walkthrough in
[../../docs/module-3-walkthrough.md](../../docs/module-3-walkthrough.md) says
which.
