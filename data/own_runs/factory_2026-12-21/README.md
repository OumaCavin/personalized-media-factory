# The Module 3 factory run, 21 December 2026

The run of the batch factory that was interrupted: ten origins split over
five jobs, one job per shard, and one shard killed half way through and
submitted again with the same run id.

| | |
| --- | --- |
| Run id | `factory-20261221-071720` |
| Cluster | KENET CHUI, partition `gpulong`, one NVIDIA L40S per job |
| Jobs | 5, one per shard, 2 records each, and one replacement |
| Assets | 10 illustrations with Sana, 10 first frames, 10 clips with Wan2.2-TI2V-5B |
| Wall clock | 41.5 min, from the first job that started to the last that finished |
| Billable time | 2308.2 s, of which 383.1 s is startup and model loads |
| Cost | $0.4168 at the preemptible rate of $0.65 per hour, $0.8656 on demand |
| Peak | 2 jobs working at the same time |
| Interruption | shard 0, killed with `scancel` and submitted again as attempt 2 |
| Provenance | `own-run` |

The files here are the run's own files, not a transcription of them.

| File | What it is |
| --- | --- |
| `plan.json` | the plan of the run: the records, the shards, the video sample and the measurements the prediction was made with |
| `shard-N.events.jsonl` | the progress log of one job, one line per finished stage |
| `shards/shard-N/metrics.json` | the metrics file the worker of that job wrote |
| `shards/shard-N/steps/` | the timings of each stage of that job |
| `summary.json` | the summary of the run, written by `mediagen factory summary` |
| `assets/contact-sheet.png` | the ten illustrations, one per origin, in the order of `data/origins.csv` |
| `assets/o01/` | one complete origin: the illustration, the frame that was fed to the clip model, and the clip |
| `traces.jsonl` | the trace of every record of the run, and the fixed cost of the run in a trace of its own |
| `trace_metrics.json` | the three numbers of lesson 4.3, read out of those traces |
| `evals.json` | the quality baseline: the golden set, the judge against it, and the checks of the assets |
| `labels.csv` | the human labels of the golden set, as data |
| `secrets_scan.json` | the scan of the folder for credentials |
| `slo.md` | the check of the run against the targets, and the decision |

## What the run measured

| Quantity | The run |
| --- | ---: |
| Startup of the job | 1 to 4 s, median 1 s |
| Load of the Sana illustration model | 15.9 to 81.6 s, median 16.7 s |
| Load of the clip model | 15.4 to 129.3 s, median 17.8 s |
| One illustration | 1.36 to 4.34 s, median 1.64 s |
| One first frame | 0.11 to 0.25 s, median 0.15 s |
| One clip | 189.96 to 191.60 s, median 190.28 s |
| Billable time of the six jobs together | 2308.2 s |
| Wall clock of the run | 2489.2 s |

## The interruption, and what it proved

Shard 0 was killed with `scancel` while its second record was inside the
clip model, seven and a half minutes into the job. Its progress log says
what it had finished:

| Stage | Record | Attempt |
| --- | --- | --- |
| illustration | o01 | 1 |
| illustration | o06 | 1 |
| first_frame | o01 | 1 |
| first_frame | o06 | 1 |
| clip | o01 | 1 |
| startup | - | 2 |
| load_clip | - | 2 |
| clip | o06 | 2 |

Four pictures were saved before the kill, and one record was finished. The
replacement was the same shard submitted again with the same run id, and
it came back as attempt 2. Its own log is the proof:

```text
events: ... (8 already there)
illustration: already on disk, skipping
first_frame: already on disk, skipping
clip model loaded in 28.878 s
clip o01 already done, skipping
clip o06 190.854 s
```

It skipped both picture stages, skipped the clip that was already there,
and made the one clip that was missing. So **no picture that was saved
before the kill was drawn again**, and the count of the summary is the
number the submission form asks for:

| | |
| --- | ---: |
| Pictures saved before the kill | 4 |
| Pictures drawn again by the replacement | **0** |
| Records finished before the kill | 1 |
| Records made again after the resume | 0 |

The replacement still paid for its startup and for the load of the clip
model, because a worker loads the model before it asks the disk what is
already there. That is the price of a recovery, and it is in the bill of
the run: $0.4168 against $0.3944 for the run of 15 December, which was
never interrupted.

## What this run does not have

**No verdicts.** The judge has not looked at these assets yet, so the
pass rate and the cost of an accepted asset are not measured. The judge
runs on the login node, because the compute nodes have no route out to
the internet, and it writes its verdicts into the run directory as
`verdicts.jsonl`.

That is one command away, and the walkthrough in
[../../docs/module-3-walkthrough.md](../../docs/module-3-walkthrough.md) says
which.
