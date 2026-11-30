# Own runs

Each file here is a metrics file produced by a run that this repository made,
as opposed to the reference runs in `../reference_runs/`, which are the course
authors' published measurements.

| File | Run | Provenance |
| --- | --- | --- |
| `chui_l40s_2026-11-29.json` | KENET CHUI cluster, 2026-11-29, job 63500, node hpc-icolo-11, partition gpulong, one NVIDIA L40S, ten origins | `own-run` |
| `raw/chui-20261129.metrics.json` | The same run, the file the job wrote, byte for byte | `own-run` |
| `raw/job_*.out`, `raw/job_*.err`, `raw/stage_*.log` | The Slurm logs of the jobs of that run, including the ones that failed | `own-run` |
| `assets/contact-sheet.png`, `assets/o01/` | The assets the run produced: the ten frames that were animated, and one complete origin | `own-run` |
| `pip-freeze-2026-11-29.txt` | The dependency lock of the conda environment the run used, with one credential redacted | `own-run` |

## What the run measured

| Quantity | Value |
| --- | ---: |
| Startup, job started to worker launched | 105 s |
| Load of the Sana illustration model | 62.406 s |
| Load of the clip model into GPU memory | 147.566 s |
| Median clip | 186.305 s |
| Median illustration | 1.310 s |
| Median first frame | 0.175 s |
| Worker time, accumulated over the jobs that touched the run directory | 2147.77 s |
| Wall clock of job 63500, the job that did the work | 2215 s |

The load of the clip model is the one input the course does not publish for
this model on this card, and it is what the breakeven depends on.

## Where the numbers came from

The file the job wrote is at `~/scratch/mediafactory/runs/chui-20261129/metrics.json`
on the cluster. It is in this repository byte for byte as
`raw/chui-20261129.metrics.json`, sha256
`ccb2ad8bcaa5d46e6e30b3dbc1acbc9357814effef7a9a3970f86c477add0e60`.

The analysis input, `chui_l40s_2026-11-29.json`, differs from it in exactly two
fields, and both are deliberate:

- `startup_s` is **105.0** instead of 93.0. The metrics file was written again
  by the later job 63564, which found every stage on disk, skipped all of them
  and recorded its own startup of 93 s. The startup that belongs in the file is
  the one of job 63500, which did the work and had a startup of 105 s. The
  worker now keeps the startup of the job that produced the measurements when
  a later job only finds the work done, and
  `tests/test_worker.py::test_a_job_that_only_finds_the_work_done_keeps_the_startup_of_the_job_that_worked`
  holds that rule in place.
- `provenance.note` describes the run and this correction.

Everything else is the measurements of the run, including the preset
`1gpu-8vcpu-32gb` and the billing `on-cluster`.

## The timestamps

`started_at` is 2026-11-29T07:52:03Z and `finished_at` is
2026-11-29T13:43:36Z. They do not describe one job. The metrics file is
rewritten by every stage and every job, so `started_at` is the start of the
first job that wrote this run directory, job 63404, which failed on the node
whose driver cannot see its card, and `finished_at` is the end of the last one,
job 63564, which skipped everything. `runtime_s` is 2147.77 s, which is the
worker time accumulated over all of them. The wall clock of the job that
actually did the work, job 63500, was 2215 s from the job starting to the last
clip being written, and that is the number the cost of the run uses.

## What the cluster recorded about the job

The job could not report its own queue time, because this cluster answers a
submit time of zero. The accounting database keeps it, and `sacct` for job
63500 is in `raw/sacct_63500.txt`:

| Quantity | Value |
| --- | ---: |
| Submitted | 2026-11-29 11:25:10 |
| Started | 2026-11-29 16:04:52 |
| Ended | 2026-11-29 16:41:48 |
| Wait for a node | **16782 s**, 4 h 39 min 42 s |
| Elapsed | 2216 s, 0.6156 node hours |
| Allocation | 16 CPUs, 1 NVIDIA L40S, 64 GB of memory, 1 node |
| Peak resident memory | 49846496 K, 47.54 GiB, 74% of the allocation |
| CPU time | 2274 s of the 35456 CPU seconds the allocation held, 6.4% |
| State | COMPLETED |

The wait is not in the fixed cost of the run: waiting for a node is not using
one. It is the difference between an experiment and a deadline, and it is the
reason a batch of ten is worth more than ten single assets.

The peak memory is the number the 48 GB path turns on. The card has 48 GB of
VRAM and the pipeline needs 27.89 GB of it, but the worker also holds the
weights in RAM before it moves them, and it peaked at 47.54 GiB of the 64 GB
the job asked for. An allocation of 48 GB would have failed.

The environment the run used is locked in `pip-freeze-2026-11-29.txt`. The
editable install of this project recorded the remote URL of the clone, and
that URL held a GitHub token, so the token is replaced by `<redacted>` in the
copy that is in the repository. The repository is public and is cloned without
a token, so the credential is not needed for it.

## The assets

The run wrote ten clips, `cards/o01/clip.mp4` to `cards/o10/clip.mp4`, with the
illustration and the first frame next to each of them. The metrics file lists
every one of them with its byte count and its sha256, and the ten files match
those hashes.

The contact sheet in `assets/` shows the ten frames that were animated, and
`assets/o01/` holds one complete origin: the illustration, the frame that was
fed to the clip model and the animation itself. One of the ten origins came
out with black bars down both sides, because Sana composed it in portrait
inside the square canvas and the crop kept the padding. `assets/README.md`
explains that, and what a later run would do differently.

The provenance sidecar file is written by `mediagen` and lives next to the
metrics file.
