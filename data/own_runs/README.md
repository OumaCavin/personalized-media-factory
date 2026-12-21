# Own runs

Each file here is a metrics file produced by a run that this repository made,
as opposed to the reference runs in `../reference_runs/`, which are the course
authors' published measurements.

| File | Run | Provenance |
| --- | --- | --- |
| `chui_l40s_2026-11-29.json` | KENET CHUI cluster, 2026-11-29, job 63500, node hpc-icolo-11, partition gpulong, one NVIDIA L40S, ten origins | `own-run` |
| `chui_l40s_2026-12-02.json` | KENET CHUI cluster, 2026-12-02, job 63600, node hpc-icolo-01, partition gpulong, one NVIDIA L40S, ten origins | `own-run` |
| `factory_2026-12-15/` | The Module 3 factory run: the same ten origins split over five jobs, one per shard, on 2026-12-15. It was never interrupted. Its own README has the numbers | `own-run` |
| `factory_2026-12-21/` | The second Module 3 factory run, on 2026-12-21, with one shard killed half way and submitted again. Its own README has the numbers and the proof of the resume | `own-run` |
| `raw/chui-20261129.metrics.json` | The first run, the file the job wrote, byte for byte | `own-run` |
| `raw/chui-20261202.metrics.json` | The second run, the file the job wrote, byte for byte | `own-run` |
| `raw/job_*.out`, `raw/job_*.err`, `raw/stage_*.log` | The Slurm logs of the jobs of both runs, including the ones that failed | `own-run` |
| `assets/contact-sheet.png`, `assets/o01/` | The assets the first run produced: the ten frames that were animated, and one complete origin | `own-run` |
| `pip-freeze-2026-11-29.txt` | The dependency lock of the conda environment the runs used, with one credential redacted | `own-run` |

The answers in `docs/module-1-homework.md` are the **median of the two
runs**, because one run is one sample of a quantity the cluster decides. The
median is taken over the twenty measurements of the two runs, so it is the
same statistic the course uses on a single run. The second run is four days
after the first, on another node, and it is the more interesting of the two:
the ten clips came out byte for byte the same, the marginal cost moved by
0.26%, and the startup moved by a factor of four because the environment was
read off the shared filesystem with a cold cache.

## What the runs measured

| Quantity | Median of two runs | Run 1, job 63500 | Run 2, job 63600 |
| --- | ---: | ---: | ---: |
| Startup, job started to worker launched | 264 s | 105 s | 423 s |
| Load of the Sana illustration model | 60.3 s | 62.406 s | 58.237 s |
| Load of the clip model into GPU memory | 159.552 s | 147.566 s | 171.537 s |
| Median clip | 186.7 s | 186.305 s | 186.781 s |
| Median illustration | 1.33 s | 1.310 s | 1.355 s |
| Median first frame | 0.18 s | 0.175 s | 0.177 s |
| Worker time, accumulated over the jobs that touched the run directory | 2138.0 s | 2147.77 s | 2128.226 s |
| Wall clock of the job that did the work | 2386 s | 2215 s | 2556 s |

The load of the clip model is the one input the course does not publish for
this model on this card, and it is what the breakeven depends on. The
startup is the quantity that moves: the log of the second run shows importing
torch taking 373 s against 27 s in the first, and the five checkpoint shards
of the clip model taking 123 s against 99 s, because the shared filesystem
was cold. The ten clips are identical in both runs, so the pipeline is
deterministic and the difference is entirely in the machine.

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

The second run is the same story with one field changed. The file the job
wrote is at `~/scratch/mediafactory/runs/chui-20261202/metrics.json` on the
cluster, and it is in this repository byte for byte as
`raw/chui-20261202.metrics.json`, sha256
`e893126f6a8aaee537a2565d47f74d86e1941ccd3452a27fb22b125bf468ad27`. The
analysis input, `chui_l40s_2026-12-02.json`, differs from it in exactly one
field, the provenance note, because this run had no job that overwrote it:
the startup of 423 s in the file is the one of job 63600, the job that did
the work.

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

The second run was made by one job, so its timestamps describe that job:
`started_at` is 2026-12-02T13:59:27Z and `finished_at` is
2026-12-02T14:34:58Z, with a worker time of 2128.226 s. The wall clock of
job 63600 was 2556 s, from the job starting to the last clip being written,
which is the 42 minutes and 36 seconds the cluster's accounting recorded.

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

The second job, 63600, held the node for 2,556 s, which is 0.7100 node hours
and $0.9585 at $1.35 per GPU hour. Its accounting record is in
`raw/sacct_63600.txt`:

| Quantity | Value |
| --- | ---: |
| Submitted | 2026-11-30 20:07:23 |
| Started | 2026-12-02 16:52:24 |
| Ended | 2026-12-02 17:35:00 |
| Wait for a node | **161101 s**, 44 h 45 min 1 s |
| Elapsed | 2556 s, 0.7100 node hours |
| Allocation | 16 CPUs, 1 NVIDIA L40S, 64 GB of memory, 1 node |
| Peak resident memory | 49808660 K, 47.51 GiB, 74% of the allocation |
| CPU time | 2346 s of the 40896 CPU seconds the allocation held, 5.7% |
| State | COMPLETED |

That wait is six times as long as the first one. The job was submitted on the
Monday evening and started on the Wednesday afternoon, and none of it is in
the code: it is the queue of a shared cluster over two days. It is still not
in the fixed cost of the run, because waiting for a node is not using one,
and it is still in the schedule.

**One clock, two readings.** The accounting database and the job log do not
always agree on the wall clock, and the difference matters if they are
mixed. Job 63500 logged its own start at 16:04:52, which is exactly what
`sacct` reports. Job 63600 logged 13:52:24, three hours earlier, because the
node it landed on reports UTC while the accounting database reports the
cluster's local time. The startup arithmetic is unaffected, because it is a
difference inside one job: 13:52:24 to 13:59:27 is the 423 s the worker
reported, and 16:04:52 to 16:06:37 is the 105 s of the first run. What must
not be done is subtracting a timestamp of one source from a timestamp of the
other, which would be wrong by three hours.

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

The first run wrote ten clips, `cards/o01/clip.mp4` to `cards/o10/clip.mp4`, with
the illustration and the first frame next to each of them. The metrics file
lists every one of them with its byte count and its sha256, and the ten files
match those hashes.

The second run wrote ten clips as well, and they are byte for byte the same
ten files: the seeds are fixed and the models are pinned, so the pipeline is
deterministic. That is what makes the comparison between the two runs
meaningful, because the only thing that changed between them is how long
the machine took to start and to load the weights.

The contact sheet in `assets/` shows the ten frames that were animated, and
`assets/o01/` holds one complete origin: the illustration, the frame that was
fed to the clip model and the animation itself. One of the ten origins came
out with black bars down both sides, because Sana composed it in portrait
inside the square canvas and the crop kept the padding. `assets/README.md`
explains that, and what a later run would do differently.

The provenance sidecar file is written by `mediagen` and lives next to the
metrics file.
