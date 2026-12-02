# Raw run artefacts

The files here are the ones the run wrote, byte for byte, with nothing added
to them and nothing taken away. They are kept next to the analysis inputs so
that a reader can check an input against the artefact it came from, and so
that the account of the run can be checked against the run itself.

| File | Run | What it shows |
| --- | --- | --- |
| `chui-20261129.metrics.json` | job 63500 | The metrics file the first job wrote. The analysis input is `../chui_l40s_2026-11-29.json` |
| `chui-20261202.metrics.json` | job 63600 | The metrics file the second job wrote. The analysis input is `../chui_l40s_2026-12-02.json` |
| `sacct_63500.txt` | job 63500 | What the cluster's accounting kept: the submit time the job's own metadata could not give, the allocation, the peak memory and the CPU time |
| `sacct_63600.txt` | job 63600 | The same for the second run: a submit time on 30 November and a start on 2 December, which is the 44 hours and 45 minutes the job waited for its node |
| `job_63500.out` | job 63500 | The job log of the run that did the work: the node, the startup of 105 s and the three stages |
| `job_63564.out` | job 63564 | The later job that found every stage on disk and skipped all of them. Its startup of 93 s is what overwrote the startup in the metrics file |
| `job_63542.out`, `job_63542.err` | job 63542 | The node whose driver cannot see its card, and the resubmission that left it out |
| `job_63429.out`, `job_63429.err` | job 63429 | The same broken node, detected two hours earlier |
| `job_63404.out`, `job_63404.err` | job 63404 | The broken node again, before the check existed, ending after a CUDA initialisation error |
| `job_63400.out`, `job_63400.err` | job 63400 | The job whose repository path came out empty, so the records were looked for at `/data/origins.csv` |
| `stage_illustration_job_63400.log` | job 63400 | The stage that died on the missing records file |
| `stage_illustration_job_63404.log` | job 63404 | The stage that died on the node with no usable card |
| `stage_first_frame_job_63564.log`, `stage_clip_job_63564.log` | job 63564 | The stages that were skipped because their outputs were already on disk |
| `job_63600.out` | job 63600 | The job log of the second run: the node, the startup of 423 s and the three stages |
| `stage_illustration_job_63600.log`, `stage_first_frame_job_63600.log`, `stage_clip_job_63600.log` | job 63600 | The three stages of the second run, with the times each of them took |

The logs are the Slurm output files of the jobs. They contain the paths of the
cluster the run was made on and nothing else that is private: no token, no
key and no credential is written to any of them.

The two runs together are what make the numbers worth quoting. The log of
job 63600 shows the cold filesystem cache in the open: importing torch took
373 s against the 27 s of job 63500, and the five checkpoint shards of the
clip model took 123 s against 99 s. The ten clips the two runs produced are
byte for byte the same, so everything that moved between the two runs moved
in the machine and not in the work.
