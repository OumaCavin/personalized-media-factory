# Own runs

Each file here is a metrics file produced by a run that this repository made,
as opposed to the reference runs in `../reference_runs/`, which are the course
authors' published measurements.

| File | Run | Provenance |
| --- | --- | --- |
| `chui_l40s_2026-11-29.json` | KENET CHUI cluster, 2026-11-29, job 63500, node hpc-icolo-11, partition gpulong, one NVIDIA L40S, ten origins | `own-run` |

## What the run measured

| Quantity | Value |
| --- | ---: |
| Startup, job started to worker launched | 105 s |
| Load of the Sana illustration model | 62.406 s |
| Load of the clip model into GPU memory | 147.566 s |
| Median clip | 186.305 s |
| Median illustration | 1.310 s |
| Median first frame | 0.175 s |

The load of the clip model is the one input the course does not publish for
this model on this card, and it is what the breakeven depends on.

## Where the numbers came from

The authoritative file is the one the job wrote, at
`~/scratch/mediafactory/runs/chui-20261129/metrics.json` on the cluster. The
copy here was transcribed from the job log, which prints every load time and
every per-asset latency. To replace it with the original:

```bash
cp ~/scratch/mediafactory/runs/chui-20261129/metrics.json \
   <repository>/data/own_runs/chui_l40s_2026-11-29.json
python -m mediagen report --metrics data/own_runs/chui_l40s_2026-11-29.json
```

The provenance sidecar file is written by `mediagen` and lives next to the
metrics file.
