# The SLO check of factory-20261221-071720

<!-- slo-check:start -->

Source: `trace_metrics.json (the traces of the run)`

| Target | Threshold | Actual | Result | Why this target |
|---|---|---|---|---|
| Success rate | >= 0.8 | 0.0 | **FAIL** | The judge is the only thing between the factory and the publisher, so the share of assets it accepts is the share worth publishing. Eight in ten is the line below which a roaster is told to check the prompts rather than the pictures. |
| p95 time per asset (s) | <= 240 | 196.185 | PASS | The clip model takes about 190 s on this card, so 240 s leaves room for the illustration and the crop without letting one slow record stretch a job past the wall clock of its partition. |
| Cost per accepted asset ($) | <= 0.05 | None | **FAIL** | At the preemptible rate of $0.65 per hour, $0.05 is 277 s of GPU time per accepted asset: the clip, its illustration and a share of the startup and the model load, with nothing left for a second attempt. |

**SLO: FAIL (2 of 3 targets missed)**

Evidence for the readiness review:

- Recovery: green: a shard was killed and submitted again; 4 pictures were saved before the kill and 0 of them were drawn again
- Permissions, secrets part: green: the secrets scan is clean (36 files)

<!-- slo-check:end -->

## Go / no-go decision

The rule: **go** if the SLO passes and the readiness review has no red
row. **Go with conditions** if the SLO passes and every red row has an
owner and a date. Otherwise **no-go**.

_Write the decision and the reason in two or three sentences._

**No-go.** The SLO fails on two of its three targets, and both failures
are the same thing: the judge has not run, so the success rate is zero and
the cost of an accepted asset cannot be computed, and a target that cannot
be shown does not pass. Nothing else is open. The three red rows of the
readiness review are the same three things, and each of them has an owner
and a date. The reasoning is in [../../docs/readiness.md](../../docs/readiness.md).
