# The readiness review of the run of 21 December 2026

**Run:** `factory-20261221-071720`, ten records over five jobs, one shard
killed and submitted again, on the KENET CHUI cluster with one NVIDIA
L40S per job.

Five rows. Each one is green or red, and each needs evidence: a file, a
number or a named check. A red row also needs an owner and a date by
which it turns green.

| # | Row | Question | Status | Evidence | Owner | Date (if red) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Interruption recovery | Does a stopped run resume without redoing finished work? | **green** | `summary.json` holds the resume proof: shard 0 was killed with `scancel` while its second record was inside the clip model, and the replacement came back as attempt 2. Four pictures were saved before the kill and **0** of them were drawn again, and the replacement's own log says `illustration: already on disk, skipping`, `first_frame: already on disk, skipping` and `clip o01 already done, skipping`. | | |
| 2 | Safety | What stops an unsafe or off-brand asset from shipping? | **red** | The check is named: the Module 2 judge, `mediagen factory judge`, and it runs before an asset counts as accepted. A RETRY means the asset is not accepted, the record does not count towards the acceptance rate of the run, and the minimum acceptance rate of lesson 3.4 stops the run when too many are rejected. The check has never rejected anything on a real run of this project, because the judge has not run: the Token Factory balance is empty and the endpoint answers `402 credit_balance_exhausted`. | Cavin Otieno | 28 December 2026 |
| 3 | Permissions | Can a tool or a bug overspend or leak? | **red** | Two of the three are in order. The secrets scan of the run folder is clean over 31 files (`secrets_scan.json`), and the key lives in one file outside the checkout with mode 600, read into the environment with a command substitution (`docs/llm-key.md`). The third is not: the run of 21 December was submitted with the limits of lesson 3.4 at their defaults, so no spending cap was in force on it. The cap is implemented, `budget_usd`, `timeout_s` and `min_acceptance_rate` are three flags of `mediagen factory summary`, and the next run sets them. | Cavin Otieno | 28 December 2026 |
| 4 | Model licences | May we use every model for this purpose? | **green** | The image model is `Efficient-Large-Model/Sana_1600M_1024px_diffusers` under Apache-2.0, whose card also says "intended for research purposes only", and the clip model is `Wan-AI/Wan2.2-TI2V-5B-Diffusers` under Apache-2.0. The judge is Gemma 3 under the Gemma Terms of Use, with no field-of-use limit stated. Read on 21 December 2026. This is green for the purpose of this course, research and education, and it is **red for a commercial campaign**, which would need a different image model. | | |
| 5 | AI-content marking | Are outputs marked or disclosed as AI-generated? | **red** | Nothing marks the outputs. Neither model marks its output, and the EU AI Act, Article 50, asks for generated images, audio and video to be marked or disclosed as AI-generated. The pipeline has to say which way it does it: metadata in the asset, a visible label, a watermark, or a disclosure next to the card. | Cavin Otieno | 10 January 2027 |

**Judge trust.** How far to trust the judge? The agreement with the human
labels of the golden set is not measured yet: the golden set is the
course's own three fixtures with their reference verdicts, and the judge
has not run against them. See `evals.json` of the run.

**Decision**, using the rule in `slo.md`: **no-go**, because the SLO
fails. The success rate is 0.0 against a target of 0.8 and the cost of
an accepted asset cannot be computed, and a target that cannot be shown
does not pass. The three red rows above are the same three things, and
each of them has an owner and a date.

The run is a good result in the sense of the lesson: the check did its
job before anything shipped. Nothing about the factory is broken, and
every number of it that does not need a language model is measured and
in the run folder.

## What turns it into a go

| What | How | Done when |
| --- | --- | --- |
| The judge runs | put credit behind the Token Factory balance, or point `MEDIAGEN_LLM_BASE_URL` at any OpenAI-compatible endpoint with a vision model, then `mediagen factory evals --judge` and `mediagen factory judge --run-dir "$RUN_DIR"` | the agreement with the labels and the pass rate of the run are in `evals.json` and `summary.json` |
| The SLO passes | `mediagen factory slo --run-dir "$RUN_DIR" --check` | the three targets are met, or a target is changed and the reason is written down |
| The spending cap is on | `mediagen factory summary --budget-usd 1.00 --timeout-s 3600 --min-acceptance-rate 80` on the next run | the next run carries the cap in its summary |
| The outputs are marked | decide how, and write it into the worker | every asset says it is AI-generated |

**Decision: no-go.**