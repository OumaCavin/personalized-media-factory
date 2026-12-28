# The capstone submission

**Course:** Production AI Agents for Generative Media (DataTalks.Club and Nebius)
**Capstone:** attempt 0, due 12 January 2027 at 02:59 (account timezone)
**Attempt 1:** 16 January 2027 · **Attempt 2:** 30 January 2027

**The Module 3 homework was submitted and graded: 5, with every one of
the four answers marked correct.** The four answers are in
[docs/homework-3-form-answers.generated.md](homework-3-form-answers.generated.md),
and they are the numbers of the run of 21 December 2026: 41.5 minutes,
2 Jobs at peak, $0.4168 and 0 of the 4 saved pictures drawn again.

The capstone is the same project, scored against eleven criteria of two
points each. This document is what the form is filled from, and it says
what is answered, what is not, and what turns the rest over.

## Which track

The platform has two project forms, the **Capstone Project** and the
**Research Project**, and the course says to choose one. This repository
serves both, and the choice is worth stating plainly:

| | Standard track | Research track |
| --- | --- | --- |
| Criteria | 11, two points each, 22 in total | 7, up to 24 in total |
| What it scores | a working system that applies the course modules | an experiment that answers a question |
| What this project has | the system, the agent, the traces, the SLO, the interrupted run | the experiment: two runs of the same pipeline on the same records, a question, a hypothesis, measurements for both runs and the limits |

**The research track is the better fit for what is already measured**, and
not by a small margin: the strongest thing this project has is a
controlled comparison of two runs whose outputs are byte for byte
identical, and that is exactly what the research criteria ask for. It
is written out in [research-project.md](research-project.md).

**The standard track is the one to pick** if the aim is to show the
system, and it is the one this repository was built for. Its weak rows
are the ones that need a Nebius account and a published post, and they
are the same two gaps as the research track has.

Both forms ask for the same fields, so the values below are the values for
either.

## The fields of the form

| Field | Value |
| --- | --- |
| GitHub link to the project | <https://github.com/OumaCavin/personalized-media-factory> |
| Commit ID | the commit of the branch that holds this document: `git rev-parse origin/main` prints it. Name the last commit before you submit, and update it if there is a newer one |
| Learning in public links | up to 14. The drafts for three channels are in [learning-in-public.md](learning-in-public.md), and the seven links to collect are listed at the end of that file |
| Time spent on project (hours) | about **70**, and the derivation is in the section below |
| Project description | the paragraph below |
| FAQ contribution PR or issue URL | <https://github.com/DataTalksClub/faq/issues/630> |
| Certificate name | Cavin Otieno Ouma |

**The FAQ field still holds issue 281, and it has to be replaced.**
Issue 281 is a question of another course, in the `llm-zoomcamp`
cohort, and it is closed. The contribution of this project is issue 630,
opened on 21 December 2026 and in review.

### The project description

> Living Origin Cards: a batch factory that turns a table of Kenyan
> coffee origins into a campaign of origin cards, each one a painterly
> illustration animated into a five second silent loop. Two GPU models
> make them, Sana for the illustration and Wan2.2-TI2V-5B for the clip,
> because the 27B model of the course needs 80 GB and this project runs
> on a 48 GB card. The records go in, the media comes out, and every
> job writes down what it finished after every record, so a job that is
> killed is submitted again and makes nothing twice. The run of 21
> December 2026 was interrupted on purpose: 41.5 minutes, 2 Jobs at
> peak, $0.4168 with the recovery in it, and 0 of the 4 pictures that
> were saved before the kill drawn again. Run it on any cluster with a
> GPU: `python -m mediagen factory plan --run-dir runs/demo --shards 5`,
> then `sbatch --array=0-4 scripts/run_factory_chui.sh`, then
> `python -m mediagen factory summary --run-dir "$RUN_DIR"`. The
> measurements, the traces and the cost model are all in the repository
> and are regenerated from the run's own files by `scripts/analyze.sh`.

## The eleven criteria, and where each one is answered

| # | Criterion | Where it is answered | Status |
| --- | --- | --- | --- |
| 1 | Problem description | the brief in [capstone-brief.md](capstone-brief.md): a Kenyan specialty coffee roaster who sells origin storytelling, one card per origin | **answered** |
| 2 | System | the factory in `src/mediagen/factory/`: records in, media out, ten video records over five jobs | **answered, with a gap**: the run was made on the KENET CHUI cluster, not on Nebius Serverless AI. The Nebius path is in the repository (`scripts/run_job.sh`, the container image, the Job launcher) and has never been exercised, because there is no Nebius account |
| 3 | Agent | the Module 2 agent in `src/mediagen/agent/`: pydantic-ai, four tools, the Job tool refuses a fifth prompt, job ids and a persisted card | **answered** |
| 4 | Image generation | Sana draws the ten illustrations of the run, and they are in the run folder | **answered, with a gap**: they are not in object storage. `mediagen factory publish` puts them there and has never run against a real bucket |
| 5 | Audio generation | nothing | **not answered**: the factory makes illustrations and clips and no voice |
| 6 | Video generation | Wan2.2-TI2V-5B makes the ten clips of the run | **answered, with a gap**: they are not in object storage |
| 7 | Cost | the cost model in `docs/cost-model.md` and the bill of the run: $0.4168 for the run, $0.0700 per asset on the L40S, the fixed part as a share of the bill, and the cost per accepted asset once the judge has run | **answered, with one number open**: the cost of an accepted asset needs the judge |
| 8 | Reliability | the run of 21 December 2026: shard 0 was killed with `scancel` while its second record was inside the clip model, and the replacement skipped both picture stages and the clip that was already there. 0 of the 4 saved pictures were drawn again | **answered** |
| 9 | Observability | `mediagen factory traces`: a trace per record, the three numbers out of the traces, the fixed cost in a trace of its own, and MLflow for the dashboard | **answered** |
| 10 | Reproducibility | the repository is public and MIT, the models are pinned to a revision in `src/mediagen/specs.py`, the environment of the run is locked in `data/own_runs/pip-freeze-2026-11-29.txt`, and the steps are in the walkthroughs | **answered** |
| 11 | Sharing your project | the drafts in [learning-in-public.md](learning-in-public.md) | **not answered**: nothing is published yet |

## What is missing, and what each one is worth

| What | Points | What it needs |
| --- | --- | --- |
| The media in object storage | three, on criteria 4 and 6 | a Nebius account and a bucket. The command exists: `mediagen factory publish --run-dir "$RUN_DIR" --target "s3://$BUCKET" --endpoint-url "https://storage.eu-north1.nebius.cloud"` |
| A run on Nebius Serverless AI | one, on criterion 2, and the reading of criterion 2 above | the same account, and the promo code that pays for GPU Jobs |
| The audio | two, on criterion 5 | a speech model in the worker and a run |
| The judge | the cost of an accepted asset, the pass rate and the SLO | a key with a balance behind it |
| The post | two, on criterion 11 | publishing it |

## The hours

**About 70 hours.** The derivation is in the history of the repository,
which is the only honest source for it:

| | |
| --- | --- |
| The work | 14 working days between 23 November and 28 December 2026 |
| The days on the cluster | 4: the two Module 1 runs of 29 November and 2 December, and the two factory runs of 15 and 21 December |
| The days of writing | 10: the pipeline, the cost engine, the agent, the factory, the traces and the documents |
| A cluster day | about 8 hours: the setup, the 60 GB weight download and its retries, the queue, the run, and the failures that had to be diagnosed, such as the `sinfo` header and the two nodes whose driver could not open their own card |
| A writing day | about 4 hours: the design, the code, the tests, and the commit that has to leave the suite green |
| Total | 4 x 8 + 10 x 4 = **72 hours**, say 70 |

The course quotes 8 to 10 hours a week for eight weeks, and the whole of
the course is what this repository is, so the figure is in the same
range. The reading of the lessons is not counted in it: the hours above
are the hours of building and measuring, and the course's own estimate
includes the reading.

**If your own recollection differs, use yours.** The form asks for the
time the participant spent, and this is an estimate read out of the
repository's history rather than a measurement of the hours.
## The deadlines

| What | When |
| --- | --- |
| Capstone attempt 0 | 12 January 2027, 02:59 |
| Capstone attempt 1 | 16 January 2027, 02:59 |
| Capstone attempt 2 | 30 January 2027, 02:59 |
| The course ends | 5 February 2027 |

The platform saves a submission and lets it be updated, so the project
can be saved now with the fields that are known, and the commit ID and
the links can be changed when there is something newer.

## What to do first, in order

1. **Save the submission now**, with the GitHub link, the commit ID, the
   certificate name and the FAQ URL of issue 630. It costs nothing and
   it is a submission in the bank.
2. **Publish the post.** Two points for a link, and the drafts are
   written. The one number still open is the cost of an accepted asset,
   and a post that says so is more honest than a post that guesses.
3. **Get a Nebius account with credit.** Three points and one more, and
   it is the one that cannot be done with code.
4. **Run the judge** for the pass rate and the cost of an accepted asset,
   which the SLO and the capstone brief are both waiting for.
5. **The speech stage**, if it is worth two points to you.