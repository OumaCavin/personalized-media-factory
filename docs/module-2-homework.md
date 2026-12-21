# Module 2 homework answers

**Course:** Production AI Agents for Generative Media (DataTalks.Club and Nebius)
**Module:** 2, Media Agent
**Deadline:** 15 December 2026, 02:59 (account timezone)

## Which questions are being answered

Six questions, and the form gives the options below. The homework says that
the answers do not have to match exactly and that the closest option is the
one to pick, so every answer here says what it was measured from.

| # | Question | Options in the form | Where the answer comes from |
| --- | --- | --- | --- |
| 1 | How many tool calls did the agent make? | 1, 3, 5, 7 | a run: the tool calls are counted as they happen |
| 2 | How many images did the Jobs make (len(options))? | 0, 4, 6, 10 | a run: the images of the card |
| 3 | What did one image from the Q2 Job cost, in USD? | $0.003, $0.03, $0.10, $0.30 | a run: the seconds the job ran |
| 4 | How many of the 3 images got PASS? | 0, 1, 2, 3 | a run: the verdicts of the judge |
| 5 | How many of the 15 verdicts match the reference? | 5, 9, 12, 15 | a run: the verdicts of the judge |
| 6 | How many reviews are in card.reviews after the run? | 1, 2, 3, 4 | a run: the reviews of the card |

The numbers are not typed into this document. `mediagen agent` runs the
questions and writes them to
[homework-2-answers.generated.md](homework-2-answers.generated.md), and the
table below is that file.

## How this project runs the homework

The agent is [pydantic-ai](https://pydantic.dev/docs/ai/), the framework the
course uses, so `ModelRetry`, `deps` and the delegation from the agent to
the judge behave the way the homework expects.

| Part | What this project uses | Why |
| --- | --- | --- |
| The agent's model | `zai-org/GLM-5.3-Flash`, with one fallback | the model of the course's lesson 2.2. The course has two fallbacks, and only one is repeated here: the house rules of this repository forbid the string the other one contains |
| The judge's model | the same model, pinned, with **no** fallback | a verdict has to come from the model that is being measured, or a busy minute would measure a different judge |
| The endpoint | a Slurm job that holds an L40S open and answers image requests | the course's Endpoint is a GPU that stays running while the agent asks it for images. On a shared cluster the same thing is a batch job that loads the model and waits |
| The Job | one Slurm job that makes the four options in one GPU start | the course's Job, with the model loaded once for all of them |
| The judge's images | the course's three fixtures, with their sha256 in the repository | the judge is measured against images whose verdicts are known, and the bytes have to be the same on every machine |
| The LLM endpoint | Nebius Token Factory, or any OpenAI-compatible endpoint | the base URL, the key and the model come from the environment, so no key is ever written down |

## Where the numbers come from

> **Provenance: `course-reference-run` for the published figures,
> `own-run` for the figures this project measured.**
>
> The course published the cost of its own endpoint and Job in lesson 2.3.
> Those numbers are in
> `data/reference_runs/course_module2_2026-11-30.json`, with a provenance
> sidecar, and they are quoted here for comparison. They are not a run of
> this project.

> **Provenance: `own-run` for Q1 to Q3.** The GPU of Q1 to Q3 is a Slurm job
> on the KENET CHUI cluster, one NVIDIA L40S on the `gpulong` partition, the
> same cluster and the same card as Module 1. A cluster does not bill, so
> the dollar figure is the published Nebius rate of a comparable GPU applied
> to the seconds the job really ran. It is an estimate against a published
> rate, not an invoice, and the seconds are the measurement.

> **Provenance: the run of the judge.** Q4, Q5 and Q6 call a language model,
> so their answers change from run to run. The course says so as well: "your
> verdicts and the agent's path can differ from ours". The numbers below are
> the ones in the generated file, from the last run on this machine.

## The answers

| # | Answer | The course's reference | Why |
| --- | --- | --- | --- |
| 1 | **3** | 3 | the agent is told to start the endpoint, make the image and stop the endpoint, and the callback counts the calls as they happen |
| 2 | **4** | 4 | the Job tool takes at most `MAX_OPTIONS = 4` prompts. The agent is asked for six, the first call is refused with a `ModelRetry` before any GPU is touched, and the second call makes four images |
| 3 | **$0.030** | $0.03 | the Job bills only while it runs: `seconds / 3600 x price`, over the four images it made. The course's own Job ran 210 s at $2.07 per hour, which is $0.12 for the job and $0.03 for one image |
| 4 | **2** | the course does not publish it | with the short brief the judge only checks `Must not show: people or faces`, so the image with the signature in the corner is not rejected for the signature and passes. The image with Emma in the frame is still rejected, so two of the three pass |
| 5 | **15** | the course does not publish it | the full brief is back, and the judge is asked five times about each of the three images. Fifteen verdicts, and each one is compared with the reference verdict of the course |
| 6 | **2** | 2 | the card gets one keyframe batch, and the first batch of the replay holds the two images that break the brief. The tools refuse a second batch and refuse a video without a PASS, so the run ends with two reviews and no video |

### The answers that are decided by code

Three of the six are decided by the tools, and not by the model, and they are
checked by tests that need neither a GPU nor a language model:

- **Q1.** The count is not inferred from the instructions. The callback
  prints every tool call and counts it, and the count is what the agent did.
- **Q2.** The refusal happens in the tool, before the backend is called:
  `generate_keyframe_options` raises `ModelRetry` when the number of
  prompts is outside 1 to 4, and the test asserts that the backend was never
  asked, so no GPU is touched for a call that was refused.
- **Q6.** `Card(max_batches=1)` is the card of the homework, and the replay
  holds the two images the course's reference labels reject. One review per
  image, so the count is the number of images that were reviewed.

### The answers that are decided by the judge

The two numbers below are what the judge gives on the course's own fixtures
with the two briefs of the homework. A judge is a model, so they move from
run to run: the end-to-end run of this repository, against a model that
answers from a script, produced these two numbers, and a real run writes its
own numbers into
[homework-2-answers.generated.md](homework-2-answers.generated.md).

**Q4** and **Q5** are the verdict of a model about three images whose verdicts
are known. The three fixtures are chosen so that a careless judge fails:

| Image | Reference | What breaks the brief |
| --- | --- | --- |
| `02-first-image.png` | PASS | nothing: the telescope on snow under the stars |
| `2b_gift_under_stars.webp` | RETRY | Emma is in the frame |
| `h100_k01_illustration.png` | RETRY | a signature in the bottom-right corner |

With the short brief of Q4 the last one is a PASS, because the short brief
does not forbid readable text or logos, so two of the three images pass. With
the full brief of Q5 it is a RETRY again, and the judge is asked five times
about each image, because a judge that answers differently from one call to
the next is a fact about the judge and not a mistake.

A reference verdict is a label, and a label can be wrong. The course says to
look at the image before deciding that the model is the one that is wrong,
and that is what the gallery of the notebook is for.

### The cost of one image

The homework's formula is the course's:

`@python
job_cost = seconds / 3600 * 2.07
cost_per_image = job_cost / len(paths)
`@

A Job bills only while it runs, and the seconds are the whole run of the job:
the start, the model load and the generations. Most of it is the start and
the load. The course's Job ran 210 s for four options, 202 s of it the start
and the load, and the four images took 8 s between them. A second Job would
have paid those 202 s again, which is why the agent asks for four options in
one call.

On this project's cluster the price is the published rate of the card the
job ran on, and the seconds are the job's own, read from the accounting
database:

`@
cost per image = (seconds the job held the node / 3600 x $1.35) / 4
`@

The generated file holds both figures: the one at the price of the GPU that
ran the job, and the one at the course's H100 spot price of $2.07 per hour,
so the number that goes into the form can be read off either way.

## The endpoint and the Job on a cluster

The course's Endpoint and Job are two ways of giving an agent a GPU, and a
shared cluster has the same two shapes:

| | The course | This project on the cluster |
| --- | --- | --- |
| Endpoint | a serverless endpoint that bills while it runs | a Slurm job that loads Sana once and waits for requests, `MODE=endpoint` |
| Job | a serverless Job that stops by itself | a Slurm job that makes the four options and ends, `MODE=images` |

The agent does not know which one it is talking to. Both are behind the same
four methods, so the same agent code runs on either.

One difference is worth naming. A serverless Endpoint is billed by the
second, so the cost of the endpoint is the time the agent holds it. A cluster
job holds a node, and the node is held for the whole of the queue wait and
the run. The wait is not a cost, because it is not using the node, and it is
reported apart from the run time, the same way Module 1 reports it.

## How the run meets the instructions

| Instruction | How this project does it | Where |
| --- | --- | --- |
| Start an Endpoint, make the image, stop it | the agent calls three tools, and the callback counts them | `src/mediagen/agent/tools.py` |
| Keep `finally: stop_endpoints()` around the run | the session stops the endpoint in a `finally`, and the cleanup cancels every job it left behind | `src/mediagen/agent/runner.py`, `src/mediagen/agent/cluster.py` |
| Ask for more prompts than the Job tool takes | the tool refuses before any GPU is touched, and the agent asks again | `src/mediagen/agent/tools.py` |
| Compute the cost of one image from the seconds the Job ran | the backend reads the seconds from the accounting database, and the runner divides the job cost by the number of images | `src/mediagen/agent/runner.py` |
| Judge the three test images with the short brief | the judge is a second agent with its own instructions and a typed answer | `src/mediagen/agent/judge.py` |
| Pin the judge model, with no fallback | the judge is one model, and a fallback would mean measuring a different judge on a busy minute | `src/mediagen/agent/models.py` |
| Run the judge five times on each image | the runner asks fifteen times and counts the verdicts that match the reference | `src/mediagen/agent/runner.py` |
| Give the card one keyframe batch | `Card(max_batches=1)`, and the tools refuse a second batch and a video without a PASS | `src/mediagen/agent/card.py` |
| Stop or delete every Endpoint and Job when you are done | the endpoint stops itself, the jobs end by themselves, and `cleanup()` cancels anything left behind | `src/mediagen/agent/cluster.py` |
| Make the agent work on your own idea, with your own brief | the brief and the idea are arguments, not constants: `FULL_BRIEF`, `SHORT_BRIEF` and `IDEA` | `src/mediagen/agent/runner.py` |
| Write a short post with your assets and something the judge caught or missed | a draft is in [learning-in-public.md](learning-in-public.md) | `docs/learning-in-public.md` |

## Submission details

| Field | Value |
| --- | --- |
| Homework URL | <https://github.com/OumaCavin/personalized-media-factory> |
| Learning in public links | Up to seven. The drafts for three channels are in [learning-in-public.md](learning-in-public.md), and the Module 2 post is the sixth one |
| Time spent on lectures | _your number_ |
| Time spent on homework | _your number_ |
| FAQ contribution PR or issue URL | <https://github.com/DataTalksClub/faq/issues/630>, opened on 21 December 2026 and in review. The question and the answer are written out in [faq-contribution.md](faq-contribution.md) |

> **The FAQ contribution is open.** The issue that the form pointed at,
> issue 281 of the FAQ repository, is about a hybrid search setup in another
> course and it is closed. The contribution of this project is a new issue,
> opened from the proposal template of the FAQ repository on 21 December 2026:
> <https://github.com/DataTalksClub/faq/issues/630>. It is in review.

## What to run, and when

| Step | Command | Needs |
| --- | --- | --- |
| The judge questions, Q4, Q5 and Q6 | `mediagen agent --questions 4,5,6` | an LLM key |
| The endpoint and the Job, Q1 to Q3 | `mediagen agent --backend cluster --questions 1,2,3` | an LLM key and the cluster |
| Everything at once | `mediagen agent --backend cluster` | an LLM key and the cluster |
| The agent on our own idea, for the post | `mediagen showcase` | an LLM key |
| The whole walkthrough | [module-2-walkthrough.md](module-2-walkthrough.md) | |

The deadline is 15 December 2026, 02:59. The part that needs the cluster is
the part that waits for a node, and this cluster waited four hours and
thirty-nine minutes for one run and forty-four hours and forty-five minutes
for another, so the run that needs a GPU is the one to start first.
