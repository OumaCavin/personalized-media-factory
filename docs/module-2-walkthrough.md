# Module 2 walkthrough: giving the agent a GPU

Everything in
[module-2-homework.md](module-2-homework.md) is produced by two commands.
This page is how to run them, what each one needs, and what to do when they
do not go through.

## What you need

| Thing | Why | Where it comes from |
| --- | --- | --- |
| An OpenAI-compatible LLM endpoint | the agent and the judge are language models | Nebius Token Factory, or any other endpoint that speaks the OpenAI API |
| The key, in the environment | the agent bills tokens on every call, and a key in a repository is a key in the open | `MEDIAGEN_LLM_API_KEY`, or `NEBIUS_API_KEY` |
| A GPU | Q1 to Q3 need one | the KENET CHUI cluster, one NVIDIA L40S per job |
| The repository, with the agent extra | the agent is pydantic-ai | `pip install -e '.[agent]'` |

Nothing in this walkthrough puts a key, a token or a bucket key into a file
that is committed. The key is read from the environment and nowhere else.

**On a shared cluster, do not type the key inline.** The step below writes
it into the shell on your own machine, where the shell history is yours.
On the cluster the key goes into a file outside the checkout with mode
600, and the shell reads it from there: that is
[llm-key.md](llm-key.md), and it is the same key the judge of the Module 3
run needs.

## Before the first run

`@bash
cd ~/personalized-media-factory

# the agent's framework
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[agent]'

# the key, in the shell only. On a shared cluster, read it from the file
# instead: export MEDIAGEN_LLM_API_KEY="$(cat ~/scratch/mediafactory/secrets/token_factory_key)"
export MEDIAGEN_LLM_API_KEY=...
# the model, if the default is not the one you want
export MEDIAGEN_LLM_MODEL=zai-org/GLM-5.3-Flash
`@

On the cluster the environment of the batch jobs is the conda environment
that `scripts/setup_chui.sh` builds, and it does not have the agent extra in
it yet:

`@bash
cd ~/personalized-media-factory
source "$HOME/scratch/mediafactory/chui_env.sh"
pip install 'pydantic-ai-slim[openai]==2.79.0'
`@

The compute nodes have no route out to the internet, so the install has to
happen on the login node. The batch jobs read the weights from the shared
cache and never need the network.

## The judge questions, Q4, Q5 and Q6

These need no GPU and no cluster. They are the fastest way to see whether
the LLM endpoint works at all:

`@bash
export MEDIAGEN_LLM_API_KEY=...
mediagen agent --questions 4,5,6
`@

The command prints the answers and writes them to
`docs/homework-2-answers.generated.md`. What it does, question by
question:

- **Q4** judges the three fixtures with the short brief, once each, and
  counts the PASS verdicts.
- **Q5** judges the same three with the full brief, five times each, and
  counts the verdicts that match the reference.
- **Q6** runs the review-and-retry loop with `Card(max_batches=1)`, and
  counts the reviews the card holds at the end.

Q6 runs on the replay of the recorded run, the way its generation tools do
in the course's lesson 2.4: the point of the question is the control flow
around the judge, and the replay holds the two images that the reference
labels reject.

## The endpoint and the Job, Q1 to Q3

These need the cluster. The agent runs on the login node, and the GPU is a
Slurm job it submits:

`@bash
export MEDIAGEN_LLM_API_KEY=...
mediagen agent --backend cluster --questions 1,2,3
`@

What happens, step by step:

1. **Q1.** The agent is told to start the endpoint, make the image and stop
   it. Starting the endpoint submits a Slurm job with
   `MODE=endpoint`; the job loads Sana, writes `endpoint.json` with the
   node and the port, and waits. The agent reads that file, asks the
   endpoint for one image over HTTP, and stops the endpoint, which ends the
   job and gives the node back.
2. **Q2.** The agent is asked for six prompts. The tool refuses, because it
   takes at most four, and refuses before any GPU is touched. The agent asks
   again with four, and that call submits a Slurm job with `MODE=images`
   that loads Sana once and makes four images.
3. **Q3.** The seconds the job held the node are read from the accounting
   database with `sacct`, and the cost of one image is the cost of the job
   divided by the four images it made.

The agent has to be able to reach the compute node. On this cluster the
login node and the compute nodes are on the same network, so the address in
`endpoint.json` is the one to use. If the request fails with "could not be
reached", that is the thing to look at:

`@bash
ssh hpc-icolo-11 'hostname -I'
`@

If the node does not answer, run the agent on the node itself instead.

### Running the agent from a laptop

The same code runs from a laptop, over SSH, with the images copied back:

`@bash
export MEDIAGEN_LLM_API_KEY=...
export MEDIAGEN_CLUSTER_SSH=cavin@the-login-node
export MEDIAGEN_CLUSTER_REPO=/scratch/lustre/users/cavin/personalized-media-factory
mediagen agent --backend cluster --questions 1,2,3
`@

The settings are:

| Variable | Meaning | Default |
| --- | --- | --- |
| `MEDIAGEN_CLUSTER_SSH` | the host the commands are run on | empty, which means the local machine is the cluster |
| `MEDIAGEN_CLUSTER_SCRATCH` | the scratch root of the cluster | `$HOME/scratch/mediafactory`, or `/scratch/lustre/users/$USER/mediafactory` |
| `MEDIAGEN_CLUSTER_REPO` | the checkout on the cluster | the checkout this command runs from |
| `MEDIAGEN_CLUSTER_PARTITION` | the partition the jobs go to | `gpulong` |
| `MEDIAGEN_CLUSTER_PRICE` | the price of the GPU per hour, in USD | `1.35`, the published Nebius rate of an L40S on demand |

## If the cluster gives you no node in time

The three questions that need a GPU wait for a node, and this cluster has
waited four hours and thirty-nine minutes for one and forty-four hours and
forty-five minutes for another. If the deadline is nearer than the queue,
the answers do not have to come from your own run.

The homework says it itself: "It's possible that your answers won't match
exactly. If it's the case, select the closest one." The course published
its own run in lesson 2.3, and those numbers are in the repository with
their provenance:

| Question | Answer | Where it comes from |
| --- | --- | --- |
| 1 | 3 | the agent starts the endpoint, makes the image and stops it |
| 2 | 4 | the Job tool takes at most four prompts, and it makes one image per prompt |
| 3 | $0.03 | the course's Job ran 210 s for four options at $2.07 per hour: $0.12 for the job and $0.03 for one image |

Those three are then the course's reference run, published in lesson 2.3,
and not a run of this project, and the submission should say so. The
provenance of every number is in the file that holds it.

Q4, Q5 and Q6 need no GPU at all. They are the verdicts of the judge, and
they come from the LLM endpoint in a couple of minutes. Those three are the
ones to run first, whatever else happens.

## Learning in public: the agent on our own idea

The homework asks for one more thing after the six questions: the agent
should work on the idea of Homework 1, with the judge given our own brief,
and the post should say something the judge caught or missed.

That run is one command, and it needs no GPU:

`@bash
export MEDIAGEN_LLM_API_KEY=...
mediagen showcase
`@

It judges the Nyeri card of the Module 1 run, the illustration in
`data/own_runs/assets/o01/illustration.png`, against a brief built from the
record of the origin, and writes the verdict to
`docs/showcase.generated.md`.

With a cluster, the agent makes the keyframe itself first:

`@bash
mediagen showcase --backend cluster
`@

That submits one Job, makes a keyframe from the origin's own prompt, and
judges that one. The seconds it took are in the file, because they are the
cost the post quotes.

The line the post needs is in the file, under "The verdict", and the draft
in [learning-in-public.md](learning-in-public.md) is where it goes.

## Cleaning up

The homework's note is the important one: a forgotten endpoint bills while it
is running.

`@bash
# what is running
squeue -u "$USER"
`@

The agent stops its own endpoint and cancels its own jobs in a `finally`,
so a run that ends normally leaves nothing behind. A run that was killed
does not, and the commands above find what is left:

`@bash
# the jobs of this project
scancel $(squeue -h -u "$USER" -o %j | grep -x agent)

# the endpoint directories
ls "$HOME/scratch/mediafactory/agent/"
`@

The endpoint job ends by itself when the agent stops it, and the image jobs
end when they are done, so in the normal case there is nothing to cancel.

## When it does not go through

| Symptom | Cause | What to do |
| --- | --- | --- |
| `Set MEDIAGEN_LLM_API_KEY` | no key in the environment | export it, and check that the shell the agent runs in is the one you exported it in |
| `token is not present` | the header never reached the endpoint | the key is not exported in this shell, or the command was pasted without the `-H` header |
| `credit_balance_exhausted` | the key is good and the balance behind it is empty | the command prints the steps itself: put credit behind the Token Factory balance, or point the agent at another endpoint. See [llm-key.md](llm-key.md) |
| `the endpoint at http://... could not be reached` | the login node cannot reach the compute node | check the address of the node, and run the agent on the node if it cannot |
| `the job 63600 ended without writing .../metrics.json` | the job failed | read the log in `$SCRATCH_ROOT/logs/agent_<job id>.out`; the usual cause is that the weights are not in the cache |
| `the driver on this node reports no usable GPU` | the node's card or driver is broken | the job submits itself again without that node. If it keeps happening, report the node to the cluster admins |
| `the endpoint is not running` | a tool was called after the endpoint was stopped | the agent should not do that, and the callback prints the calls when it does |
| The judge answers `error` | the model does not read images, or it did not answer in the shape | leave that model out: it cannot be the judge |
| `UnexpectedModelBehavior` | the judge kept answering RETRY without a problem and a fix | the validator asks it again a few times and then gives up; run the question again |

## What the numbers are worth

The course published the cost of its own endpoint and Job, and they are in
the repository with a provenance sidecar:

| Run | Seconds | Price | Cost | Per image |
| --- | ---: | ---: | ---: | ---: |
| The course's endpoint, one image | 261 | $2.07 per hour | $0.15 | $0.15 |
| The course's Job, four options | 210 | $2.07 per hour | $0.12 | $0.03 |
| This project's Job, four options | _from your run_ | $1.35 per hour | _from your run_ | _from your run_ |

Most of a run is the start and the model load, and not the generation: the
course's Job spent 202 of its 210 seconds on the start and the load, and 8
seconds on the four images together. A second Job would have paid the 202
seconds again, which is the whole reason the agent asks for four options in
one call.

On this cluster the price is the published rate of the card the job ran on,
because a cluster does not bill and there is no invoice to take the number
from. The seconds are the measurement, and they are the job's own, read from
the accounting database.
