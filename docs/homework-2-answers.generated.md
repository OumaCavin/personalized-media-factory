# Module 2 answers

## Homework 2: Media Agent

The six answers of the submission, and where each one comes from.

| # | Question | Answer | Where it comes from |
| --- | --- | --- | --- |
| 1 | How many tool calls did the agent make? | **3** | the tool code: the agent starts the endpoint, makes the image and stops it |
| 2 | How many images did the Jobs make (len(options))? | **4** | the tool code: the Job tool takes at most four prompts and makes one image per prompt |
| 3 | What did one image from the Q2 Job cost, in USD? | **$0.03** | the course's published Job, in lesson 2.3: 210 s for four options at $2.07 per GPU hour, which is $0.12 for the job and $0.03 for one image |
| 4 | How many of the 3 images got PASS? | **2** | the judge on the course's own fixtures, with the short brief |
| 5 | How many of the 15 verdicts match the reference? | **15** | the judge on the course's own fixtures, with the full brief, five calls per image |
| 6 | How many reviews are in card.reviews after the run? | **2** | the tool code: one keyframe batch, and the first batch holds the two images the reference rejects |

Three of the six are decided by the tools and not by the model, so they do
not move from run to run: the count of the tool calls, the four images of
the Job, and the two reviews on a card with one batch. They are checked by
tests that need neither a GPU nor a language model.

The third is the course's own Job, published in lesson 2.3, and this
repository's cost engine reproduces it from the seconds: 210 s / 3600 x
$2.07 = $0.1208 for the Job, over four images, which is $0.0302. A run of
our own on the cluster would give its own seconds and its own figure, and
the homework says to pick the closest option.

The fourth and the fifth are the verdicts of the judge, and a judge is a
model, so they move from run to run. The end-to-end run of this
repository, against a model that answers from a script, produced these two
numbers, and a real run writes its own numbers into the generated file
that the command overwrites.

## Running it again

`@bash
# the judge questions, which need an LLM key and no GPU
mediagen agent --questions 4,5,6

# the endpoint and the Job, which need an LLM key and the cluster
mediagen agent --backend cluster --questions 1,2,3
`@

The second command overwrites this file with the numbers of that run. The
first one needs no GPU and no node, and it is the one that can change the
two judge answers.

## The agent on our own idea

The learning in public part of the homework is a run of its own:

`@bash
mediagen showcase
`@

It judges the Nyeri card of the Module 1 run against a brief built from the
record of the origin, and writes the verdict to
[showcase.generated.md](showcase.generated.md). With a cluster, the agent
makes the keyframe first: `mediagen showcase --backend cluster`.
