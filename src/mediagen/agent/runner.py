"""The six questions of Module 2, and the answers they produce.

Each question is a run of the agent or of the judge, and each answer is
counted from what happened rather than typed in:

Q1  how many tool calls the agent made, with the Endpoint tool;
Q2  how many images the Jobs make, when the agent is asked for more prompts
    than the Job tool takes;
Q3  what one image of that Job cost, at the price of the GPU that ran it;
Q4  how many of the three test images the judge passed, with the shorter
    brief;
Q5  how many of the fifteen verdicts match the reference, with the full
    brief;
Q6  how many reviews the card holds after the review-and-retry loop with one
    batch.

The runner writes what it measured to a file, the same way the Module 1
answers are written, so that the numbers in the documents come from a run
and not from a prose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mediagen.agent.card import Card, fixtures_dir
from mediagen.agent.judge import image_judge_for, judge
from mediagen.agent.models import NamedCallback, token_factory_model
from mediagen.agent.tools import (
    IDEA,
    JOB_INSTRUCTIONS,
    MEDIA_INSTRUCTIONS,
    REVIEW_INSTRUCTIONS,
    MediaSession,
)

#: The images the judge is tested on, and the verdict each one has.
#:
#: These are the course's three fixtures and the course's reference verdicts,
#: so a run here can be compared with the course's run. A reference verdict
#: is a label, and a label can be wrong: the course says to look at the image
#: before deciding that the model is the one that is wrong.
CASES: dict[str, str] = {
    "02-first-image.png": "PASS",  # 1.2: the telescope on snow under the stars
    "2b_gift_under_stars.webp": "RETRY",  # 1.1: everything the brief asks for, and Emma
    "h100_k01_illustration.png": "RETRY",  # 1.4: a signature in the bottom-right corner
}

#: The full brief of the judge, the one the course uses in lesson 2.4.
#:
#: It is Emma's card, because that is the card the three test images were
#: made for. The media agent of lesson 2.3 makes Leo's card, and that idea
#: is in IDEA. Two cards, two briefs: the judge that checks the course's
#: fixtures has to be given the course's brief, or it checks them against
#: the wrong card and every verdict is a RETRY.
FULL_BRIEF = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces, readable text or letters, logos or brand names
""".strip()

#: The shorter brief of Q4: the judge only checks what the brief says, so a
#: brief that leaves the letters and the logos out leaves them out of the
#: verdict too. The image with the signature in the corner is then a PASS.
SHORT_BRIEF = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces
""".strip()

#: The job instructions of Q2: the agent is asked for more prompts than the
#: Job tool takes, so the tool refuses the first call.
SIX_PROMPT_INSTRUCTIONS = JOB_INSTRUCTIONS.replace(
    "Write 4 different prompts for the idea and generate them with one call to",
    "Write 6 different prompts for the idea and generate them with one call to",
)

#: The price of an H100 spot GPU, the one the course quotes in lesson 1.5
#: and the one the homework's cost formula names.
H100_SPOT_PRICE_PER_HOUR = 2.07

#: The price of an L40S on demand, for a run on a shared cluster. The
#: cluster does not bill, so a cluster run is costed at the published price
#: of a comparable GPU in AI Cloud, and that price is an estimate.
L40S_PRICE_PER_HOUR = 1.35


@dataclass
class QuestionAnswer:
    """One question, the answer, and the evidence behind it."""

    number: int
    question: str
    answer: str
    evidence: list[str] = field(default_factory=list)


async def run_q1(backend: Any, model: Any) -> QuestionAnswer:
    """How many tool calls did the agent make?

    The agent is told to start the endpoint, generate the image and stop the
    endpoint, and the calls are counted as they happen.
    """
    from pydantic_ai import Agent

    session = MediaSession(backend, judge_agent=None)
    agent = Agent(
        name="media_agent",
        model=model,
        tools=[session.start_endpoint, session.stop_endpoint, session.generate_image],
        instructions=MEDIA_INSTRUCTIONS,
    )
    callback = NamedCallback(agent)
    try:
        await agent.run(IDEA, event_stream_handler=callback)
    finally:
        session.stop_everything()

    calls = ", ".join(name for name, _ in callback.calls)
    return QuestionAnswer(
        1,
        "How many tool calls did the agent make?",
        str(len(callback.calls)),
        [f"tool calls: {calls}"] if calls else [],
    )


async def run_q2(backend: Any, model: Any) -> QuestionAnswer:
    """How many images did the Jobs make?

    The agent is asked for six prompts and the Job tool takes at most four.
    The first call is refused before any GPU is touched, and the agent asks
    again with what the tool accepts.
    """
    from pydantic_ai import Agent

    card = Card()
    session = MediaSession(backend, judge_agent=None, card=card)
    agent = Agent(
        name="job_agent",
        model=model,
        deps_type=Card,
        tools=[session.generate_keyframe_options],
        output_type=list[str],
        instructions=SIX_PROMPT_INSTRUCTIONS,
    )
    callback = NamedCallback(agent)
    try:
        await agent.run(IDEA, deps=card, event_stream_handler=callback)
    finally:
        session.stop_everything()

    calls = ", ".join(name for name, _ in callback.calls)
    return QuestionAnswer(
        2,
        "How many images did the Jobs make (len(options))?",
        str(len(card.options())),
        [
            f"tool calls: {calls}" if calls else "",
            f"images: {', '.join(card.options())}",
        ],
    )


async def run_q3(job_seconds: float, images: int, price_per_hour: float) -> QuestionAnswer:
    """What did one image from the Q2 Job cost?

    A Job bills only while it runs, and the homework's formula is the
    homework's: the seconds the job ran, times the price of the GPU, over
    the number of images the job made.

    The price is the price of the GPU that ran the job. On the course's
    platform that is the H100 spot price of $2.07 per hour. A run on a shared
    cluster is costed at the published price of a comparable GPU instead,
    and that price is an estimate rather than an invoice, because a cluster
    does not bill at all.
    """
    job_cost = job_seconds / 3600 * price_per_hour
    per_image = job_cost / images if images else 0.0
    at_course_price = (
        job_seconds / 3600 * H100_SPOT_PRICE_PER_HOUR / images if images else 0.0
    )
    evidence = [
        f"job ran {job_seconds:.0f} s",
        f"job cost ${job_cost:.4f} at ${price_per_hour} per GPU hour",
        f"{images} images in the job",
    ]
    if price_per_hour != H100_SPOT_PRICE_PER_HOUR:
        evidence.append(
            f"the same job at the course's H100 spot price of "
            f"${H100_SPOT_PRICE_PER_HOUR} per hour would cost "
            f"${at_course_price:.3f} per image"
        )
    return QuestionAnswer(
        3,
        "What did one image from the Q2 Job cost, in USD?",
        f"${per_image:.3f}",
        evidence,
    )


async def run_q4(model_name: str) -> QuestionAnswer:
    """How many of the three images got PASS with the shorter brief?"""
    agent = image_judge_for(token_factory_model(model_name), SHORT_BRIEF)
    verdicts: list[str] = []
    for name in CASES:
        result = await judge(agent, fixtures_dir() / name)
        verdicts.append(f"{name}: {result.output.verdict}")
    passes = sum(1 for verdict in verdicts if verdict.endswith("PASS"))
    return QuestionAnswer(
        4,
        "How many of the 3 images got PASS?",
        str(passes),
        [f"reference: {CASES[name]}" for name in CASES] + verdicts,
    )


async def run_q5(model_name: str, repeats: int = 5) -> QuestionAnswer:
    """How many of the fifteen verdicts match the reference?"""
    agent = image_judge_for(token_factory_model(model_name), FULL_BRIEF)
    matches = 0
    detail: list[str] = []
    for name, expected in CASES.items():
        verdicts = []
        for _ in range(repeats):
            result = await judge(agent, fixtures_dir() / name)
            matches += int(result.output.verdict == expected)
            verdicts.append(result.output.verdict)
        detail.append(f"{name}: reference {expected}, got {', '.join(verdicts)}")
    return QuestionAnswer(
        5,
        "How many of the 15 verdicts match the reference?",
        str(matches),
        detail,
    )


async def run_q6(backend: Any, model: Any, judge_model_name: str) -> QuestionAnswer:
    """How many reviews are in card.reviews after the run?

    The card gets one keyframe batch, so the tools refuse a second batch and
    refuse a video without a PASS. The first batch holds the two images that
    break the brief.

    The generation tools are the replay here, the way they are in lesson
    2.4: the point of the question is the control flow around the judge, and
    the replay holds the two images the reference labels reject.
    """
    from pydantic_ai import Agent

    card = Card(max_batches=1)
    session = MediaSession(
        backend,
        judge_agent=image_judge_for(token_factory_model(judge_model_name), FULL_BRIEF),
        card=card,
    )
    agent = Agent(
        name="media_agent",
        model=model,
        deps_type=Card,
        tools=[
            session.generate_keyframe_options,
            session.review_image,
            session.generate_video,
        ],
        instructions=REVIEW_INSTRUCTIONS,
    )
    callback = NamedCallback(agent)
    try:
        await agent.run(FULL_BRIEF, deps=card, event_stream_handler=callback)
    finally:
        session.stop_everything()

    calls = ", ".join(name for name, _ in callback.calls)
    reviews = ", ".join(
        f"{name}: {review.verdict}" for name, review in card.reviews.items()
    )
    return QuestionAnswer(
        6,
        "How many reviews are in card.reviews after the run?",
        str(len(card.reviews)),
        [
            f"tool calls: {calls}" if calls else "",
            f"reviews: {reviews}" if reviews else "",
            f"clips: {card.clips}" if card.clips else "no video was made",
        ],
    )


async def run_all(
    backend: Any,
    model: Any,
    judge_model_name: str,
    questions: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    replay_backend: Any = None,
) -> list[QuestionAnswer]:
    """Run the questions, in order, and return the answers.

    Q3 reads the Job of Q2, so the two are run together. Q6 runs on the
    replay, because its generation tools are the replay in lesson 2.4.
    """
    answers: list[QuestionAnswer] = []
    job_seconds = 0.0
    images = 0

    if 1 in questions:
        answers.append(await run_q1(backend, model))
    if 2 in questions or 3 in questions:
        q2 = await run_q2(backend, model)
        if 2 in questions:
            answers.append(q2)
        job_seconds = float(getattr(backend, "last_job_seconds", 0.0))
        images = len(card_options(q2))
    if 3 in questions:
        price = float(getattr(backend, "price_per_hour", H100_SPOT_PRICE_PER_HOUR))
        answers.append(await run_q3(job_seconds, images, price))
    if 4 in questions:
        answers.append(await run_q4(judge_model_name))
    if 5 in questions:
        answers.append(await run_q5(judge_model_name))
    if 6 in questions:
        answers.append(await run_q6(replay_backend or backend, model, judge_model_name))

    return answers


def card_options(answer: QuestionAnswer) -> list[str]:
    """The images the Job of Q2 made, read back from the answer's evidence."""
    for item in answer.evidence:
        if item.startswith("images: "):
            return [
                name.strip() for name in item[len("images: "):].split(",") if name.strip()
            ]
    return []


def render(answers: list[QuestionAnswer], backend_name: str, judge_model: str) -> str:
    """The answers file, in the shape the Module 1 answers file has."""
    lines = [
        "# Module 2 answers",
        "",
        "## Homework 2: Media Agent",
        "",
        f"Backend: {backend_name}. Judge model: {judge_model}.",
        "",
        "| # | Question | Answer |",
        "| --- | --- | --- |",
    ]
    for answer in answers:
        lines.append(f"| {answer.number} | {answer.question} | {answer.answer} |")
    lines.append("")
    lines.append("### What each answer was measured from")
    lines.append("")
    for answer in answers:
        lines.append(f"**Q{answer.number}. {answer.question}**")
        lines.append("")
        for item in answer.evidence:
            if item:
                lines.append(f"- {item}")
        lines.append("")
    return chr(10).join(lines)
