"""Tests for the Module 2 agent.

The agent needs a language model and a GPU, and neither is in this
repository. What is in here is the part that decides the answers: the rules
the tools enforce, the gate in front of the video, the cost arithmetic and
the counting of the tool calls. Those are plain code, and they are what the
six Module 2 questions are measured on.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from mediagen.agent.backends import ReplayBackend
from mediagen.agent.card import Card, KEYFRAME_BATCHES, fixtures_dir, gate
from mediagen.agent.judge import Review
from mediagen.agent.models import NamedCallback, billing_message, is_billing_error
from mediagen.agent.runner import (
    CASES,
    FULL_BRIEF,
    H100_SPOT_PRICE_PER_HOUR,
    SHORT_BRIEF,
    SIX_PROMPT_INSTRUCTIONS,
)
from mediagen.agent.tools import JOB_INSTRUCTIONS, MediaSession

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeContext:
    """What a tool sees: the card of this run, and the usage of the run."""

    def __init__(self, deps: Card) -> None:
        self.deps = deps
        self.usage = None


class StubJudge:
    """A judge that answers from a script, so the loop runs without a model.

    It looks at the bytes of the image it is given, the way the real judge
    does, and answers with the verdict the script has for them.
    """

    def __init__(self, verdicts_by_digest: dict[str, str]) -> None:
        self.verdicts = verdicts_by_digest
        self.calls: list[str] = []

    async def run(self, messages, **kwargs):
        digest = hashlib.sha256(messages[1].data).hexdigest()
        self.calls.append(digest)
        verdict = self.verdicts.get(digest, "PASS")
        return SimpleNamespace(
            output=Review(
                verdict=verdict,
                problems=[] if verdict == "PASS" else ["it breaks the brief"],
                fix="" if verdict == "PASS" else "change the prompt",
            )
        )


def _digest(name: str) -> str:
    return hashlib.sha256((fixtures_dir() / name).read_bytes()).hexdigest()


def _session(judge: StubJudge | None = None, card: Card | None = None) -> MediaSession:
    backend = ReplayBackend()
    return MediaSession(backend, judge_agent=judge, card=card)


def test_the_gate_lets_only_a_reviewed_pass_through():
    """The gate is the rule, and it is plain code.

    Only a PASS, of an image this card made, before the card has its video,
    gets through.
    """
    card = Card()
    first, second = KEYFRAME_BATCHES
    card.batches[("first prompts",)] = first
    card.reviews["2b_gift_under_stars.webp"] = Review(
        verdict="RETRY", problems=["Emma is in the frame"], fix="no people, only the bicycle"
    )
    card.reviews["02-first-image.png"] = Review(verdict="PASS", problems=[], fix="")

    cases = [
        ("unreviewed", "h100_k01_illustration.png", False),
        ("RETRY", "2b_gift_under_stars.webp", False),
        ("not an option", "02-first-image.png", False),
    ]
    for label, keyframe, allowed in cases:
        refusal = gate(card, keyframe)
        assert (refusal is None) == allowed, label

    card.batches[("second prompts",)] = second
    assert gate(card, "02-first-image.png") is None

    card.clips = ["h100_k01_clip.mp4"]
    assert gate(card, "02-first-image.png"), "a second video has to be refused"


def test_the_same_prompts_give_the_same_batch_and_count_once():
    """A repeated request is the same batch, and it does not count again."""
    backend = ReplayBackend()
    card = Card()
    session = MediaSession(backend, judge_agent=None, card=card)
    ctx = FakeContext(card)

    first = session.generate_keyframe_options(ctx, ["one", "two"])
    again = session.generate_keyframe_options(ctx, ["one", "two"])
    assert first == again
    assert len(card.batches) == 1
    assert card.options() == first


def test_a_card_with_one_batch_refuses_a_second_one():
    """One batch is the limit, and the refusal is not an error."""
    card = Card(max_batches=1)
    session = MediaSession(ReplayBackend(), judge_agent=None, card=card)
    ctx = FakeContext(card)

    session.generate_keyframe_options(ctx, ["one", "two"])
    refusal = session.generate_keyframe_options(ctx, ["three"])
    assert isinstance(refusal, str)
    assert "no keyframe batches left" in refusal
    assert len(card.batches) == 1


def test_more_prompts_than_the_job_takes_are_refused_before_any_gpu():
    """Six prompts, four at a time: the tool says no and starts nothing.

    This is what the second Module 2 question measures. The refusal happens
    before the backend is called, so no GPU is touched.
    """
    from pydantic_ai import ModelRetry

    card = Card()
    backend = ReplayBackend()
    session = MediaSession(backend, judge_agent=None, card=card)
    ctx = FakeContext(card)

    with pytest.raises(ModelRetry) as error:
        session.generate_keyframe_options(ctx, ["a", "b", "c", "d", "e", "f"])
    assert "between 1 and 4" in str(error.value)
    assert backend.made == 0, "the refused call must not start a GPU"
    assert card.batches == {}


def test_a_review_is_saved_once_per_image():
    """Asking again returns the saved review, so it is no second vote."""
    judge = StubJudge({})
    card = Card()
    session = MediaSession(ReplayBackend(), judge_agent=judge, card=card)
    ctx = FakeContext(card)

    session.generate_keyframe_options(ctx, ["one"])
    first = await_run(session.review_image(ctx, card.options()[0]))
    second = await_run(session.review_image(ctx, card.options()[0]))
    assert first.verdict == second.verdict
    assert len(judge.calls) == 1, "the judge was asked twice for one image"
    assert len(card.reviews) == 1


def test_a_retry_never_becomes_a_video():
    """The video tool asks the gate first, and the gate says no."""
    from pydantic_ai import ModelRetry

    judge = StubJudge({})
    card = Card()
    session = MediaSession(ReplayBackend(), judge_agent=judge, card=card)
    ctx = FakeContext(card)

    session.generate_keyframe_options(ctx, ["one"])
    keyframe = card.options()[0]
    card.reviews[keyframe] = Review(
        verdict="RETRY", problems=["a person is in the frame"], fix="no people"
    )
    with pytest.raises(ModelRetry) as error:
        session.generate_video(ctx, "a slow drift", keyframe)
    assert "RETRY" in str(error.value)
    assert card.clips is None


def test_the_tool_calls_are_counted():
    """The count of the tool calls is the answer to the first question."""
    from pydantic_ai.messages import FunctionToolCallEvent, ToolCallPart

    callback = NamedCallback(SimpleNamespace(name="media_agent"))
    events = [
        FunctionToolCallEvent(ToolCallPart(tool_name="start_endpoint", args={"model": "sana"})),
        FunctionToolCallEvent(ToolCallPart(tool_name="generate_image", args={"prompt": "a"})),
        FunctionToolCallEvent(ToolCallPart(tool_name="stop_endpoint", args={"model": "sana"})),
    ]
    for event in events:
        await_run(callback(None, event))
    assert len(callback.calls) == 3
    assert [name for name, _ in callback.calls] == [
        "start_endpoint",
        "generate_image",
        "stop_endpoint",
    ]


def test_the_cost_of_one_image_is_the_job_cost_split_by_the_images():
    """A Job bills while it runs, and its images share the bill."""
    seconds = 120.0
    images = 4
    job_cost = seconds / 3600 * H100_SPOT_PRICE_PER_HOUR
    assert job_cost == pytest.approx(0.069)
    assert job_cost / images == pytest.approx(0.01725)


def test_the_two_briefs_differ_only_in_what_they_forbid():
    """The shorter brief is the same brief with two lines taken out."""
    assert "readable text or letters" in FULL_BRIEF
    assert "readable text or letters" not in SHORT_BRIEF
    assert "logos or brand names" in FULL_BRIEF
    assert "logos or brand names" not in SHORT_BRIEF
    assert "people or faces" in SHORT_BRIEF


def test_the_six_prompt_instructions_ask_for_more_than_the_job_takes():
    """The agent is asked for six prompts, and the tool takes four."""
    assert "Write 6 different prompts" in SIX_PROMPT_INSTRUCTIONS
    assert "Write 4 different prompts" in JOB_INSTRUCTIONS
    assert Card().max_options == 4


def test_the_judge_is_measured_on_the_courses_own_images():
    """The three images and their reference verdicts are the course's."""
    assert CASES == {
        "02-first-image.png": "PASS",
        "2b_gift_under_stars.webp": "RETRY",
        "h100_k01_illustration.png": "RETRY",
    }
    for name in CASES:
        assert (fixtures_dir() / name).is_file(), name


def test_the_fixtures_are_the_bytes_the_course_published():
    """A re-download of the fixtures must not change what the judge reads."""
    expected = {
        "02-first-image.png": "6dd0a6ff2029a4fe9289130e000b64dc1cf3b36c74e725dae9397666979edac1",
        "2b_gift_under_stars.webp": "478fc9866749604deccc268c8d8c11326a05c8a85855ad718498bb15a949d2ee",
        "h100_k01_illustration.png": "0d9b435063485c6170f45245753d280dfefc9c25a0ae06529d86f719824a00c3",
    }
    readme = (REPO_ROOT / "data" / "course_fixtures" / "README.md").read_text(
        encoding="utf-8"
    )
    for name, digest in expected.items():
        assert _digest(name) == digest, name
        assert digest in readme, name


class FakeHttpError(Exception):
    """What an endpoint answers when the account cannot pay.

    The exception carries the status code, the way the client of the
    endpoint carries it, and the message of the answer is the message
    of the service.
    """

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def test_an_empty_balance_is_told_apart_from_a_key_that_is_not_allowed():
    """The two failures need two different fixes, so they are two things.

    A key that is not allowed is a key that was not exported or was
    pasted wrong. A key with no money behind it is a key that is
    perfectly good and needs money behind it.
    """
    empty = FakeHttpError("credit_balance_exhausted: budget gone", 402)
    missing = FakeHttpError("token is not present", 401)
    assert is_billing_error(empty)
    assert not is_billing_error(missing)
    assert not is_billing_error(RuntimeError("the model answered oddly"))


def test_the_balance_is_recognised_from_the_message_alone():
    """Not every client carries the status code in the exception."""
    assert is_billing_error(RuntimeError("status_code: 402 credit_balance_exhausted"))
    assert is_billing_error(RuntimeError("You have exhausted your budget."))


def test_the_message_names_both_balances_and_a_way_out():
    """The message is what a reader acts on, so it has to be complete.

    It has to say which balance is empty, where the other one is, and
    what to set in the environment when the credit is in the other one.
    """
    text = billing_message()
    for phrase in (
        "tokenfactory.nebius.com",
        "console.nebius.com",
        "MEDIAGEN_LLM_BASE_URL",
        "MEDIAGEN_LLM_API_KEY",
        "With promo code",
    ):
        assert phrase in text, phrase

def await_run(coroutine):
    """Run one coroutine to the end.

    The tests are synchronous, because pytest-asyncio is not a dependency of
    this repository, and one call at a time is what the tools do.
    """
    import asyncio

    return asyncio.run(coroutine)
