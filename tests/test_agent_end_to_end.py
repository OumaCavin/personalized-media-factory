"""The Module 2 loop, end to end, against a model that answers from a script.

The agent, its tools and its judge are the real pydantic-ai agents. The
model behind them is the fake in tests/fake_llm.py, which speaks the OpenAI
chat completions API and decides what to answer from the tools it is
offered and from the messages it has already seen.

What this proves is that the loop the homework measures works: the three
tool calls of the endpoint, the refusal of six prompts before any GPU is
touched, the four images of the Job, the cost of one of them, the verdicts
of the judge under both briefs, and the two reviews of the card.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from fake_llm import FakeLLM
from mediagen.agent.backends import ReplayBackend
from mediagen.agent.card import fixtures_dir
from mediagen.agent.models import MODEL_NAME, lesson_model
from mediagen.agent.runner import run_all


class FakeGpu:
    """A GPU that answers with files, the way a Job does.

    One image per prompt, and the seconds the job held the GPU, which is
    what the cost of an image is computed from.
    """

    name = "fake"
    price_per_hour = 2.07

    def __init__(self, out: Path) -> None:
        self.out = out
        self.last_job_seconds = 210.0
        self.jobs = 0
        self.started = 0
        self.stopped = 0

    def start_endpoint(self, model: str) -> str:
        self.started += 1
        return f"The {model} endpoint is ready"

    def stop_endpoint(self, model: str) -> str:
        self.stopped += 1
        return f"The {model} endpoint is stopped"

    def generate_image(self, prompt: str) -> str:
        path = self.out / "image-0.png"
        path.write_bytes(b"not really an image")
        return str(path)

    def generate_keyframe_options(self, prompts: list[str]) -> tuple[list[str], float]:
        self.jobs += 1
        paths = []
        for index, _ in enumerate(prompts):
            path = self.out / f"option-{index}.png"
            path.write_bytes(b"not really an image")
            paths.append(str(path))
        return paths, self.last_job_seconds

    def generate_video(self, prompt: str, keyframe: str) -> tuple[str, float]:
        return "clip.mp4", 12.0

    def cleanup(self) -> None:
        return None


def test_the_six_questions_are_answered_by_a_run(monkeypatch, tmp_path):
    """Every question of the homework, measured by the run itself."""
    fake = FakeLLM(fixtures_dir())
    base = fake.start()
    monkeypatch.setenv("MEDIAGEN_LLM_BASE_URL", base)
    monkeypatch.setenv("MEDIAGEN_LLM_API_KEY", "test-key")
    gpu = FakeGpu(tmp_path)
    try:
        answers = asyncio.run(
            run_all(gpu, lesson_model(), MODEL_NAME, replay_backend=ReplayBackend())
        )
    finally:
        fake.stop()

    values = {answer.number: answer.answer for answer in answers}
    assert values[1] == "3", answers
    assert values[2] == "4", answers
    assert values[3] == "$0.030", answers
    assert values[4] == "2", answers
    assert values[5] == "15", answers
    assert values[6] == "2", answers

    # The endpoint is started and stopped, and the Job that made the four
    # images is the only one that ran: the refused call of six prompts never
    # reached the GPU.
    assert gpu.started == 1
    assert gpu.stopped == 1
    assert gpu.jobs == 1, "a refused call must not start a Job"


def test_the_tool_calls_are_the_three_of_the_endpoint(monkeypatch, tmp_path):
    """The count of the first question is the count of the calls."""
    fake = FakeLLM(fixtures_dir())
    base = fake.start()
    monkeypatch.setenv("MEDIAGEN_LLM_BASE_URL", base)
    monkeypatch.setenv("MEDIAGEN_LLM_API_KEY", "test-key")
    gpu = FakeGpu(tmp_path)
    try:
        answers = asyncio.run(
            run_all(
                gpu,
                lesson_model(),
                MODEL_NAME,
                questions=(1,),
                replay_backend=ReplayBackend(),
            )
        )
    finally:
        fake.stop()

    evidence = answers[0].evidence[0]
    assert evidence == (
        "tool calls: start_endpoint, generate_image, stop_endpoint"
    ), evidence


def test_the_judge_answers_the_two_briefs_differently(monkeypatch, tmp_path):
    """The short brief passes the image the full brief rejects."""
    from mediagen.agent.runner import run_q4, run_q5

    fake = FakeLLM(fixtures_dir())
    base = fake.start()
    monkeypatch.setenv("MEDIAGEN_LLM_BASE_URL", base)
    monkeypatch.setenv("MEDIAGEN_LLM_API_KEY", "test-key")
    try:
        short = asyncio.run(run_q4(MODEL_NAME))
        full = asyncio.run(run_q5(MODEL_NAME))
    finally:
        fake.stop()

    assert short.answer == "2", short.evidence
    assert full.answer == "15", full.evidence
