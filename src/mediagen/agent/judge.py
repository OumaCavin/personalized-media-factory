"""The judge: a separate model that says whether an image meets the brief.

The judge is not the agent. The agent made the image and has an interest in
it, so it is given its own model, its own instructions and one job: compare
the image with the brief and return a verdict.

The verdict is a structured answer, not free text, because the application
has to act on it:

- PASS lets the image go on to the video;
- RETRY sends it back, with the problems and a fix for the prompt.

A RETRY without a problem or a fix gives the agent nothing to change, so the
validator refuses it and the model is asked again. A valid answer can still
be wrong: how often it agrees with the reference verdicts is a measurement,
and Module 2 measures it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, model_validator

class Review(BaseModel):
    """What the judge says about one image."""

    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self) -> "Review":
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


def judge_instructions(brief: str) -> str:
    """The judge's instructions, with the brief in them.

    The judge only checks what the brief says. A brief that leaves out the
    letters on a poster leaves them out of the verdict as well, and that is
    what the Module 2 question about a shorter brief measures.
    """
    return f"""
You review keyframes for an animated card. Compare the image with the brief:

{brief}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip()


def image_judge_for(model: Any, brief: str) -> Any:
    """The judge agent, for one model and one brief.

    It is made by a function of the model, so the same brief can be judged
    by several models and compared, and so a shorter brief can be judged by
    the same model as a longer one.
    """
    from pydantic_ai import Agent

    return Agent(
        model=model,
        name="image_judge",
        output_type=Review,
        instructions=judge_instructions(brief),
    )


def image_content(path: Path) -> Any:
    """One image as the content the judge reads."""
    from pydantic_ai import BinaryContent

    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Any, image: Path, **kwargs: Any) -> Any:
    """One judge call on one image. The run's output is the Review."""
    return await agent.run(["Review this image.", image_content(image)], **kwargs)
