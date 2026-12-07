"""The run's memory, and the rule that keeps a video behind a review.

Card is what the three tools share through the agent's dependencies. It
records what this run made and what the judge said about it:

- batches: the keyframe images each generation call returned;
- reviews: the judge's Review for each image;
- clips: the video, once it is made.

It has to exist, because the tools are separate function calls and the agent
is not allowed to be the one that remembers. The rule "no video without a
PASS" is code, in gate(), and the code reads the reviews the judge saved.
An agent that says it passed the review without calling the tool gets
nothing, because the review is not there.

Two runs do not mix: each run gets its own Card through deps.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - the import is only for the type
    from mediagen.agent.judge import Review

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The prompts per keyframe batch the Job tool takes at most.
MAX_OPTIONS = 4

#: The replay: what a recorded run returned, in this order. The first batch
#: holds two images the judge should reject, the second one an image it
#: should pass. The replay ignores what the prompts say: the second batch is
#: not better because of the judge's fix, it is the next recording.
KEYFRAME_BATCHES: list[list[str]] = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],
    ["02-first-image.png"],
]

#: The recorded clip the replay returns.
CLIP = "h100_k01_clip.mp4"


def fixtures_dir() -> Path:
    """Where the course's judge fixtures are.

    They are in the repository, so the judge reads the same bytes on every
    machine, and a run on a cluster reads the same bytes as a run on a
    laptop.
    """
    override = os.environ.get("MEDIAGEN_FIXTURES")
    if override:
        return Path(override)
    return REPO_ROOT / "data" / "course_fixtures" / "judge-fixtures"


@dataclass
class Card:
    """What one card run made, and what the judge said about it."""

    max_options: int = MAX_OPTIONS
    max_batches: int = 2
    batches: dict[tuple[str, ...], list[str]] = field(default_factory=dict)
    reviews: dict[str, "Review"] = field(default_factory=dict)
    clips: list[str] | None = None

    def options(self) -> list[str]:
        """Every keyframe option this card has, in the order they were made."""
        return [name for batch in self.batches.values() for name in batch]


def gate(card: Card, keyframe: str) -> str | None:
    """Why this keyframe can't become the card's video, or None if it can.

    Four checks, in the order that gives the agent the most useful reason:
    the card may already have its video, the keyframe has to be one of this
    card's options, it has to have been reviewed, and the review has to be a
    PASS. The last one is the one that matters: a RETRY sends the image back
    with a fix for the prompt.
    """
    if card.clips is not None:
        return "This card already has its video. Tell the user its name and stop."
    if keyframe not in card.options():
        return f"{keyframe} isn't one of this card's keyframe options."
    review = card.reviews.get(keyframe)
    if review is None:
        return f"{keyframe} hasn't been reviewed. Check it with review_image first."
    if review.verdict != "PASS":
        problems = "; ".join(review.problems)
        return f"{keyframe} got RETRY: {problems}. Fix for the prompt: {review.fix}"
    return None
