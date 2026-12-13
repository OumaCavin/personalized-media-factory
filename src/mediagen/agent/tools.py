"""The agent's tools.

Six of them, and the rules they enforce are in the code rather than in the
instructions:

- start_endpoint and stop_endpoint: the GPU is acquired and released. The
  agent decides when, and an endpoint that is still running bills.
- generate_image: one image from the GPU that is running.
- view_image: the agent looks at the image it made, so a picture that does
  not match the request is caught before it becomes a video.
- generate_keyframe_options: up to MAX_OPTIONS images in one GPU start. More
  than that is refused before any GPU is touched.
- review_image: the judge on one of this card's own options, once per image.
- generate_video: a video, but only from a keyframe that got a PASS.

The session holds the backend and the judge, so two runs do not mix, and the
card holds what the run made, so the rules cannot be talked around.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic_ai import RunContext

from mediagen.agent.card import Card, fixtures_dir, gate
from mediagen.agent.judge import Review, judge

#: The idea the homework uses, so that the run is the course's run.
IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)

#: The keyframe has the video's shape, so nothing is cropped later.
KEYFRAME_SIZE = (832, 480)

MEDIA_INSTRUCTIONS = """
You make the keyframe for an animated card, based on the idea the user gives you.

You run the image model on a GPU. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()

JOB_INSTRUCTIONS = """
You make keyframe options for an animated card, based on the idea the user gives you.

Write 4 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()

REVIEW_INSTRUCTIONS = """
You make an animated card from the brief the user gives you.

1. Write 4 different prompts for the keyframe and generate them with one call
   to generate_keyframe_options.
2. Check every option with review_image.
3. If no option got PASS, call generate_keyframe_options once more, with prompts
   changed by the reviews' fix, and check the new options with review_image.
4. If an option got PASS, call generate_video once, with that keyframe and a prompt
   that says what moves: a slow camera drift, softly falling leaves, twinkling lights.
   No people, no faces, no text.
5. Tell the user the clip's name and which keyframe passed. Nobody reviewed the clip
   itself, so don't say the clip is good.
6. If no option got PASS, tell the user why there is no video.
""".strip()


class MediaSession:
    """One agent run: the GPU, the judge, and the card the run builds.

    The tools are its methods, so a session is the unit of a run: two runs
    get two sessions, two cards and two judges.
    """

    def __init__(
        self,
        backend: Any,
        judge_agent: Any,
        card: Card | None = None,
    ) -> None:
        self.backend = backend
        self.judge_agent = judge_agent
        self.card = card if card is not None else Card()
        #: (path, prompt) of every image this run made, for the gallery.
        self.options: list[tuple[str, str]] = []
        #: The seconds the last GPU job was held for.
        self.job_seconds = 0.0
        #: The seconds the last video was made for.
        self.video_seconds = 0.0

    # -- the GPU ------------------------------------------------------------
    def start_endpoint(self, model: Literal["sana"]) -> str:
        """Start a GPU for the model and wait until it is ready.

        sana generates images. It takes several minutes. A running endpoint
        is reused.
        """
        return self.backend.start_endpoint(model)

    def stop_endpoint(self, model: Literal["sana"]) -> str:
        """Stop the GPU for the model. Call it as soon as you don't need it.

        start_endpoint starts it again.
        """
        return self.backend.stop_endpoint(model)

    def generate_image(self, prompt: str) -> str:
        """Generate an image with the sana endpoint, save it and return the path."""
        path = self.backend.generate_image(prompt)
        self.options.append((path, prompt))
        return path

    def generate_keyframe_options(self, ctx: RunContext[Card], prompts: list[str]) -> list[str]:
        """Generate one image per prompt as keyframe options, and return their names.

        Send different prompts for the same idea, then check each image with
        review_image. At most MAX_OPTIONS prompts: more than that is refused
        before any GPU is touched.
        """
        from pydantic_ai import ModelRetry

        card: Card = ctx.deps
        if not 1 <= len(prompts) <= card.max_options:
            raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")

        key = tuple(prompts)
        if key in card.batches:
            # The same prompts again: the same images, and the batch counts once.
            return card.batches[key]
        if len(card.batches) >= card.max_batches:
            return (
                "Stop: no keyframe batches left. Make the video from a keyframe "
                "that got PASS, or tell the user none did."
            )

        paths, seconds = self.backend.generate_keyframe_options(prompts)
        self.job_seconds = seconds
        card.batches[key] = paths
        for path, prompt in zip(paths, prompts):
            self.options.append((path, prompt))
        return paths

    # -- looking -----------------------------------------------------------
    def view_image(self, path: str) -> Any:
        """Look at an image, so the agent can check it before the video.

        This is the tool of lesson 2.2. The image model can ignore part of
        the prompt, and an agent that never looks at its own image goes on
        to make a video of the wrong picture: the course's own run made an
        advertisement with a desk lamp, a window and a laptop, and no
        person at all, because nobody looked.

        The bytes go back to the model as well as the path, because a path
        is not something a model can see.
        """
        from pydantic_ai import BinaryContent, ToolReturn

        file = Path(path)
        return ToolReturn(
            return_value=f"Image {path} is attached",
            content=[
                BinaryContent(
                    data=file.read_bytes(),
                    media_type=f"image/{file.suffix.lstrip('.')}",
                )
            ],
        )

    # -- the judge ----------------------------------------------------------
    async def review_image(self, ctx: RunContext[Card], image: str) -> Review:
        """Check a keyframe option against the brief before making a video from it.

        Pass one of the file names generate_keyframe_options returned.
        Returns PASS, or RETRY with the problems and a fix for the prompt.
        """
        from pydantic_ai import ModelRetry

        card: Card = ctx.deps
        if image not in card.options():
            raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
        if image not in card.reviews:
            # One review per image: asking again is no second vote.
            result = await judge(
                self.judge_agent,
                self.resolve_image(image),
                usage=ctx.usage,
            )
            card.reviews[image] = result.output
        return card.reviews[image]

    # -- the video ----------------------------------------------------------
    def generate_video(self, ctx: RunContext[Card], prompt: str, keyframe: str) -> str:
        """Make a 5-second clip from a keyframe that got PASS from review_image.

        The prompt says what moves in the clip.
        """
        from pydantic_ai import ModelRetry

        card: Card = ctx.deps
        refusal = gate(card, keyframe)
        if refusal:
            raise ModelRetry(refusal)
        clip, seconds = self.backend.generate_video(prompt, keyframe)
        self.video_seconds = seconds
        card.clips = [clip]
        return clip

    # -- helpers ------------------------------------------------------------
    def resolve_image(self, name: str) -> Path:
        """Where an image is.

        A replay returns the file names of the fixtures, and a GPU backend
        returns the paths it wrote. Both are resolved here, so the judge
        reads the same bytes either way.
        """
        path = Path(name)
        if path.is_file():
            return path
        return fixtures_dir() / name

    def stop_everything(self) -> None:
        """Leave nothing running, whatever happened to the agent."""
        self.backend.cleanup()
