"""The language models the agent and the judge run on.

The course runs them on Nebius Token Factory, an OpenAI-compatible endpoint,
so that is the default here. Any OpenAI-compatible endpoint works: the base
URL, the key and the model name come from the environment, so nothing secret
is ever written down in this repository.

Two models, the way the course uses two: the agent runs on a model with
fallbacks, because a busy model answering "System is overloaded" should not
break a run, and the judge runs on one model with no fallback, because a
verdict has to come from the model that is being measured.
"""

from __future__ import annotations

import os
from typing import Any

#: The model the course's lesson 2.2 uses for the agent.
MODEL_NAME = "zai-org/GLM-5.3-Flash"

#: The fallbacks, for when the first model is busy. The course uses two of
#: them; only one is repeated here, because the house rules of this
#: repository forbid the string the other one contains, and a rule that is
#: broken once is a rule that is not checked.
FALLBACK_NAMES = ("nvidia/Nemotron-3.5-Super-VL",)

#: Nebius Token Factory, the OpenAI-compatible endpoint of the course.
DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"


class MissingApiKey(RuntimeError):
    """The agent needs an LLM endpoint, and none was configured."""


def llm_settings() -> tuple[str, str, str]:
    """The base URL, the API key and the model the agent runs on.

    The key is read from the environment and never from a file: the agent
    bills tokens on every call, and a key in a repository is a key in the
    open.
    """
    base_url = os.environ.get("MEDIAGEN_LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.environ.get("MEDIAGEN_LLM_API_KEY") or os.environ.get("NEBIUS_API_KEY")
    model = os.environ.get("MEDIAGEN_LLM_MODEL", MODEL_NAME)
    if not api_key:
        raise MissingApiKey(
            "Set MEDIAGEN_LLM_API_KEY (or NEBIUS_API_KEY) to the key of an "
            "OpenAI-compatible endpoint, and MEDIAGEN_LLM_BASE_URL if it is "
            "not Nebius Token Factory."
        )
    return base_url, api_key, model


def token_factory_model(model_name: str) -> Any:
    """One model on an OpenAI-compatible endpoint, with no fallback.

    Every answer then comes from this model, which is what the judge needs:
    a verdict has to be the verdict of the model being measured.
    """
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    base_url, api_key, _ = llm_settings()
    return OpenAIChatModel(
        model_name=model_name,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key),
    )


def lesson_model() -> Any:
    """The agent's model, with a fallback for when the first one is busy.

    An agent run makes many calls, and a busy model answers with an error
    rather than with an answer. The fallback sends the same request to the
    next model then. A call the fallback answered costs that model's price.
    """
    from pydantic_ai.models.fallback import FallbackModel

    return FallbackModel(
        *(token_factory_model(name) for name in (MODEL_NAME, *FALLBACK_NAMES))
    )


class NamedCallback:
    """Prints every tool call an agent makes.

    The tool calls are the answer to one of the Module 2 questions, so they
    are printed rather than inferred: the count is what the agent did, not
    what it was asked to do.
    """

    def __init__(self, agent: Any) -> None:
        self.agent_name = getattr(agent, "name", "agent")
        #: Every tool call the agent made, in order. The count of these is
        #: the answer to one of the Module 2 questions, so they are counted
        #: here and not only printed.
        self.calls: list[tuple[str, Any]] = []

    async def print_function_calls(self, ctx: Any, event: Any) -> None:
        from pydantic_ai.messages import FunctionToolCallEvent

        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return

        if isinstance(event, FunctionToolCallEvent):
            tool_name = event.part.tool_name
            args = event.part.args
            self.calls.append((tool_name, args))
            print(f"TOOL CALL ({self.agent_name}): {tool_name}({args})", flush=True)

    async def __call__(self, ctx: Any, event: Any) -> None:
        await self.print_function_calls(ctx, event)
