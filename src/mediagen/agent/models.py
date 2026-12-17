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


#: The words an endpoint uses when the account behind the key has no
#: money left. The status code alone does not tell the two failures
#: apart: a key that is not allowed answers 401, and a key with no
#: balance behind it answers 402.
BILLING_MARKERS = (
    "credit_balance_exhausted",
    "insufficient_quota",
    "payment required",
    "exhausted your budget",
)


def is_billing_error(exc: BaseException) -> bool:
    """Did the endpoint answer because the account has no money left?

    A key that authenticates and an account that can pay are two
    different things, and the failure says which one ran out: a bad key
    is a 401 with "token is not present", and an empty balance is a 402
    with "credit_balance_exhausted". The message of the second one is
    useless on its own, because the balance it is about is in the billing
    page of the console and not in the code.
    """
    if getattr(exc, "status_code", None) == 402:
        return True
    text = str(exc).lower()
    return any(marker in text for marker in BILLING_MARKERS)


def billing_message() -> str:
    """What to do when the balance is empty, in the order that works.

    The steps are the ones a reader can follow without asking anybody:
    where each balance is, which one of the two pays for the calls, and
    what to point the judge at when the money is in the other one.
    """
    return """The key authenticated, and the balance behind it is empty.

The endpoint answered 402 (credit_balance_exhausted). A key that was not
allowed would have answered 401 and "token is not present", so the key is
good and the account cannot pay for the call.

Nebius has two balances, and they pay for different things:

  Token Factory  https://tokenfactory.nebius.com, your balance, Top up
                 This is the one that pays for language model calls, and
                 this is the one that is empty.

  AI Cloud       https://console.nebius.com, Manage -> Billing
                 This one pays for GPU Jobs, Endpoints and Serverless AI.
                 It does not pay for Token Factory calls.

Three ways out, in the order they are worth trying:

1. Put credit behind the Token Factory balance. The course sends a Token
   Factory promo code in an email of its own, separate from the AI Cloud
   code. Sign in at https://tokenfactory.nebius.com, open the balance,
   choose Top up -> With promo code, paste the code and apply it. The
   balance and the transactions afterwards show what was added.

2. Point the judge at another OpenAI-compatible endpoint. The base URL,
   the key and the model all come from the environment:

     export MEDIAGEN_LLM_BASE_URL="https://api.tokenfactory.eu-south1.nebius.com/v1/"
     export MEDIAGEN_LLM_API_KEY="$(cat ~/scratch/mediafactory/secrets/other_key)"
     python -m mediagen factory judge --run-dir "${RUN_DIR}" --judge-model "<a vision model>"

3. Serve a model yourself and point the judge at that. The AI Cloud
   balance pays for a Serverless AI endpoint, and the endpoint speaks the
   same API, so the credit that sits in AI Cloud can be spent after all:

     export MEDIAGEN_LLM_BASE_URL="<the public endpoint URL from the console>/v1"
     export MEDIAGEN_LLM_API_KEY="<the token of the endpoint>"
     python -m mediagen factory judge --run-dir "${RUN_DIR}" --judge-model "<a vision model>"

   The endpoint has to run a model that can see an image. The steps to
   create one are in the Serverless AI tutorial:
   https://docs.nebius.com/serverless/tutorials/deploy-model

Check the balance before a long run, with one call that costs almost
nothing:

  curl -sS https://api.tokenfactory.nebius.com/v1/chat/completions -H "Authorization: Bearer ${MEDIAGEN_LLM_API_KEY}" -H "Content-Type: application/json" -d '{"model":"zai-org/GLM-5.3-Flash","messages":[{"role":"user","content":"ping"}],"max_tokens":1}'
"""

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
