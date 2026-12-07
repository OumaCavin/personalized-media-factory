"""Module 2: an agent that gives itself a GPU.

The agent loop, the tools and the judge are here. The GPU behind the tools
is a backend: a Slurm job on a shared cluster, the way this project ran
Module 1, or the replay of a recorded run.

The judge is a separate model with one job: to say whether an image meets a
brief. It stands between the agent and the video, so an image that breaks the
brief never becomes one.

The names are imported when they are used, and not when the package is. The
judge needs pydantic, and the agent is an optional extra of this package: a
checkout that only runs the Module 1 pipeline should not have to install it,
and the command line of the pipeline must not stop working because of it.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "Card",
    "NamedCallback",
    "Review",
    "gate",
    "image_judge_for",
    "judge",
    "lesson_model",
    "token_factory_model",
]

#: The module each name lives in.
_WHERE = {
    "Card": "card",
    "gate": "card",
    "Review": "judge",
    "image_judge_for": "judge",
    "judge": "judge",
    "NamedCallback": "models",
    "lesson_model": "models",
    "token_factory_model": "models",
}


def __getattr__(name: str) -> Any:
    """One name, imported from the module that holds it."""
    module = _WHERE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f"mediagen.agent.{module}"), name)
