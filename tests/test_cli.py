"""Tests for the commands of the command line.

The commands are how a reader runs this project, and the one thing they
may not do is fail in a way that hides the answer. A balance that ran out
has to print the steps that fix it, and any other failure has to keep its
traceback, because a traceback says what a sentence cannot.
"""

from __future__ import annotations

import pytest

from mediagen.cli import _llm_failure


class FakeHttpError(Exception):
    """What an endpoint answers when it refuses the call."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def test_an_empty_balance_prints_the_steps_that_fix_it():
    """The 402 is the failure a reader can act on, so it is written out."""
    message = _llm_failure(FakeHttpError("credit_balance_exhausted", 402))
    assert "credit_balance_exhausted" in message
    assert "tokenfactory.nebius.com" in message
    assert "console.nebius.com" in message
    assert "MEDIAGEN_LLM_BASE_URL" in message
    assert "MEDIAGEN_LLM_API_KEY" in message


def test_a_key_that_is_not_allowed_is_not_a_billing_failure():
    """That one is a different fix, and it keeps its own error."""
    with pytest.raises(FakeHttpError):
        _llm_failure(FakeHttpError("token is not present", 401))


def test_any_other_failure_keeps_its_traceback():
    """A bug stays a bug, and the stack trace is what shows it."""
    with pytest.raises(RuntimeError):
        _llm_failure(RuntimeError("the model answered oddly"))
