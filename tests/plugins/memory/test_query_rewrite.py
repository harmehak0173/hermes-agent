"""Unit tests for plugins.memory.query_rewrite."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from plugins.memory import query_rewrite
from plugins.memory.query_rewrite import _DEFAULT_MAX_TOKENS, rewrite_memory_query


def _make_response(content: object, finish_reason: str | None = "stop") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


def test_valid_rewrite_passes_budget_and_normalizes() -> None:
    response = _make_response(
        "What did the user decide previously about dashboard publishing?",
        finish_reason="stop",
    )
    with patch("agent.auxiliary_client.call_llm", return_value=response) as mock_call:
        result = rewrite_memory_query("What did we decide about dashboard publishing?")

    assert result == "What did the user decide previously about dashboard publishing?"
    kwargs = mock_call.call_args.kwargs
    assert kwargs["task"] == "memory_query_rewrite"
    assert kwargs["temperature"] == 0
    assert kwargs["max_tokens"] == _DEFAULT_MAX_TOKENS == 1024


def test_reasoning_exhaustion_with_null_content_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = _make_response(None, finish_reason="length")
    with (
        caplog.at_level(logging.DEBUG, logger=query_rewrite.__name__),
        patch("agent.auxiliary_client.call_llm", return_value=response),
    ):
        result = rewrite_memory_query("What did we decide about the dashboard publishing setup?")

    assert result == ""
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"max_tokens={_DEFAULT_MAX_TOKENS}" in warnings[0]
    assert "finish_reason=length" in warnings[0]
    debugs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert "Memory query rewrite returned an invalid or empty question" not in debugs


def test_truncated_non_question_on_length_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = _make_response("Checking prior context about", finish_reason="length")
    with (
        caplog.at_level(logging.DEBUG, logger=query_rewrite.__name__),
        patch("agent.auxiliary_client.call_llm", return_value=response),
    ):
        result = rewrite_memory_query("Follow up on dashboard settings")

    assert result == ""
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "finish_reason=length" in warnings[0]


@pytest.mark.parametrize("content", ["", "Sure, here is the answer."])
def test_non_length_empty_or_invalid_logs_debug_only(
    content: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = _make_response(content, finish_reason="stop")
    with (
        caplog.at_level(logging.DEBUG, logger=query_rewrite.__name__),
        patch("agent.auxiliary_client.call_llm", return_value=response),
    ):
        result = rewrite_memory_query("Anything remembered about deployment?")

    assert result == ""
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    debugs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert "Memory query rewrite returned an invalid or empty question" in debugs


def test_call_llm_exception_returns_empty_and_logs_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        caplog.at_level(logging.DEBUG, logger=query_rewrite.__name__),
        patch("agent.auxiliary_client.call_llm", side_effect=RuntimeError("boom")),
    ):
        result = rewrite_memory_query("Check user preferences")

    assert result == ""
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("Memory query rewrite failed: boom" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("blank", ["", "   \n\t  "])
def test_blank_input_returns_empty_without_calling_llm(blank: str) -> None:
    with patch("agent.auxiliary_client.call_llm") as mock_call:
        result = rewrite_memory_query(blank)

    assert result == ""
    mock_call.assert_not_called()


def test_list_of_blocks_content_extraction() -> None:
    response = _make_response(
        [
            {"text": "What did the user "},
            SimpleNamespace(text="decide earlier about caching"),
        ],
        finish_reason="stop",
    )
    with patch("agent.auxiliary_client.call_llm", return_value=response):
        result = rewrite_memory_query("Tell me about caching decisions")

    assert result == "What did the user decide earlier about caching?"
