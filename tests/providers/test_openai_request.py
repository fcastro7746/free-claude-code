"""Tests for the shared OpenAI-compatible request-body builder."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core.anthropic import ReasoningReplayMode
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError
from providers.openai_request import build_openai_chat_request_body


def _request(**kwargs):
    base = {
        "model": "test-model",
        "messages": [SimpleNamespace(role="user", content="Hello")],
        "system": None,
        "max_tokens": 100,
        "temperature": None,
        "top_p": None,
        "stop_sequences": None,
        "tools": [],
    }
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_builds_body_with_reasoning_replay_mode():
    """The requested reasoning replay mode is forwarded to the base builder."""
    request = _request()
    with patch(
        "providers.openai_request.build_base_request_body",
        return_value={"model": "test-model", "messages": [], "tools": []},
    ) as mock_build:
        body = build_openai_chat_request_body(
            request,
            log_prefix="TEST",
            reasoning_replay=ReasoningReplayMode.DISABLED,
        )

    mock_build.assert_called_once_with(
        request, reasoning_replay=ReasoningReplayMode.DISABLED
    )
    assert body["model"] == "test-model"


def test_conversion_error_becomes_invalid_request_error():
    """Conversion failures are surfaced as InvalidRequestError."""
    request = _request()
    with (
        patch(
            "providers.openai_request.build_base_request_body",
            side_effect=OpenAIConversionError("bad request"),
        ),
        pytest.raises(InvalidRequestError, match="bad request"),
    ):
        build_openai_chat_request_body(
            request,
            log_prefix="TEST",
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
        )


def test_forward_extra_body_merges_request_extra():
    """forward_extra_body copies the request's extra_body into the built body."""
    request = _request(extra_body={"custom": "value"})
    with patch(
        "providers.openai_request.build_base_request_body",
        return_value={"model": "test-model", "messages": [], "tools": []},
    ):
        body = build_openai_chat_request_body(
            request,
            log_prefix="TEST",
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
            forward_extra_body=True,
        )

    assert body["extra_body"] == {"custom": "value"}


def test_forward_extra_body_omitted_when_empty():
    """No extra_body key is added when the request has none."""
    request = _request(extra_body={})
    with patch(
        "providers.openai_request.build_base_request_body",
        return_value={"model": "test-model", "messages": [], "tools": []},
    ):
        body = build_openai_chat_request_body(
            request,
            log_prefix="TEST",
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
            forward_extra_body=True,
        )

    assert "extra_body" not in body


def test_extra_body_not_forwarded_by_default():
    """Without forward_extra_body the request's extra_body is ignored."""
    request = _request(extra_body={"custom": "value"})
    with patch(
        "providers.openai_request.build_base_request_body",
        return_value={"model": "test-model", "messages": [], "tools": []},
    ):
        body = build_openai_chat_request_body(
            request,
            log_prefix="TEST",
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
        )

    assert "extra_body" not in body
