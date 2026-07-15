"""Structured TRACE logging assertions."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from config.logging_config import configure_logging
from core.trace import (
    TRACE_PAYLOAD_BINDING,
    api_messages_request_snapshot,
    provider_chat_body_snapshot,
    trace_event,
)


def test_trace_payload_merged_into_json_line(tmp_path) -> None:
    log_file = str(tmp_path / "t.log")
    configure_logging(log_file, force=True)
    trace_event(stage="s", event="e.v1", source="unit", hello="world", n=42)
    logger.complete()
    text = Path(log_file).read_text(encoding="utf-8").strip().split("\n")[-1]
    row = json.loads(text)
    assert row["trace"] is True
    assert row["stage"] == "s"
    assert row["event"] == "e.v1"
    assert row["source"] == "unit"
    assert row["hello"] == "world"
    assert row["n"] == 42
    assert TRACE_PAYLOAD_BINDING == "trace_payload"


def test_sanitize_masks_nested_api_key_strings() -> None:
    """Credential-shaped keys redact without touching normal message text."""
    from core.trace import _sanitize_trace_value

    out = _sanitize_trace_value(
        {"outer": {"api_key": "secret", "text": "visible"}},
    )
    assert out["outer"]["api_key"] == "<redacted>"
    assert out["outer"]["text"] == "visible"


def test_request_snapshot_omits_conversation_content_by_default() -> None:
    secret = "do-not-write-this-prompt"
    snapshot = api_messages_request_snapshot(
        {
            "model": "provider/model",
            "messages": [{"role": "user", "content": secret}],
            "tools": [{"name": "tool", "description": secret}],
            "max_tokens": 10,
        }
    )

    assert secret not in repr(snapshot)
    assert snapshot["message_count"] == 1
    assert snapshot["tool_count"] == 1


def test_request_snapshot_raw_content_requires_explicit_opt_in() -> None:
    secret = "explicitly-enabled-prompt"
    snapshot = api_messages_request_snapshot(
        {
            "model": "provider/model",
            "messages": [{"role": "user", "content": secret}],
        },
        include_content=True,
    )

    assert secret in repr(snapshot)


def test_provider_snapshot_omits_conversation_content() -> None:
    secret = "provider-prompt-secret"
    snapshot = provider_chat_body_snapshot(
        {
            "model": "provider/model",
            "messages": [{"role": "user", "content": secret}],
            "tools": [{"name": "tool", "description": secret}],
        }
    )

    assert secret not in repr(snapshot)
    assert snapshot["message_count"] == 1
    assert snapshot["tool_count"] == 1
