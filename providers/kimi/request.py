"""Request builder for Kimi (Moonshot) provider."""

from typing import Any

from core.anthropic import ReasoningReplayMode
from providers.openai_request import build_openai_chat_request_body


def build_request_body(request_data: Any, *, thinking_enabled: bool) -> dict:
    """Build OpenAI-format request body from Anthropic request."""
    return build_openai_chat_request_body(
        request_data,
        log_prefix="KIMI",
        reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    )
