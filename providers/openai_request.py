"""Shared request-body builder for OpenAI-compatible providers.

Most OpenAI-compatible providers (OpenCode Zen, Z.ai, Kimi, Fireworks, …) build
their upstream request body the same way: log the conversion, run
:func:`build_base_request_body`, translate conversion failures into
:class:`InvalidRequestError`, and optionally forward the caller's ``extra_body``.
This module holds that shared logic so each provider only declares what differs.
"""

from typing import Any

from loguru import logger

from core.anthropic import ReasoningReplayMode, build_base_request_body
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError


def build_openai_chat_request_body(
    request_data: Any,
    *,
    log_prefix: str,
    reasoning_replay: ReasoningReplayMode,
    forward_extra_body: bool = False,
) -> dict:
    """Convert an Anthropic request into an OpenAI-format chat completions body.

    Args:
        request_data: The incoming Anthropic-format request.
        log_prefix: Provider tag used in debug logs (e.g. ``"OPENCODE"``).
        reasoning_replay: How prior assistant reasoning is replayed upstream.
        forward_extra_body: When true, merge the request's ``extra_body`` into the
            built body under an ``extra_body`` key.

    Raises:
        InvalidRequestError: If the Anthropic request cannot be converted.
    """
    logger.debug(
        "{}_REQUEST: conversion start model={} msgs={}",
        log_prefix,
        getattr(request_data, "model", "?"),
        len(getattr(request_data, "messages", [])),
    )
    try:
        body = build_base_request_body(
            request_data,
            reasoning_replay=reasoning_replay,
        )
    except OpenAIConversionError as exc:
        raise InvalidRequestError(str(exc)) from exc

    if forward_extra_body:
        request_extra = getattr(request_data, "extra_body", None)
        if request_extra:
            body["extra_body"] = dict(request_extra)

    logger.debug(
        "{}_REQUEST: conversion done model={} msgs={} tools={}",
        log_prefix,
        body.get("model"),
        len(body.get("messages", [])),
        len(body.get("tools", [])),
    )
    return body
