from unittest.mock import patch

import pytest

from api.models.anthropic import Message, MessagesRequest, ThinkingConfig
from core.anthropic import ReasoningReplayMode
from core.anthropic.conversion import OpenAIConversionError
from providers.base import ProviderConfig
from providers.defaults import KIMI_DEFAULT_BASE
from providers.exceptions import InvalidRequestError
from providers.kimi import KimiProvider
from providers.kimi.request import build_request_body


def _request(*, thinking: ThinkingConfig | None = None) -> MessagesRequest:
    return MessagesRequest(
        model="kimi-k2.5",
        max_tokens=128,
        messages=[Message(role="user", content="Hello")],
        system="Be concise",
        thinking=thinking,
    )


def test_kimi_package_exports_provider_and_default_base() -> None:
    assert KIMI_DEFAULT_BASE == "https://api.moonshot.ai/v1"
    assert KimiProvider.__name__ == "KimiProvider"


def test_kimi_provider_uses_default_and_custom_base_urls() -> None:
    with patch("providers.openai_compat.AsyncOpenAI") as openai:
        default_provider = KimiProvider(ProviderConfig(api_key="kimi-key"))
        custom_provider = KimiProvider(
            ProviderConfig(api_key="kimi-key", base_url="https://kimi.example/v1/")
        )

    assert default_provider._provider_name == "KIMI"
    assert default_provider._api_key == "kimi-key"
    assert default_provider._base_url == KIMI_DEFAULT_BASE
    assert custom_provider._base_url == "https://kimi.example/v1"
    assert openai.call_count == 2


def test_kimi_provider_passes_effective_thinking_setting_to_builder() -> None:
    request = _request(thinking=ThinkingConfig(enabled=False))
    with (
        patch("providers.openai_compat.AsyncOpenAI"),
        patch(
            "providers.kimi.client.build_request_body",
            return_value={"model": "kimi-k2.5"},
        ) as build,
    ):
        provider = KimiProvider(ProviderConfig(api_key="kimi-key"))
        body = provider._build_request_body(request)

    assert body == {"model": "kimi-k2.5"}
    build.assert_called_once_with(request, thinking_enabled=False)


def test_kimi_request_builder_uses_reasoning_content_replay() -> None:
    request = _request()
    expected = {"model": "kimi-k2.5", "messages": []}
    with patch(
        "providers.kimi.request.build_base_request_body", return_value=expected
    ) as build:
        body = build_request_body(request, thinking_enabled=True)

    assert body is expected
    build.assert_called_once_with(
        request,
        reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    )


def test_kimi_request_builder_converts_anthropic_request() -> None:
    body = build_request_body(_request(), thinking_enabled=True)

    assert body == {
        "model": "kimi-k2.5",
        "messages": [
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Hello"},
        ],
        "max_tokens": 128,
    }


def test_kimi_request_builder_maps_conversion_errors() -> None:
    with (
        patch(
            "providers.kimi.request.build_base_request_body",
            side_effect=OpenAIConversionError("unsupported content"),
        ),
        pytest.raises(InvalidRequestError, match="unsupported content"),
    ):
        build_request_body(_request(), thinking_enabled=False)
