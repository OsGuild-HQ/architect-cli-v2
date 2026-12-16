"""Client setup: timeouts and retries suited to slow local models."""

from __future__ import annotations

import openai
import pytest

from architect.config import Settings
from architect.llm import describe_api_error, is_local, make_client
from conftest import _http


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:11434/v1", True),
        ("http://127.0.0.1:8080/v1", True),
        ("http://[::1]:11434/v1", True),
        ("http://studio.local:1234/v1", True),
        ("https://api.openai.com/v1", False),
        ("https://openrouter.ai/api/v1", False),
    ],
)
def test_is_local(url: str, local: bool) -> None:
    assert is_local(url) is local


def test_local_client_waits_long_and_does_not_retry() -> None:
    client = make_client(Settings(base_url="http://localhost:11434/v1"))
    assert client.max_retries == 0
    assert isinstance(client.timeout, openai.Timeout)
    assert client.timeout.read == 600.0
    assert client.timeout.connect == 10.0


def test_remote_client_keeps_retries() -> None:
    client = make_client(Settings(base_url="https://api.openai.com/v1", request_timeout=90))
    assert client.max_retries == 2
    assert client.timeout.read == 90  # type: ignore[union-attr]


def test_timeout_message_says_how_long_and_what_to_do() -> None:
    exc = openai.APITimeoutError(request=_http().Request("POST", "http://localhost:11434/v1"))
    text = describe_api_error(exc, "http://localhost:11434/v1", 600)
    assert "sent nothing for 600 s" in text
    assert "/new" in text and "request_timeout" in text
