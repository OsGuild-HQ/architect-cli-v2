"""Model discovery: Ollama /api/tags with a fallback to /v1/models."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from typing import Any

import pytest

from architect import models
from architect.models import ModelInfo, format_size, list_models, same_model, short_name

TAGS = {
    "models": [
        {
            "name": "mimo-v2.6:latest",
            "size": 8_711_267_221,
            "details": {"parameter_size": "", "quantization_level": "nvfp4"},
            "capabilities": ["completion", "tools", "thinking"],
        },
        {
            "name": "llama3.1:latest",
            "size": 4_920_753_328,
            "details": {
                "parameter_size": "8.0B",
                "quantization_level": "Q4_K_M",
                "context_length": 131072,
            },
            "capabilities": ["completion", "tools"],
        },
        {"name": "minimax-m2.5:cloud", "size": 384, "remote_host": "https://ollama.com"},
    ]
}


class FailingClient:
    @property
    def models(self) -> Any:
        raise RuntimeError("no models endpoint")


def test_parses_ollama_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        seen.append(url)
        return io.BytesIO(json.dumps(TAGS).encode())

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    found = list_models(FailingClient(), "http://localhost:11434/v1")
    assert seen == ["http://localhost:11434/api/tags"]
    assert [m.label for m in found] == ["llama3.1", "mimo-v2.6", "minimax-m2.5:cloud"]
    llama, mimo, cloud = found
    assert llama.parameters == "8.0B" and llama.context == 131072
    assert mimo.capabilities == ("tools", "thinking")
    assert cloud.cloud and cloud.size is None  # the manifest size is not the model's


def test_falls_back_to_openai_models(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(url: str, timeout: float) -> io.BytesIO:
        raise OSError("404")

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    client = SimpleNamespace(
        models=SimpleNamespace(list=lambda: [SimpleNamespace(id="gpt-b"), SimpleNamespace(id="a")])
    )
    assert list_models(client, "https://api.example.com/v1") == [ModelInfo("a"), ModelInfo("gpt-b")]


def test_nothing_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "_ollama_tags", lambda base_url: None)
    assert list_models(FailingClient(), "http://x/v1") == []


def test_names_and_sizes() -> None:
    assert short_name("llama3.1:latest") == "llama3.1"
    assert short_name("qwen:7b") == "qwen:7b"
    assert same_model("mimo-v2.6", "mimo-v2.6:latest")
    assert format_size(8_711_267_221) == "8.7 GB"
    assert format_size(None) == ""
