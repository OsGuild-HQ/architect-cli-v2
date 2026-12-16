"""Discover the models an endpoint offers, with details when it is Ollama."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any

from architect.logs import log

TAGS_TIMEOUT = 3.0


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size: int | None = None  # bytes on disk (Ollama only)
    parameters: str = ""
    quantization: str = ""
    context: int | None = None
    capabilities: tuple[str, ...] = ()
    cloud: bool = False

    @property
    def label(self) -> str:
        return short_name(self.name)


def short_name(name: str) -> str:
    """`llama3.1:latest` and `llama3.1` are the same model in Ollama."""
    return name.removesuffix(":latest")


def same_model(a: str, b: str) -> bool:
    return short_name(a) == short_name(b)


def format_size(size: int | None) -> str:
    if size is None:
        return ""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1000 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1000
    return ""  # pragma: no cover


def list_models(client: Any, base_url: str) -> list[ModelInfo]:
    """Ollama's /api/tags when available (sizes, capabilities), else /v1/models ids."""
    models = _ollama_tags(base_url)
    if models is not None:
        return models
    try:
        ids = sorted(str(m.id) for m in client.models.list())
    except Exception as exc:
        log.warning("list_models_failed base_url=%s error=%s", base_url, exc)
        return []
    return [ModelInfo(name=i, cloud=_looks_cloud(i)) for i in ids]


def _looks_cloud(name: str) -> bool:
    return name.endswith((":cloud", "-cloud"))


def _ollama_tags(base_url: str) -> list[ModelInfo] | None:
    root = base_url.rstrip("/").removesuffix("/v1")
    if not root.startswith(("http://", "https://")):
        return None
    try:
        with urllib.request.urlopen(f"{root}/api/tags", timeout=TAGS_TIMEOUT) as response:
            payload = json.load(response)
    except Exception:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return None
    models: list[ModelInfo] = []
    for entry in payload["models"]:
        if not isinstance(entry, dict) or not entry.get("name"):
            continue
        details = entry.get("details") or {}
        name = str(entry["name"])
        context = details.get("context_length")
        cloud = bool(entry.get("remote_host")) or _looks_cloud(name)
        size = entry.get("size")
        models.append(
            ModelInfo(
                name=name,
                # A cloud model's "size" is its tiny manifest, not the weights.
                size=size if isinstance(size, int) and not cloud else None,
                parameters=str(details.get("parameter_size") or ""),
                quantization=str(details.get("quantization_level") or ""),
                context=context if isinstance(context, int) else None,
                capabilities=tuple(c for c in entry.get("capabilities") or () if c != "completion"),
                cloud=cloud,
            )
        )
    return sorted(models, key=lambda m: m.label)
