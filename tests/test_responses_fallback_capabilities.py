from __future__ import annotations

from typing import Any

from pytest import MonkeyPatch

from config.settings import settings
from runtime.orchestration.openai_handler import RouterService


def _registry() -> dict[str, Any]:
    return {
        "models": [
            {
                "name": "qwen3-embedding:8b",
                "provider": "ollama",
                "capabilities": ["embeddings", "tools"],
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            },
            {"name": "qwen3.8-basalt", "provider": "UM890-Strata", "capabilities": ["chat", "vision", "tools"]},
        ]
    }


def _service() -> RouterService:
    service = RouterService()
    service.registry = _registry()
    service._adapter = lambda provider, worker: object()
    return service


def test_responses_style_payload_needs_chat_not_embeddings(monkeypatch: MonkeyPatch) -> None:
    service = _service()
    assert service._required_capabilities({"model": "gpt-4.1-mini", "input": "hi"}) == {"embeddings"}
    monkeypatch.setattr(type(settings), "default_fallback_model", lambda self: "qwen3.8-basalt")
    monkeypatch.setattr(type(settings), "default_fallback_provider", lambda self: "")

    fallback = service._local_ollama_fallback({"model": "gpt-4.1-mini", "input": "hi"})

    assert fallback is not None
    assert fallback[0]["model"] == "qwen3.8-basalt"
    assert fallback[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert "input" not in fallback[0]


def test_responses_style_payload_with_tools_and_image_requires_their_capabilities(monkeypatch: MonkeyPatch) -> None:
    service = _service()
    monkeypatch.setattr(type(settings), "default_fallback_model", lambda self: "qwen3.8-basalt")
    monkeypatch.setattr(type(settings), "default_fallback_provider", lambda self: "")
    monkeypatch.setattr(type(settings), "ollama_fallback_model", lambda self: "")

    payload = {
        "model": "gpt-4.1-mini",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Describe this"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ],
            }
        ],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
    }

    fallback = service._local_ollama_fallback(payload)

    assert fallback is not None
    assert fallback[0]["model"] == "qwen3.8-basalt"
    assert service._required_capabilities(service._chat_shape_probe(payload)) == {"chat", "tools", "vision"}
