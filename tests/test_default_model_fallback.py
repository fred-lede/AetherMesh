from __future__ import annotations

from typing import Any

from pytest import MonkeyPatch

from config.settings import settings
from runtime.observability import model_fallbacks
from runtime.orchestration import openai_handler
from runtime.orchestration.openai_handler import RouterService
from runtime.orchestration.provider_router import local_ollama_fallback


def _registry() -> dict[str, Any]:
    return {
        "models": [
            {
                "name": "qwen3.8-basalt",
                "provider": "UM890-Strata",
                "capabilities": ["chat", "thinking", "tools"],
            },
            {
                "name": "gemma4:e4b",
                "provider": "ollama",
                "capabilities": ["chat", "vision"],
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            },
        ]
    }


def _rules(monkeypatch: MonkeyPatch, fallback: dict[str, Any]) -> None:
    monkeypatch.setattr(
        type(openai_handler.settings),
        "routing_rules_config",
        lambda self: {"fallback": fallback},
    )


def test_default_fallback_model_prefers_default_model_key(monkeypatch: MonkeyPatch) -> None:
    _rules(monkeypatch, {"default_model": "qwen3.8-basalt", "ollama_default_model": "gemma4:e4b"})

    assert settings.default_fallback_model() == "qwen3.8-basalt"


def test_default_fallback_model_falls_back_to_ollama_key(monkeypatch: MonkeyPatch) -> None:
    _rules(monkeypatch, {"ollama_default_model": "gemma4:e4b"})

    assert settings.default_fallback_model() == "gemma4:e4b"


def test_default_fallback_uses_the_configured_non_ollama_model(monkeypatch: MonkeyPatch) -> None:
    _rules(monkeypatch, {"default_model": "qwen3.8-basalt"})

    resolved = local_ollama_fallback(["chat"], _registry())

    assert resolved is not None
    model_name, worker = resolved
    assert model_name == "qwen3.8-basalt"
    assert worker.get("provider") == "UM890-Strata"


def test_default_fallback_is_skipped_when_capabilities_are_missing(monkeypatch: MonkeyPatch) -> None:
    _rules(monkeypatch, {"default_model": "qwen3.8-basalt"})
    registry = _registry()
    for model in registry["models"]:
        if model["name"] == "qwen3.8-basalt":
            model["capabilities"] = ["chat"]

    resolved = local_ollama_fallback(["vision"], registry)

    assert resolved is not None
    assert resolved[0] == "gemma4:e4b"
    assert str(resolved[1].get("base_url", "")).endswith(":11434")


class _OverloadedAdapter:
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise openai_handler.ProviderError("upstream overloaded", status_code=503, code="provider_overloaded")


class _AnswerAdapter:
    def __init__(self, provider: str) -> None:
        self.provider = provider

    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-default",
            "model": str(payload.get("model", "")),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "basalt answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }


def test_handler_serves_the_non_ollama_default_model(monkeypatch: MonkeyPatch) -> None:
    recorder = model_fallbacks.ModelFallbackRecorder()
    monkeypatch.setattr(model_fallbacks, "model_fallback_recorder", recorder)
    monkeypatch.setattr(openai_handler, "model_fallback_recorder", recorder)
    _rules(monkeypatch, {"default_model": "qwen3.8-basalt"})
    monkeypatch.setattr(type(openai_handler.settings), "default_fallback_model", lambda self: "qwen3.8-basalt")
    monkeypatch.setattr(type(settings), "default_fallback_model", lambda self: "qwen3.8-basalt")

    service = RouterService()
    service.registry = _registry()
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(
        service,
        "_resolve_provider_and_worker",
        lambda payload, allow_queue=False: ("K9-Strata", {"worker_id": "K9-Strata"}),
    )
    monkeypatch.setattr(service, "_normalize_payload_for_provider", lambda payload, provider, worker: dict(payload))

    served: list[str] = []

    def _fake_adapter(provider: str, worker: dict[str, Any] | None):
        if provider == "K9-Strata":
            return _OverloadedAdapter()
        served.append(provider)
        return _AnswerAdapter(provider)

    monkeypatch.setattr(service, "_adapter", _fake_adapter)

    response = service.handle_chat({"model": "custom-model", "messages": [{"role": "user", "content": "hi"}]})

    assert response.get("model") == "qwen3.8-basalt"
    assert served == ["UM890-Strata"]
    events = recorder.recent()
    assert len(events) == 1
    assert events[0]["requested_model"] == "custom-model"
    assert events[0]["served_model"] == "qwen3.8-basalt"
    assert events[0]["reason"] == "provider_fallback"
