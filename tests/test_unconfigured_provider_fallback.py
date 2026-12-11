from __future__ import annotations

from typing import Any

from pytest import MonkeyPatch

from config.settings import settings
from runtime.observability import model_fallbacks
from runtime.orchestration import openai_handler
from runtime.orchestration.openai_handler import RouterService


def _registry() -> dict[str, Any]:
    return {
        "models": [
            {"name": "gpt-4.1-mini", "provider": "openai", "capabilities": ["chat"]},
            {"name": "qwen3.8-basalt", "provider": "UM890-Strata", "capabilities": ["chat"]},
        ]
    }


class _UnconfiguredAdapter:
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("chat must not run when the adapter cannot be built")


class _AnswerAdapter:
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-default",
            "model": str(payload.get("model", "")),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "served by default"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }


def _service(monkeypatch: MonkeyPatch) -> RouterService:
    recorder = model_fallbacks.ModelFallbackRecorder()
    monkeypatch.setattr(model_fallbacks, "model_fallback_recorder", recorder)
    monkeypatch.setattr(openai_handler, "model_fallback_recorder", recorder)
    monkeypatch.setattr(type(settings), "default_fallback_model", lambda self: "qwen3.8-basalt")
    monkeypatch.setattr(type(settings), "default_fallback_provider", lambda self: "")

    service = RouterService()
    service.registry = _registry()
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_normalize_payload_for_provider", lambda payload, provider, worker: dict(payload))
    return service


def test_missing_api_key_serves_the_default_model(monkeypatch: MonkeyPatch) -> None:
    service = _service(monkeypatch)
    monkeypatch.setattr(
        service,
        "_resolve_provider_and_worker",
        lambda payload, allow_queue=False: ("openai", None),
    )

    def _fake_adapter(provider: str, worker: dict[str, Any] | None):
        if provider == "openai":
            raise openai_handler.ProviderError("OPENAI_API_KEY is not configured.")
        return _AnswerAdapter()

    monkeypatch.setattr(service, "_adapter", _fake_adapter)

    response = service.handle_chat({"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "hi"}]})

    assert response.get("model") == "qwen3.8-basalt"
    events = model_fallbacks.model_fallback_recorder.recent()
    assert len(events) == 1
    assert events[0]["requested_model"] == "gpt-4.1-mini"
    assert events[0]["served_model"] == "qwen3.8-basalt"
    assert events[0]["reason"] == "provider_fallback"
