from __future__ import annotations

import json
from typing import Any, Iterable

from pytest import MonkeyPatch

from config.settings import settings
from runtime.observability import model_fallbacks
from runtime.orchestration import openai_handler
from runtime.orchestration.openai_handler import RouterService


def _registry() -> dict[str, Any]:
    return {
        "models": [
            {"name": "gpt-4.1-mini", "provider": "openai", "capabilities": ["chat", "responses"]},
            {"name": "qwen3.8-basalt", "provider": "UM890-Strata", "capabilities": ["chat", "responses"]},
        ]
    }


class _AnswerAdapter:
    def stream(self, payload: dict[str, Any]) -> Iterable[dict[str, Any] | str]:
        yield {"id": "chatcmpl-default", "model": str(payload.get("model", "")), "choices": [{"index": 0, "delta": {"content": "default answer"}, "finish_reason": "stop"}]}
        yield "[DONE]"


def test_streaming_responses_missing_api_key_serves_the_default_model(monkeypatch: MonkeyPatch) -> None:
    recorder = model_fallbacks.ModelFallbackRecorder()
    monkeypatch.setattr(model_fallbacks, "model_fallback_recorder", recorder)
    monkeypatch.setattr(openai_handler, "model_fallback_recorder", recorder)
    monkeypatch.setattr(type(settings), "default_fallback_model", lambda self: "qwen3.8-basalt")
    monkeypatch.setattr(type(settings), "default_fallback_provider", lambda self: "")

    service = RouterService()
    service.registry = _registry()
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_normalize_payload_for_provider", lambda payload, provider, worker: dict(payload))
    monkeypatch.setattr(service, "_finalize_request", lambda **kwargs: None)
    monkeypatch.setattr(service, "_trace_responses", lambda *args, **kwargs: None)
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

    result = service.handle_streaming_responses({"model": "gpt-4.1-mini", "input": "hi", "stream": True})
    events = []
    for frame in result:
        if not isinstance(frame, str):
            continue
        for line in frame.splitlines():
            if line.startswith("data: ") and line[6:].strip().startswith("{"):
                events.append(json.loads(line[6:].strip()))

    texts = "".join(e.get("delta", "") for e in events if e.get("type") == "response.output_text.delta")
    assert "default answer" in texts, [(e.get("type"), e) for e in events if e.get("type") in ("response.error", "response.failed", "error")]
    events_seen = recorder.recent()
    assert len(events_seen) == 1
    assert events_seen[0]["served_model"] == "qwen3.8-basalt"
