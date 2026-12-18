from __future__ import annotations

import asyncio
import time
from typing import Any

from unittest.mock import MagicMock

from pytest import MonkeyPatch

from router.openai import model_fallbacks as route_module
from router.openai.model_fallbacks import create_model_fallback_route
from runtime.observability import model_fallbacks
from runtime.observability.model_fallbacks import ModelFallbackRecorder
from runtime.orchestration import openai_handler
from runtime.orchestration import routing_engine as routing_engine_module
from runtime.orchestration.openai_handler import RouterService


def _fake_response(data: dict[str, Any], status_code: int = 200) -> Any:
    response = MagicMock()
    response.status_code = status_code
    response.text = ""
    response.json.return_value = data
    return response


class _DispatchSession:
    def __init__(self, assigned_model: str) -> None:
        self.assigned_model = assigned_model
        self.requested: list[str] = []

    def post(self, url: str, json: dict[str, Any] | None = None, timeout: Any = None) -> Any:
        model = str((json or {}).get("model", ""))
        self.requested.append(model)
        if model != self.assigned_model:
            return _fake_response({"detail": "No healthy worker available for the requested model."}, status_code=503)
        return _fake_response({"status": "assigned", "worker": {"worker_id": "node-01:11434", "base_url": "http://127.0.0.1:11434"}})


def _clean_recorder(monkeypatch: MonkeyPatch) -> ModelFallbackRecorder:
    recorder = ModelFallbackRecorder()
    monkeypatch.setattr(model_fallbacks, "model_fallback_recorder", recorder)
    monkeypatch.setattr(openai_handler, "model_fallback_recorder", recorder)
    monkeypatch.setattr(route_module, "model_fallback_recorder", recorder)
    monkeypatch.setattr(routing_engine_module, "model_fallback_recorder", recorder)
    return recorder


def test_recorder_ignores_requests_that_are_served_as_requested() -> None:
    recorder = ModelFallbackRecorder()
    assert recorder.record(requested_model="gemma4:e4b", served_model="gemma4:e4b", reason="fallback_chain") is None
    assert recorder.recent() == []


def test_recorder_caps_history_and_counts_pairs() -> None:
    recorder = ModelFallbackRecorder(max_events=5)
    for index in range(8):
        recorder.record(requested_model="gemma4:31b", served_model="qwen3.5:9b", reason="fallback_chain")
    recorder.record(requested_model="qwen3-vl:8b", served_model="translategemma:12b", reason="warm_priority")

    events = recorder.recent()
    assert len(events) == 5
    assert events[0]["served_model"] == "translategemma:12b"
    summary = recorder.summary()
    assert summary["substitutions"] == 9
    assert {"requested_model": "gemma4:31b", "served_model": "qwen3.5:9b", "count": 8} in summary["pairs"]


class _OverloadedAdapter:
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise openai_handler.ProviderError("upstream overloaded", status_code=503, code="provider_overloaded")


class _LocalAnswerAdapter:
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-local",
            "model": str(payload.get("model", "")),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "local answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }


def test_default_model_fallback_is_recorded(monkeypatch: MonkeyPatch) -> None:
    recorder = _clean_recorder(monkeypatch)
    service = RouterService()
    service.registry = {
        "models": [
            {"name": "custom-model", "provider": "K9-Strata", "capabilities": ["chat"]},
            {
                "name": "gemma4:e4b",
                "provider": "ollama",
                "capabilities": ["chat"],
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            },
        ]
    }
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(
        service, "_resolve_provider_and_worker", lambda payload, allow_queue=False: ("K9-Strata", {"worker_id": "K9-Strata"})
    )
    monkeypatch.setattr(
        service, "_normalize_payload_for_provider", lambda payload, provider, worker: dict(payload)
    )
    monkeypatch.setattr(type(openai_handler.settings), "ollama_fallback_model", lambda self: "gemma4:e4b")
    monkeypatch.setattr(service, "_adapter", lambda provider, worker: _LocalAnswerAdapter() if provider == "ollama" else _OverloadedAdapter())

    response = service.handle_chat({"model": "custom-model", "messages": [{"role": "user", "content": "hi"}]})

    assert response.get("model") == "gemma4:e4b"
    events = recorder.recent()
    assert len(events) == 1, "the configured local default was served without being recorded"
    assert events[0]["requested_model"] == "custom-model"
    assert events[0]["served_model"] == "gemma4:e4b"
    assert events[0]["reason"] == "provider_fallback"


def test_capability_fallback_is_recorded(monkeypatch: MonkeyPatch) -> None:
    recorder = _clean_recorder(monkeypatch)
    service = RouterService()
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_required_capabilities", lambda payload: {"vision"})
    monkeypatch.setattr(service, "_find_registry_model", lambda model: {"name": model, "capabilities": ["chat"]})
    monkeypatch.setattr(service, "_model_supports_required", lambda model, required: False)
    monkeypatch.setattr(type(openai_handler.settings), "default_fallback_model", lambda self: "")
    monkeypatch.setattr(
        service,
        "_configured_ollama_fallback",
        lambda required: ("vision-model", {"worker_id": "node-01:11434", "base_url": "http://127.0.0.1:11434"}),
    )

    payload = {"model": "text-model", "messages": [{"role": "user", "content": "hi"}]}
    provider, worker = service._resolve_provider_and_worker(payload, allow_queue=False)

    assert provider == "ollama"
    assert payload["model"] == "vision-model"
    events = recorder.recent()
    assert len(events) == 1
    assert events[0]["requested_model"] == "text-model"
    assert events[0]["served_model"] == "vision-model"
    assert events[0]["reason"] == "capability"
    assert events[0]["worker"] == "node-01:11434"


def test_fallback_chain_substitution_is_recorded(monkeypatch: MonkeyPatch) -> None:
    recorder = _clean_recorder(monkeypatch)
    service = RouterService()
    session = _DispatchSession(assigned_model="qwen3.5:9b")
    monkeypatch.setattr(openai_handler, "get_session", lambda: session)
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_required_capabilities", lambda payload: set())
    monkeypatch.setattr(
        service, "_find_registry_model",
        lambda model: {"name": model, "capabilities": ["chat"], "provider": "ollama"} if model == "gemma4:31b" else None,
    )

    payload = {"model": "gemma4:31b", "messages": [{"role": "user", "content": "hi"}]}
    provider, worker = service._resolve_provider_and_worker(payload, allow_queue=False)

    assert provider == "ollama"
    assert payload["model"] == "qwen3.5:9b"
    events = recorder.recent()
    assert len(events) == 1
    assert events[0]["requested_model"] == "gemma4:31b"
    assert events[0]["served_model"] == "qwen3.5:9b"
    assert events[0]["reason"] == "fallback_chain"


def test_warm_pool_reordering_is_recorded_as_warm_priority(monkeypatch: MonkeyPatch) -> None:
    recorder = _clean_recorder(monkeypatch)
    service = RouterService()
    session = _DispatchSession(assigned_model="gemma4:e4b")
    monkeypatch.setattr(openai_handler, "get_session", lambda: session)
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_required_capabilities", lambda payload: set())
    monkeypatch.setattr(
        service, "_find_registry_model",
        lambda model: {"name": model, "capabilities": ["chat"], "provider": "ollama"} if model == "gemma4:31b" else None,
    )
    monkeypatch.setattr(service, "_prioritize_warm_models", lambda models: ["gemma4:e4b"] + [m for m in models if m != "gemma4:e4b"])

    payload = {"model": "gemma4:31b", "messages": [{"role": "user", "content": "hi"}]}
    service._resolve_provider_and_worker(payload, allow_queue=False)

    events = recorder.recent()
    assert len(events) == 1
    assert events[0]["served_model"] == "gemma4:e4b"
    assert events[0]["reason"] == "warm_priority"


def test_fallback_events_are_exposed(monkeypatch: MonkeyPatch) -> None:
    recorder = _clean_recorder(monkeypatch)
    recorder.record(
        requested_model="gemma4:31b",
        served_model="qwen3.5:9b",
        reason="fallback_chain",
        provider="ollama",
        worker="node-mac-01:11434",
    )
    payload = create_model_fallback_route()(limit=10)
    assert payload["summary"]["substitutions"] == 1
    assert payload["events"][0]["requested_model"] == "gemma4:31b"
    assert payload["events"][0]["worker"] == "node-mac-01:11434"


def _chat_client(service: Any) -> Any:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from router.openai.chat_adapter import create_chat_completions_route

    app = FastAPI()
    app.post("/v1/chat/completions")(create_chat_completions_route(service))
    return TestClient(app)


def test_chat_route_signals_substitution_with_a_header(monkeypatch: MonkeyPatch) -> None:
    _clean_recorder(monkeypatch)

    class _Service:
        def handle_chat(self, payload: dict[str, Any], user_id: Any = None, api_key_id: Any = None) -> dict[str, Any]:
            payload["model"] = "qwen3.5:9b"
            return {"id": "c1", "model": "qwen3.5:9b", "choices": []}

    response = _chat_client(_Service()).post("/v1/chat/completions", json={"model": "gemma4:31b", "messages": []})
    assert response.status_code == 200
    assert response.headers["x-aiih-model-fallback"] == "gemma4:31b -> qwen3.5:9b"
    assert response.json()["model"] == "qwen3.5:9b"


def test_chat_route_omits_the_header_when_nothing_changed(monkeypatch: MonkeyPatch) -> None:
    _clean_recorder(monkeypatch)

    class _Service:
        def handle_chat(self, payload: dict[str, Any], user_id: Any = None, api_key_id: Any = None) -> dict[str, Any]:
            return {"id": "c1", "model": payload["model"], "choices": []}

    response = _chat_client(_Service()).post("/v1/chat/completions", json={"model": "gemma4:e4b", "messages": []})
    assert response.status_code == 200
    assert "x-aiih-model-fallback" not in response.headers


def test_chat_route_keeps_the_event_loop_running_while_the_service_works(monkeypatch: MonkeyPatch) -> None:
    """A slow handle_chat must not freeze the server: health checks and other
    requests are still answered while one request is queued or generating."""
    _clean_recorder(monkeypatch)

    class _Service:
        def handle_chat(self, payload: dict[str, Any], user_id: Any = None, api_key_id: Any = None) -> dict[str, Any]:
            time.sleep(0.2)
            return {"id": "c1", "model": payload["model"], "choices": []}

    ticks = 0

    async def _run() -> int:
        nonlocal ticks
        from router.openai.chat_adapter import create_chat_completions_route

        route = create_chat_completions_route(_Service())
        request = MagicMock()
        request.state.user_id = None
        request.state.api_key_id = None
        pending = asyncio.create_task(route(request, {"model": "gemma4:e4b", "messages": []}))
        while not pending.done():
            await asyncio.sleep(0.02)
            ticks += 1
        await pending
        return ticks

    assert asyncio.run(_run()) >= 5, "the event loop stopped while handle_chat was running"


def test_streaming_chat_route_keeps_the_event_loop_running(monkeypatch: MonkeyPatch) -> None:
    _clean_recorder(monkeypatch)

    class _Result:
        def __init__(self) -> None:
            self.iterator: list[dict[str, Any]] = []
            self.adapter: Any = None

    class _Service:
        def handle_streaming_chat(self, payload: dict[str, Any], user_id: Any = None, api_key_id: Any = None) -> Any:
            time.sleep(0.2)
            return _Result()

    ticks = 0

    async def _run() -> int:
        nonlocal ticks
        from router.openai.chat_adapter import create_chat_completions_route

        route = create_chat_completions_route(_Service())
        request = MagicMock()
        request.state.user_id = None
        request.state.api_key_id = None
        pending = asyncio.create_task(route(request, {"model": "gemma4:e4b", "messages": [], "stream": True}))
        while not pending.done():
            await asyncio.sleep(0.02)
            ticks += 1
        await pending
        return ticks

    assert asyncio.run(_run()) >= 5, "the event loop stopped while handle_streaming_chat was running"


def test_dashboard_surfaces_router_substitutions(monkeypatch: MonkeyPatch) -> None:
    from dashboard import dashboard_server

    def _payload(requested: str, served: str, count: int, timestamp: float) -> dict:
        return {
            "summary": {"substitutions": count, "pairs": [{"requested_model": requested, "served_model": served, "count": count}]},
            "events": [{"requested_model": requested, "served_model": served, "reason": "fallback_chain", "worker": "node-01:11435", "timestamp": timestamp}],
        }

    def _get(url: str, *args, **kwargs):
        response = _fake_response(_payload("gemma4:31b", "qwen3.5:9b", 3, 1796096587.0))
        if "8002" in url:
            response = _fake_response(_payload("gemma4:31b", "gemma4:e2b", 2, 1796096987.0))
        response.ok = True
        return response

    monkeypatch.setattr(dashboard_server, "get_session", lambda: MagicMock(get=_get))
    monkeypatch.setattr(dashboard_server, "_router_api_key", lambda: "key")

    fetched = dashboard_server._router_model_fallbacks()
    assert fetched["summary"]["substitutions"] == 5
    assert fetched["events"][0]["served_model"] == "gemma4:e2b"
    assert {entry["served_model"] for entry in fetched["events"]} == {"qwen3.5:9b", "gemma4:e2b"}

    alerts = dashboard_server._build_alerts(
        nodes=[{"node_id": "node-01", "status": "healthy"}],
        workers=[],
        metrics={},
        rerank_pool=[{"base_url": "http://127.0.0.1:11436", "ok": True}],
        model_fallbacks=fetched,
    )
    messages = [alert["message"] for alert in alerts]
    assert any("substitute model" in message for message in messages)


def test_dashboard_tolerates_a_missing_router(monkeypatch: MonkeyPatch) -> None:
    from dashboard import dashboard_server
    import requests as http_requests

    monkeypatch.setattr(dashboard_server, "get_session", lambda: MagicMock(get=lambda *args, **kwargs: (_ for _ in ()).throw(http_requests.ConnectionError("down"))))
    monkeypatch.setattr(dashboard_server, "_router_api_key", lambda: "key")
    fetched = dashboard_server._router_model_fallbacks()
    assert fetched == {"summary": {"substitutions": 0, "pairs": []}, "events": []}
