from __future__ import annotations

from typing import Any

import pytest
import requests
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from providers.base import ProviderError
from router.openai.chat_adapter import create_chat_completions_route


def _make_service(monkeypatch, provider: str, fallbacks: list[str]):
    from runtime.orchestration.openai_handler import RouterService

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    service = RouterService()
    service.registry = {
        "models": [
            {
                "name": "test-model",
                "provider": provider,
                "capabilities": ["chat"],
                "provider_fallbacks": fallbacks,
            }
        ]
    }
    monkeypatch.setattr(
        service,
        "_resolve_provider_and_worker",
        lambda payload, allow_queue=False: (provider, None),
    )
    monkeypatch.setattr(service, "_normalize_payload_for_provider", lambda p, provider, worker: p)
    return service


class _ScriptedAdapter:
    def __init__(self, chat_exc: Exception | None = None, stream_factory=None):
        self._chat_exc = chat_exc
        self._stream_factory = stream_factory

    def is_available(self) -> bool:
        return True

    def chat(self, payload):
        if self._chat_exc is not None:
            raise self._chat_exc
        return {"choices": [{"message": {"content": "primary"}}]}

    def stream(self, payload):
        if self._stream_factory is not None:
            yield from self._stream_factory(payload)
            return
        yield {"choices": [{"delta": {"content": "primary"}}]}

    def responses(self, payload):
        return self.chat(payload)


class _ScriptedPool:
    def __init__(self, chat_exc: Exception | None = None, stream_exc: Exception | None = None, stream_items: list[Any] | None = None):
        self._chat_exc = chat_exc
        self._stream_exc = stream_exc
        self._stream_items = stream_items or []
        self.chat_calls = 0
        self.stream_calls = 0

    def chat(self, payload):
        self.chat_calls += 1
        if self._chat_exc is not None:
            raise self._chat_exc
        return {"choices": [{"message": {"content": "fallback"}}]}

    def stream(self, payload):
        self.stream_calls += 1
        if self._stream_exc is not None:
            raise self._stream_exc
        yield from self._stream_items


def _payload() -> dict[str, Any]:
    return {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}


def test_chat_failover_on_provider_error(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])
    monkeypatch.setattr(
        service,
        "_adapter",
        lambda p, w: _ScriptedAdapter(chat_exc=ProviderError("unauthorized", status_code=401, code="invalid_api_key")),
    )
    pool = _ScriptedPool()
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: pool if p == "provB" else None)
    payload = _payload()
    result = service.handle_chat(payload)
    assert result["choices"][0]["message"]["content"] == "fallback"
    assert pool.chat_calls == 1
    assert payload["_provider_failover"] == "provA -> provB"


def test_chat_no_failover_on_client_error(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])
    monkeypatch.setattr(
        service,
        "_adapter",
        lambda p, w: _ScriptedAdapter(chat_exc=ProviderError("bad", status_code=400, code="bad_request")),
    )
    pool = _ScriptedPool()
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: pool if p == "provB" else None)
    with pytest.raises(HTTPException) as excinfo:
        service.handle_chat(_payload())
    assert excinfo.value.status_code == 400
    assert pool.chat_calls == 0


def test_chat_no_failover_on_model_not_found(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])
    monkeypatch.setattr(
        service,
        "_adapter",
        lambda p, w: _ScriptedAdapter(chat_exc=ProviderError("gone", status_code=404, code="model_not_found")),
    )
    pool = _ScriptedPool()
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: pool if p == "provB" else None)
    with pytest.raises(HTTPException) as excinfo:
        service.handle_chat(_payload())
    assert excinfo.value.status_code == 404
    assert pool.chat_calls == 0


def test_chat_failover_exhausted_raises_original(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])
    monkeypatch.setattr(
        service,
        "_adapter",
        lambda p, w: _ScriptedAdapter(chat_exc=ProviderError("unauthorized", status_code=401, code="invalid_api_key")),
    )
    pool = _ScriptedPool(chat_exc=ProviderError("rate limited", status_code=429, code="rate_limit"))
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: pool if p == "provB" else None)
    with pytest.raises(HTTPException) as excinfo:
        service.handle_chat(_payload())
    assert excinfo.value.status_code == 401
    assert pool.chat_calls == 1


def test_chat_skips_fallback_without_pool(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])
    monkeypatch.setattr(
        service,
        "_adapter",
        lambda p, w: _ScriptedAdapter(chat_exc=ProviderError("unauthorized", status_code=401, code="invalid_api_key")),
    )
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: None)
    with pytest.raises(HTTPException) as excinfo:
        service.handle_chat(_payload())
    assert excinfo.value.status_code == 401


def test_chat_failover_on_timeout(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])
    monkeypatch.setattr(service, "_adapter", lambda p, w: _ScriptedAdapter(chat_exc=requests.Timeout("timed out")))
    pool = _ScriptedPool()
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: pool if p == "provB" else None)
    payload = _payload()
    result = service.handle_chat(payload)
    assert result["choices"][0]["message"]["content"] == "fallback"
    assert payload["_provider_failover"] == "provA -> provB"


def test_stream_failover_before_first_chunk(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])

    def failing_stream(payload):
        raise ProviderError("unauthorized", status_code=401, code="invalid_api_key")
        yield  # pragma: no cover

    monkeypatch.setattr(service, "_adapter", lambda p, w: _ScriptedAdapter(stream_factory=failing_stream))
    pool = _ScriptedPool(stream_items=[{"choices": [{"delta": {"content": "fb"}}]}, "[DONE]"])
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: pool if p == "provB" else None)
    payload = {**_payload(), "stream": True}
    result = service.handle_streaming_chat(payload)
    items = list(result.iterator)
    assert items == [{"choices": [{"delta": {"content": "fb"}}]}, "[DONE]"]
    assert payload["_provider_failover"] == "provA -> provB"


def test_stream_no_failover_after_partial_chunk(monkeypatch) -> None:
    service = _make_service(monkeypatch, "provA", ["provB"])

    def partial_then_fail(payload):
        yield {"choices": [{"delta": {"content": "partial"}}]}
        raise ProviderError("boom", status_code=500, code="provider_error")

    monkeypatch.setattr(service, "_adapter", lambda p, w: _ScriptedAdapter(stream_factory=partial_then_fail))
    pool = _ScriptedPool()
    monkeypatch.setattr("runtime.orchestration.openai_handler._cloud_pool", lambda p: pool if p == "provB" else None)
    payload = {**_payload(), "stream": True}
    result = service.handle_streaming_chat(payload)
    items = list(result.iterator)
    assert items[0] == {"choices": [{"delta": {"content": "partial"}}]}
    assert isinstance(items[1], dict) and "error" in items[1]
    assert items[-1] == "[DONE]"
    assert pool.stream_calls == 0
    assert "_provider_failover" not in payload


def test_route_sets_provider_failover_header() -> None:
    class _Stub:
        def handle_chat(self, payload, user_id=None, api_key_id=None):
            payload["_provider_failover"] = "provA -> provB"
            return {"choices": []}

    app = FastAPI()
    app.post("/v1/chat/completions")(create_chat_completions_route(_Stub()))
    resp = TestClient(app).post("/v1/chat/completions", json=_payload())
    assert resp.status_code == 200
    assert resp.headers["X-AIIH-Provider-Failover"] == "provA -> provB"


def test_route_without_failover_has_no_header() -> None:
    class _Stub:
        def handle_chat(self, payload, user_id=None, api_key_id=None):
            return {"choices": []}

    app = FastAPI()
    app.post("/v1/chat/completions")(create_chat_completions_route(_Stub()))
    resp = TestClient(app).post("/v1/chat/completions", json=_payload())
    assert resp.status_code == 200
    assert "X-AIIH-Provider-Failover" not in resp.headers