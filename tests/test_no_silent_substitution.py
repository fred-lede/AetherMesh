from __future__ import annotations

import pytest
from fastapi import HTTPException


def _service(models: list[dict]):
    from runtime.orchestration.openai_handler import RouterService

    service = RouterService()
    service.registry = {"models": models}
    return service


def _tools_payload(model: str) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
        "tool_choice": "auto",
    }


def test_capability_mismatch_raises_instead_of_substituting(monkeypatch) -> None:
    monkeypatch.setattr("runtime.errors.candidates.get_models", lambda: [])
    service = _service(
        [
            {
                "name": "chat-only",
                "provider": "ollama",
                "capabilities": ["chat"],
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            }
        ]
    )
    payload = _tools_payload("chat-only")
    with pytest.raises(HTTPException) as exc:
        service._resolve_provider_and_worker(payload, allow_queue=False)
    assert exc.value.status_code == 400
    detail = exc.value.detail
    assert detail["code"] == "unsupported_capabilities"
    assert "tools" in detail["message"]
    assert payload["model"] == "chat-only"
    assert isinstance(detail.get("details", {}).get("alternatives"), list)


def test_substitution_chain_is_gone() -> None:
    from runtime.orchestration.openai_handler import RouterService

    for name in (
        "C_FALLBACK_MAP",
        "_local_ollama_fallback",
        "_alternate_ollama_fallback",
        "_configured_ollama_fallback",
        "_first_ollama_fallback",
        "_prioritize_warm_models",
    ):
        assert not hasattr(RouterService, name), name


def test_delisted_model_raises_with_alternatives(monkeypatch) -> None:
    monkeypatch.setattr("runtime.errors.candidates.get_models", lambda: [])
    monkeypatch.setattr(
        "runtime.orchestration.openai_handler.delist_cache",
        lambda: type("C", (), {"is_delisted": lambda self, model, provider: True})(),
    )
    service = _service(
        [
            {
                "name": "gone",
                "provider": "ollama",
                "capabilities": ["chat"],
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            }
        ]
    )
    with pytest.raises(HTTPException) as exc:
        service._resolve_provider_and_worker({"model": "gone", "messages": []}, allow_queue=False)
    assert exc.value.status_code == 404
    detail = exc.value.detail
    assert detail["code"] == "model_delisted"
    assert isinstance(detail.get("details", {}).get("alternatives"), list)


class _Response:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = str(self._payload)

    def json(self) -> dict:
        return self._payload


class _Session:
    def __init__(self, dispatch_status: int, tags_status: int) -> None:
        self.dispatch_status = dispatch_status
        self.tags_status = tags_status
        self.bodies: list[dict] = []

    def post(self, url: str, json: dict | None = None, timeout: int | None = None, **kwargs):
        self.bodies.append(json or {})
        return _Response(self.dispatch_status, {"detail": "model not found"})

    def get(self, url: str, timeout: int | None = None, **kwargs):
        return _Response(self.tags_status, {})


def test_dispatch_not_found_remembers_the_delisting(monkeypatch) -> None:
    monkeypatch.setattr("runtime.errors.candidates.get_models", lambda: [])
    monkeypatch.setattr(
        "runtime.orchestration.openai_handler.delist_cache",
        lambda: type("C", (), {"is_delisted": lambda self, model, provider: False})(),
    )
    remembered: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "runtime.orchestration.openai_handler.remember_delist",
        lambda model, provider: remembered.append((model, provider)),
    )
    session = _Session(404, 404)
    monkeypatch.setattr("runtime.orchestration.openai_handler.get_session", lambda: session)
    service = _service(
        [
            {
                "name": "stale",
                "provider": "ollama",
                "capabilities": ["chat"],
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            }
        ]
    )
    with pytest.raises(HTTPException):
        service._resolve_provider_and_worker({"model": "stale", "messages": []}, allow_queue=False)
    assert remembered == [("stale", "ollama")]
    assert [body["model"] for body in session.bodies] == ["stale"]

def test_anthropic_path_has_no_fallback_hook():
    from pathlib import Path

    import runtime.orchestration.anthropic_converter as converter

    assert not hasattr(converter.anthropic_service, "_local_ollama_fallback")
    assert not hasattr(converter, "local_ollama_fallback")
    adapter_source = Path("router/anthropic/messages_adapter.py").read_text(encoding="utf-8")
    assert "X-AIIH-Fallback" not in adapter_source
