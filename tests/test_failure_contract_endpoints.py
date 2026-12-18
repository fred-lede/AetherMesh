from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi import HTTPException, Response

from providers.asr_base import ASRProviderError
from providers.base import ProviderError
from providers.tts_base import TTSProviderError


class _Stub:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def tts(self, payload: dict[str, Any]) -> bytes:
        raise self._exc

    def transcribe(self, **kwargs: Any) -> dict[str, Any]:
        raise self._exc

    def generate(self, model: str, prompt: str, n: int) -> list[str]:
        raise self._exc

    def images(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise self._exc


class _Upload:
    async def read(self) -> bytes:
        return b"audio"


def _detail(excinfo: pytest.ExceptionInfo[HTTPException]) -> dict[str, Any]:
    detail = excinfo.value.detail
    assert isinstance(detail, dict), f"expected a structured detail, got {detail!r}"
    assert detail.get("code")
    assert isinstance(detail.get("details"), dict)
    return detail


def test_tts_failure_carries_the_failure_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from router import audio_router

    monkeypatch.setattr(audio_router, "_ollama_tts_model_info", lambda model: None)
    monkeypatch.setattr(audio_router, "_resolve_adapter", lambda: _Stub(TTSProviderError("worker down", 503)))
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(audio_router.create_speech({"model": "xtts-v2", "input": "hi", "voice": "v"}))
    detail = _detail(excinfo)
    assert detail["message"] == "worker down"
    assert detail["details"]["model"] == "xtts-v2"


def test_asr_failure_carries_the_failure_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from router import audio_router

    monkeypatch.setattr(audio_router, "_resolve_asr_adapter", lambda: _Stub(ASRProviderError("gpu busy", 503)))
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(audio_router.create_transcription(file=_Upload(), model="whisper-large-v3"))
    _detail(excinfo)


def test_image_failure_carries_the_failure_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from router import image_router

    monkeypatch.setattr(image_router, "_resolve_image_provider", lambda model: None)
    monkeypatch.setattr(image_router, "_resolve_adapter", lambda: _Stub(RuntimeError("boom")))
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(image_router.create_image({"model": "sdxl", "prompt": "a cat"}, Response()))
    _detail(excinfo)


def test_decision_failure_carries_the_failure_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from router import decision_router

    monkeypatch.setattr(
        decision_router.provider_router, "resolve_provider",
        lambda model, registry: ("ollama", {"base_url": "http://127.0.0.1:11434"}),
    )

    def _raise(provider: Any, worker: Any) -> Any:
        raise ProviderError("worker down", status_code=503, code="worker_unavailable")

    monkeypatch.setattr(decision_router.provider_router, "adapter", _raise)
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(decision_router.systemone({"model": "qwen3.5:9b"}))
    _detail(excinfo)


def test_embeddings_failure_carries_the_failure_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from runtime.orchestration import openai_handler

    service = openai_handler.RouterService.__new__(openai_handler.RouterService)
    monkeypatch.setattr(
        openai_handler.RouterService, "_resolve_provider_and_worker",
        lambda self, payload, allow_queue=True: ("ollama", {"base_url": "http://x"}),
    )

    def _raise(self: Any, provider: Any, worker: Any) -> Any:
        raise ProviderError("worker down", status_code=503, code="worker_unavailable")

    monkeypatch.setattr(openai_handler.RouterService, "_adapter", _raise)
    monkeypatch.setattr(openai_handler.RouterService, "_is_async_requested", lambda self, payload: False)
    monkeypatch.setattr(openai_handler.RouterService, "_finalize_request", lambda self, **kwargs: None)
    with pytest.raises(HTTPException) as excinfo:
        service.handle_embeddings({"model": "qwen3.5:9b", "input": "hi"})
    _detail(excinfo)

def test_openai_router_error_handler_keeps_details() -> None:
    import json

    from starlette.requests import Request

    from router.openai_router import http_exception_handler

    request = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []})
    exc = HTTPException(
        status_code=404,
        detail={
            "code": "model_delisted",
            "message": "gone",
            "type": "not_found_error",
            "details": {"model": "m", "alternatives": [{"model": "other"}]},
        },
    )
    body = json.loads(http_exception_handler(request, exc).body)
    assert body["error"]["type"] == "not_found_error"
    assert body["error"]["details"]["model"] == "m"
    assert body["error"]["details"]["alternatives"] == [{"model": "other"}]


def test_alternatives_resolve_a_provider_prefixed_name() -> None:
    from runtime.errors.candidates import alternatives_for

    plain = alternatives_for("gemma4:e4b")
    prefixed = alternatives_for("ollama/gemma4:e4b")
    assert plain
    assert prefixed == plain
