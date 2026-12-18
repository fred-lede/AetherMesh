from __future__ import annotations

import asyncio
import json
import logging
import queue as q_module
import uuid
import threading
from typing import Any, AsyncIterable, Iterable

from fastapi import APIRouter, Body, Request
from fastapi.responses import StreamingResponse

from runtime.responses.output_converter import response_created_at
from runtime.errors.failure_report import failure_from_exception
from runtime.responses.response_stream import response_failed_event, response_stream_encoder

logger = logging.getLogger("responses.adapter")


async def _stream_with_keepalive(
    sync_gen: Iterable[str],
    keepalive_interval: float = 8.0,
    adapter: Any | list[Any] | None = None,
) -> AsyncIterable[str]:
    _q: q_module.Queue = q_module.Queue(maxsize=100)
    _sentinel = object()
    _response_id: str = ""
    _response_model: str = ""
    _event_count: int = 0

    def _note_frame(item: Any) -> None:
        nonlocal _response_id, _response_model
        if not isinstance(item, str) or "response.created" not in item:
            return
        try:
            parsed = json.loads(item.split("data: ", 1)[1].rstrip())
        except (IndexError, json.JSONDecodeError):
            return
        response = parsed.get("response") or {}
        _response_id = str(response.get("id", "") or "") or _response_id
        _response_model = str(response.get("model", "") or "") or _response_model
        logger.info("Captured response_id: %s", _response_id)

    def _reader() -> None:
        try:
            for chunk in sync_gen:
                _q.put(chunk)
        except GeneratorExit:
            pass
        except BaseException as e:
            logger.error("Keepalive reader exception: %s", e)
            _q.put(e)
        finally:
            _q.put(_sentinel)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()
    logger.info("Keepalive reader thread started")

    try:
        while True:
            try:
                item = await asyncio.to_thread(_q.get, True, keepalive_interval)
            except q_module.Empty:
                yield response_stream_encoder.encode({
                    "type": "response.in_progress",
                    "data": {
                        "type": "response.in_progress",
                        "response": {
                            "id": _response_id,
                            "object": "response",
                            "created_at": response_created_at(),
                            "model": _response_model,
                            "status": "in_progress",
                        },
                    },
                })
                _event_count += 1
                continue
            if item is _sentinel:
                logger.info("Keepalive reader sentinel received, total events: %d", _event_count)
                break
            if isinstance(item, BaseException):
                logger.error("Keepalive reader exception item: %s", item)
                yield response_stream_encoder.encode(
                    response_failed_event(_response_id or f"resp_{uuid.uuid4().hex[:16]}", failure_from_exception(item))
                )
                return
            if not _response_id or not _response_model:
                _note_frame(item)
            try:
                data_json = item.split("data: ", 1)[1].rstrip()
                event_type = json.loads(data_json).get("type", "?")
            except (IndexError, json.JSONDecodeError):
                event_type = "?"
            logger.debug("SSE event: %s (id=%s)", event_type, _response_id or "?")
            _event_count += 1
            yield item
    finally:
        active_adapter = adapter[0] if isinstance(adapter, list) and adapter else adapter
        if active_adapter is not None:
            active_adapter.abort_stream()
        reader_thread.join(timeout=3)
        logger.info("Keepalive wrapper done, total events: %d", _event_count)


def create_responses_router(service: Any) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/responses")
    async def responses(request: Request, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        user_id = getattr(request.state, "user_id", None)
        api_key_id = getattr(request.state, "api_key_id", None)
        normalized = dict(payload)
        if "input_text" in normalized and "input" not in normalized:
            normalized["input"] = normalized.pop("input_text")
        stream = normalized.get("stream", False)
        if stream:
            adapter_ref: list[Any] = []
            sync_gen = service.handle_streaming_responses(
                normalized,
                user_id=user_id,
                api_key_id=api_key_id,
                stream_adapter_ref=adapter_ref,
            )
            async_gen = _stream_with_keepalive(sync_gen, adapter=adapter_ref)
            return StreamingResponse(
                async_gen,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        return service.handle_responses(normalized, user_id=user_id, api_key_id=api_key_id)

    @router.get("/v1/responses/{response_id}")
    def get_response(response_id: str) -> dict[str, Any]:
        return service.get_response(response_id)

    @router.delete("/v1/responses/{response_id}")
    def delete_response(response_id: str) -> dict[str, Any]:
        return service.delete_response(response_id)

    @router.patch("/v1/responses/{response_id}")
    def update_response(response_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return service.update_response(response_id, payload)

    return router
