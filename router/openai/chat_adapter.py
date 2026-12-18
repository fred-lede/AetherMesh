from __future__ import annotations

import asyncio
from typing import Any

from fastapi import Body, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from router.streaming_router import async_stream_response
from runtime.orchestration.structured_output import StructuredOutputError

MODEL_FALLBACK_HEADER = "X-AIIH-Model-Fallback"


def _fallback_header_value(requested_model: Any, served_model: Any) -> str | None:
    requested = str(requested_model or "")
    served = str(served_model or "")
    if not requested or not served or requested == served:
        return None
    return f"{requested} -> {served}"


def create_chat_completions_route(service: Any):
    async def chat_completions(request: Request, payload: dict[str, Any] = Body(...)):
        user_id = getattr(request.state, "user_id", None)
        api_key_id = getattr(request.state, "api_key_id", None)
        requested_model = payload.get("model")
        if payload.get("stream"):
            result = await asyncio.to_thread(
                service.handle_streaming_chat, payload, user_id=user_id, api_key_id=api_key_id
            )
            response = await async_stream_response(result.iterator, request, adapter=result.adapter)
            header_value = _fallback_header_value(requested_model, payload.get("model"))
            if header_value:
                response.headers[MODEL_FALLBACK_HEADER] = header_value
            return response
        try:
            result = await asyncio.to_thread(
                service.handle_chat, payload, user_id=user_id, api_key_id=api_key_id
            )
        except StructuredOutputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        header_value = _fallback_header_value(requested_model, payload.get("model"))
        if header_value and isinstance(result, dict):
            return JSONResponse(content=jsonable_encoder(result), headers={MODEL_FALLBACK_HEADER: header_value})
        return result
    return chat_completions
