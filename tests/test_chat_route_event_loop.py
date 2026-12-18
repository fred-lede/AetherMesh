from __future__ import annotations

import asyncio
import time
from typing import Any

from unittest.mock import MagicMock

from pytest import MonkeyPatch


def test_chat_route_keeps_the_event_loop_running_while_the_service_works(monkeypatch: MonkeyPatch) -> None:
    """A slow handle_chat must not freeze the server: health checks and other
    requests are still answered while one request is queued or generating."""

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