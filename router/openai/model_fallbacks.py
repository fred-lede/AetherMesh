from __future__ import annotations

from typing import Any, Callable

from runtime.observability.model_fallbacks import model_fallback_recorder


def create_model_fallback_route() -> Callable[..., dict[str, Any]]:
    def handler(limit: int = 50) -> dict[str, Any]:
        return {
            "summary": model_fallback_recorder.summary(),
            "events": model_fallback_recorder.recent(limit=limit),
        }

    return handler
