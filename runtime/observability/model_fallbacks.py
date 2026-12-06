from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field

logger = logging.getLogger("runtime.observability.model_fallbacks")

_MAX_EVENTS = 200

REASON_CAPABILITY = "capability"
REASON_FALLBACK_CHAIN = "fallback_chain"
REASON_WARM_PRIORITY = "warm_priority"
REASON_REGISTRY_FALLBACK = "registry_fallback"
REASON_PROVIDER_FALLBACK = "provider_fallback"


@dataclass
class ModelFallbackEvent:
    requested_model: str
    served_model: str
    reason: str
    provider: str = ""
    worker: str = ""
    detail: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ModelFallbackRecorder:
    def __init__(self, max_events: int = _MAX_EVENTS) -> None:
        self._events: deque[ModelFallbackEvent] = deque(maxlen=max_events)
        self._counts: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    def record(
        self,
        *,
        requested_model: str,
        served_model: str,
        reason: str,
        provider: str = "",
        worker: str = "",
        detail: str = "",
    ) -> ModelFallbackEvent | None:
        requested = str(requested_model or "").strip()
        served = str(served_model or "").strip()
        if not requested or not served:
            return None
        # Provider-level fallback keeps the same model name; only the
        # provider/worker changed. Skip the model-identity guard for that reason.
        if requested == served and reason != REASON_PROVIDER_FALLBACK:
            return None
        event = ModelFallbackEvent(
            requested_model=requested,
            served_model=served,
            reason=str(reason or ""),
            provider=str(provider or ""),
            worker=str(worker or ""),
            detail=str(detail or ""),
        )
        with self._lock:
            self._events.append(event)
            key = (requested, served)
            self._counts[key] = self._counts.get(key, 0) + 1
        logger.info(
            "Model substituted: %s -> %s (provider=%s worker=%s reason=%s)",
            requested,
            served,
            event.provider or "-",
            event.worker or "-",
            event.reason or "-",
        )
        return event

    def recent(self, limit: int = 50) -> list[dict[str, object]]:
        with self._lock:
            events = list(self._events)
        events.reverse()
        return [event.to_dict() for event in events[: max(0, int(limit))]]

    def summary(self) -> dict[str, object]:
        with self._lock:
            total = len(self._counts) and sum(self._counts.values())
            pairs = [
                {"requested_model": requested, "served_model": served, "count": count}
                for (requested, served), count in sorted(self._counts.items(), key=lambda item: -item[1])
            ]
        return {"substitutions": total, "pairs": pairs}

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._counts.clear()


model_fallback_recorder = ModelFallbackRecorder()
