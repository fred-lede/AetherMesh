from __future__ import annotations

from enum import Enum
from typing import Any

from fastapi import HTTPException


class FailureCode(str, Enum):
    MODEL_DELISTED = "model_delisted"
    MODEL_NOT_IN_REGISTRY = "model_not_in_registry"
    UNSUPPORTED_CAPABILITIES = "unsupported_capabilities"
    PROVIDER_DISABLED = "provider_disabled"
    AUTH_ERROR = "auth_error"
    NO_CAPACITY = "no_capacity"
    QUEUE_FULL = "queue_full"
    WORKER_UNAVAILABLE = "worker_unavailable"
    TIMEOUT = "timeout"
    TOKENS_EXHAUSTED = "tokens_exhausted"
    UNCLASSIFIED_ERROR = "unclassified_error"


FAILURE_STATUS: dict[str, int] = {
    "model_delisted": 404,
    "model_not_in_registry": 404,
    "unsupported_capabilities": 400,
    "provider_disabled": 400,
    "auth_error": 401,
    "no_capacity": 429,
    "queue_full": 429,
    "worker_unavailable": 503,
    "timeout": 504,
    "tokens_exhausted": 200,
    "unclassified_error": 500,
}

FAILURE_TYPE: dict[str, str] = {
    "model_delisted": "not_found_error",
    "model_not_in_registry": "not_found_error",
    "unsupported_capabilities": "invalid_request_error",
    "provider_disabled": "invalid_request_error",
    "auth_error": "authentication_error",
    "no_capacity": "rate_limit_error",
    "queue_full": "rate_limit_error",
    "worker_unavailable": "server_error",
    "timeout": "server_error",
    "tokens_exhausted": "server_error",
    "unclassified_error": "server_error",
}


def build_failure(
    code: str,
    *,
    message: str,
    model: str | None = None,
    provider: str | None = None,
    worker: str | None = None,
    retry_after_s: float | None = None,
    alternatives: list[dict[str, Any]] | None = None,
    raw: str | None = None,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "model": model,
        "provider": provider,
        "worker": worker,
        "retry_after_s": retry_after_s,
        "alternatives": list(alternatives) if alternatives is not None else [],
    }
    if code == FailureCode.UNCLASSIFIED_ERROR.value and raw is not None:
        details["raw"] = raw
    return {"code": code, "type": FAILURE_TYPE[code], "message": message, "details": details}


def failure_http_error(code: str, *, message: str, **kw: Any) -> HTTPException:
    status = FAILURE_STATUS[code]
    headers = None
    if status == 429 and kw.get("retry_after_s") is not None:
        headers = {"Retry-After": str(int(kw["retry_after_s"]))}
    return HTTPException(status_code=status, detail=build_failure(code, message=message, **kw), headers=headers)

_DETAIL_KEYS = ("model", "provider", "worker", "retry_after_s", "alternatives", "raw")


def failure_from_exception(exc: BaseException) -> dict[str, Any]:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict) and detail.get("code"):
        extras = {k: v for k, v in (detail.get("details") or {}).items() if k in _DETAIL_KEYS}
        return build_failure(str(detail["code"]), message=str(detail.get("message") or exc), **extras)
    code = str(getattr(exc, "code", "") or "")
    if code in FAILURE_TYPE:
        return build_failure(code, message=str(exc))
    status = int(getattr(exc, "status_code", 0) or 0)
    if status == 429:
        code = "no_capacity"
    elif status == 504:
        code = "timeout"
    elif status in (502, 503):
        code = "worker_unavailable"
    else:
        code = "unclassified_error"
    return build_failure(code, message=str(exc), raw=str(exc) if code == "unclassified_error" else None)


def provider_failure_http_error(
    exc: BaseException,
    *,
    status_code: int | None = None,
    model: str | None = None,
    provider: str | None = None,
    worker: str | None = None,
) -> HTTPException:
    failure = failure_from_exception(exc)
    details = failure.setdefault("details", {})
    for key, value in (("model", model), ("provider", provider), ("worker", worker)):
        if value is not None:
            details[key] = value
    return HTTPException(status_code=status_code or FAILURE_STATUS[failure["code"]], detail=failure)
