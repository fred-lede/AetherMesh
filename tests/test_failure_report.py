from __future__ import annotations

import json

from router.anthropic_router import http_exception_handler
from runtime.errors.failure_report import (
    FAILURE_STATUS,
    FAILURE_TYPE,
    FailureCode,
    build_failure,
    failure_http_error,
)
from runtime.orchestration.openai_handler import RouterService


def test_every_code_has_status_and_type():
    for code in FailureCode:
        assert code.value in FAILURE_STATUS
        assert code.value in FAILURE_TYPE


def test_queue_full_is_429_with_retry_after():
    exc = failure_http_error("queue_full", message="排队中", retry_after_s=12)
    assert exc.status_code == 429
    assert exc.headers == {"Retry-After": "12"}


def test_tokens_exhausted_is_200():
    assert FAILURE_STATUS["tokens_exhausted"] == 200


def test_build_failure_always_has_alternatives_list():
    body = build_failure("model_delisted", message="x", alternatives=[])
    assert body["details"]["alternatives"] == []


def test_as_http_error_carries_details():
    exc = RouterService()._as_http_error(
        status_code=404, code="model_delisted", message="x", details={"alternatives": []}
    )
    assert exc.detail["details"]["alternatives"] == []


def test_anthropic_envelope_keeps_code_and_details():
    exc = RouterService()._as_http_error(
        status_code=404, code="model_delisted", message="x", details={"alternatives": []}
    )
    body = json.loads(http_exception_handler(None, exc).body)
    assert body["type"] == "error"
    assert body["error"]["code"] == "model_delisted"
    assert body["error"]["details"]["alternatives"] == []