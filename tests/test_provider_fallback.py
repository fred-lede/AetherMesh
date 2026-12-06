from __future__ import annotations

from runtime.observability.model_fallbacks import (
    REASON_PROVIDER_FALLBACK,
    ModelFallbackRecorder,
)


def test_provider_fallback_reason_constant():
    assert REASON_PROVIDER_FALLBACK == "provider_fallback"


def test_recorder_records_provider_fallback_same_model():
    """Provider failover keeps the same model name but a different provider/worker."""
    r = ModelFallbackRecorder()
    event = r.record(
        requested_model="iq3_xxs",
        served_model="iq3_xxs",
        reason=REASON_PROVIDER_FALLBACK,
        provider="strata-mac",
        worker="http://192.168.1.100:47832",
        detail="primary UM890-Strata failed: 503",
    )
    # record() returns None when requested == served (model unchanged) —
    # provider-level fallback must still be visible in recent()
    events = r.recent()
    # For pure provider fallback (same model), the event is stored regardless of the
    # model-name guard: the guard only skips when reason is NOT provider_fallback.
    assert len(events) == 1
    assert events[0]["reason"] == "provider_fallback"
    assert events[0]["provider"] == "strata-mac"

import pytest
from config.settings import Settings, settings


def test_provider_fallbacks_for_returns_empty_when_absent(monkeypatch):
    monkeypatch.setattr(
        type(settings), "model_registry",
        lambda self: {"models": [{"name": "m1", "provider": "openai"}]},
    )
    assert settings.provider_fallbacks_for("m1") == []


def test_provider_fallbacks_for_returns_list_when_present(monkeypatch):
    monkeypatch.setattr(
        type(settings), "model_registry",
        lambda self: {"models": [
            {"name": "m1", "provider": "strata-um890", "provider_fallbacks": ["strata-mac"]},
        ]},
    )
    assert settings.provider_fallbacks_for("m1") == ["strata-mac"]


def test_provider_fallbacks_for_unknown_model_returns_empty(monkeypatch):
    monkeypatch.setattr(
        type(settings), "model_registry",
        lambda self: {"models": []},
    )
    assert settings.provider_fallbacks_for("unknown") == []
