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
