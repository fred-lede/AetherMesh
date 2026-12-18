from __future__ import annotations

import json
from typing import Any

from runtime.responses.response_stream import wrap_streaming_chunks


def _events(
    chunks: list[dict[str, Any]],
    response_id: str = "resp_schema_test",
    model: str = "test-model",
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for frame in wrap_streaming_chunks(iter(chunks), response_id, model):
        for line in frame.splitlines():
            if line.startswith("data: ") and line.strip() != "data: [DONE]":
                events.append(json.loads(line[len("data: ") :]))
    return events


def _text_chunks() -> list[dict[str, Any]]:
    return [
        {"choices": [{"delta": {"content": "Hello"}}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        },
    ]


def test_every_stream_event_carries_an_increasing_sequence_number() -> None:
    events = _events(_text_chunks())
    assert events
    sequences = [event["sequence_number"] for event in events]
    assert all(isinstance(sequence, int) and not isinstance(sequence, bool) for sequence in sequences)
    assert sequences == list(range(len(sequences)))


def test_sequence_numbers_restart_for_each_stream() -> None:
    first = _events(_text_chunks(), response_id="resp_first_stream")
    second = _events(_text_chunks(), response_id="resp_second_stream")
    assert first[0]["sequence_number"] == 0
    assert second[0]["sequence_number"] == 0


def test_openai_lifecycle_events_carry_created_at() -> None:
    events = _events(_text_chunks())
    for event_type in ("response.created", "response.in_progress", "response.completed"):
        event = next(candidate for candidate in events if candidate["type"] == event_type)
        created_at = event["response"]["created_at"]
        assert isinstance(created_at, int) and not isinstance(created_at, bool), event_type


def test_completed_usage_is_numeric_when_the_provider_omits_usage() -> None:
    events = _events([{"choices": [{"delta": {"content": "Hello"}, "finish_reason": "stop"}]}])
    completed = next(event for event in events if event["type"] == "response.completed")
    usage = completed["response"]["usage"]
    assert usage["input_tokens"] == 0
    assert usage["output_tokens"] == 0
    assert usage["total_tokens"] == 0


def test_failed_event_matches_the_stream_schema() -> None:
    events = _events([{"error": "upstream exploded"}])
    failed = next(event for event in events if event["type"] == "response.failed")
    assert isinstance(failed["sequence_number"], int)
    assert isinstance(failed["response"]["created_at"], int)
    usage = failed["response"]["usage"]
    assert isinstance(usage["input_tokens"], int)
    assert isinstance(usage["output_tokens"], int)


def test_every_in_progress_event_carries_the_model() -> None:
    events = _events(_text_chunks())
    in_progress = [event for event in events if event["type"] == "response.in_progress"]
    assert in_progress
    for event in in_progress:
        assert event["response"]["model"] == "test-model"


def test_keepalive_frames_carry_the_response_model() -> None:
    import asyncio
    import time

    from router.openai.responses_adapter import _stream_with_keepalive

    def slow_chunks():
        for frame in wrap_streaming_chunks(iter(_text_chunks()), "resp_keepalive", "gemma4:e4b"):
            yield frame
            if "response.output_text.delta" in frame:
                time.sleep(0.2)

    async def collect() -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        async for frame in _stream_with_keepalive(slow_chunks(), keepalive_interval=0.05):
            for line in frame.splitlines():
                if line.startswith("data: ") and line.strip() != "data: [DONE]":
                    events.append(json.loads(line[len("data: ") :]))
        return events

    events = asyncio.run(collect())
    keepalives = [event for event in events if event["type"] == "response.in_progress"]
    assert keepalives, "expected at least one keepalive frame"
    for event in keepalives:
        assert event["response"]["model"] == "gemma4:e4b"


def test_stream_failure_emits_response_failed() -> None:
    from runtime.errors.failure_report import build_failure
    from runtime.responses.response_stream import response_failed_event

    failure = build_failure(
        "worker_unavailable",
        message="No worker is available for `gemma4:12b`.",
        model="gemma4:12b",
        provider="ollama",
    )
    from runtime.responses.response_stream import response_stream_encoder

    event = response_failed_event("resp_failed", failure)
    assert event["type"] == "response.failed"
    response = json.loads(response_stream_encoder.encode(event).split("data: ", 1)[1])["response"]
    assert response["id"] == "resp_failed"
    assert response["status"] == "failed"
    assert response["error"]["code"] == "worker_unavailable"
    assert response["error"]["type"] == "server_error"
    assert response["error"]["details"]["model"] == "gemma4:12b"
