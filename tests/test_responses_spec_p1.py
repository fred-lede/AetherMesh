from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

from runtime.orchestration.openai_handler import RouterService
from runtime.responses.output_converter import chat_completion_to_response
from runtime.responses.response_models import (
    ResponseObject,
    ResponseStatus,
    make_text_output,
)
from runtime.responses.response_runtime import response_runtime
from runtime.responses.response_stream import wrap_streaming_chunks


def _events(stream) -> list[dict[str, Any]]:
    events = []
    for frame in stream:
        for line in str(frame).splitlines():
            if line.startswith("data: ") and line.strip() != "data: [DONE]":
                events.append(json.loads(line[len("data: "):]))
    return events


def _completion(content: str, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
    }


def _service(adapter: MagicMock, monkeypatch) -> RouterService:
    service = RouterService()
    service.registry = {"models": []}
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_resolve_provider_and_worker", lambda payload, allow_queue=False: ("ollama", None))
    monkeypatch.setattr(service, "_normalize_payload_for_provider", lambda payload, provider, worker=None: payload)
    monkeypatch.setattr(service, "_adapter", lambda provider, worker=None: adapter)
    monkeypatch.setattr(service, "_record_metrics", lambda **kwargs: None)
    return service


def test_stored_response_uses_the_created_at_key() -> None:
    payload = ResponseObject(
        id="resp_keys",
        created=1796000000,
        model="test-model",
        status=ResponseStatus.COMPLETED,
        output=[make_text_output("hello")],
    ).to_dict()
    assert payload["created_at"] == 1796000000
    assert "created" not in payload


def test_length_finish_reason_marks_the_response_incomplete() -> None:
    payload = chat_completion_to_response(_completion("cut off", "length"), model="test-model").to_dict()
    assert payload["status"] == "incomplete"
    assert payload["incomplete_details"] == {"reason": "max_output_tokens"}

    stopped = chat_completion_to_response(_completion("all done"), model="test-model").to_dict()
    assert stopped["status"] == "completed"
    assert "incomplete_details" not in stopped


def test_stream_reports_incomplete_when_the_model_hits_its_cap() -> None:
    chunks = [
        {"choices": [{"delta": {"content": "half"}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": {"prompt_tokens": 4, "completion_tokens": 512}},
    ]
    events = _events(wrap_streaming_chunks(iter(chunks), "resp_stream_incomplete", "test-model"))
    types = [event.get("type") for event in events]
    assert "response.incomplete" in types
    assert "response.completed" not in types
    terminal = [event for event in events if event.get("type") == "response.incomplete"][-1]
    response = terminal["response"]
    assert response["status"] == "incomplete"
    assert response["incomplete_details"] == {"reason": "max_output_tokens"}
    assert response["output_text"] == "half"


def test_previous_response_id_pulls_the_stored_turn_into_context(monkeypatch) -> None:
    adapter = MagicMock()
    adapter.chat.return_value = _completion("BLUE")
    service = _service(adapter, monkeypatch)
    response_runtime.register(
        ResponseObject(
            id="resp_prev",
            created=1,
            model="test-model",
            status=ResponseStatus.COMPLETED,
            output=[make_text_output("the answer is BLUE-4471")],
        )
    )

    service.handle_responses(
        {"model": "test-model", "input": "and the number?", "previous_response_id": "resp_prev", "store": False}
    )

    sent = adapter.chat.call_args.args[0]
    assert any("BLUE-4471" in str(message.get("content")) for message in sent["messages"])


def test_unknown_previous_response_id_does_not_break_the_request(monkeypatch) -> None:
    adapter = MagicMock()
    adapter.chat.return_value = _completion("BLUE")
    service = _service(adapter, monkeypatch)

    result = service.handle_responses({"model": "test-model", "input": "hi", "previous_response_id": "resp_missing"})

    assert result["status"] == "completed"


def test_truncation_disabled_keeps_every_turn(monkeypatch) -> None:
    adapter = MagicMock()
    adapter.chat.return_value = _completion("ok")
    service = _service(adapter, monkeypatch)
    history = [{"role": "user", "content": f"turn {index}"} for index in range(30)]

    service.handle_responses({"model": "test-model", "input": history, "truncation": "disabled", "store": False})
    kept = adapter.chat.call_args.args[0]["messages"]

    adapter.chat.reset_mock()
    service.handle_responses({"model": "test-model", "input": history, "store": False})
    trimmed = adapter.chat.call_args.args[0]["messages"]

    assert sum(1 for message in kept if message.get("content") in {f"turn {index}" for index in range(30)}) == 30
    assert len(trimmed) < len(kept)


def test_streaming_requests_honour_max_output_tokens(monkeypatch) -> None:
    adapter = MagicMock()
    adapter.stream.return_value = iter([
        {"choices": [{"delta": {"content": "hi"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 2, "completion_tokens": 1}},
    ])
    service = _service(adapter, monkeypatch)

    list(service.handle_streaming_responses({"model": "test-model", "input": "hi", "stream": True, "max_output_tokens": 128}))

    sent = adapter.stream.call_args.args[0]
    assert sent.get("max_tokens") == 128


def test_native_responses_payload_renames_the_token_key() -> None:
    converted = RouterService._responses_native_payload({"input": "hi", "max_tokens": 1024})
    assert converted == {"input": "hi", "max_output_tokens": 1024}
    assert RouterService._responses_native_payload({"max_output_tokens": 7}) == {"max_output_tokens": 7}


def test_streamed_response_becomes_retrievable(monkeypatch) -> None:
    adapter = MagicMock()
    adapter.stream.return_value = iter([
        {"choices": [{"delta": {"content": "streamed answer"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
    ])
    service = _service(adapter, monkeypatch)
    known = set(response_runtime._responses)

    list(service.handle_streaming_responses({"model": "test-model", "input": "hi", "stream": True}))

    new_ids = [response_id for response_id in response_runtime._responses if response_id not in known]
    assert new_ids, "the streamed response was never stored"
    stored = service.get_response(new_ids[0])
    assert stored["output_text"] == "streamed answer"
    assert stored["usage"]["input_tokens"] == 3
