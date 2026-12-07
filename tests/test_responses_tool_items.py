from __future__ import annotations

import json
from typing import Any

from runtime.responses.output_converter import chat_completion_to_response
from runtime.responses.response_models import make_tool_call_output
from runtime.responses.response_models import ResponseStatus
from runtime.responses.response_stream import response_stream_encoder, wrap_streaming_chunks


def _events(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for item in wrap_streaming_chunks(iter(chunks), "resp_tool_shape", "test-model"):
        for line in item.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            body = line[len("data: ") :].strip()
            if body:
                events.append(json.loads(body))
    return events


def _tool_call_chunks() -> list[dict[str, Any]]:
    return [
        {
            "id": "chatcmpl-tool",
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_shape",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"Taipei"}'},
                            }
                        ],
                    },
                }
            ],
        },
        {
            "id": "chatcmpl-tool",
            "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        },
    ]


def test_streamed_function_call_item_is_complete_when_added() -> None:
    added = [event for event in _events(_tool_call_chunks()) if event.get("type") == "response.output_item.added"]
    assert added, "expected a function_call item to be announced"
    item = added[0]["item"]
    assert item["type"] == "function_call"
    assert item["call_id"] == "call_shape"
    assert item["name"] == "get_weather"
    assert item["arguments"] == "", "the spec's function_call item always carries an arguments string"


def test_function_call_output_item_carries_only_spec_fields() -> None:
    item = make_tool_call_output("call_shape", "get_weather", '{"city":"Taipei"}')
    payload = item.to_dict()
    assert payload["arguments"] == '{"city":"Taipei"}'
    assert "parsed_arguments" not in payload, "clients validate the item shape and reject unrecognized keys"
    assert set(payload) == {"id", "type", "status", "call_id", "name", "arguments"}


def test_non_streaming_tool_response_keeps_the_item_shape() -> None:
    response = chat_completion_to_response(
        {
            "id": "chatcmpl-tool",
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "call_shape", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        },
        "test-model",
    )

    assert response.status == ResponseStatus.COMPLETED
    body = response.to_dict()
    function_calls = [item for item in body["output"] if item["type"] == "function_call"]
    assert function_calls
    assert "parsed_arguments" not in function_calls[0]
    assert function_calls[0]["id"].startswith("fc_")


def test_encoder_still_wraps_the_tool_stream_without_extra_keys() -> None:
    flat = response_stream_encoder.encode({"type": "response.output_item.added", "data": {"item": {"type": "function_call"}}})
    assert '"parsed_arguments"' not in flat
