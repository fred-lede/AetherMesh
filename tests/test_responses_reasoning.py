from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

from providers.ollama_adapter import OllamaAdapter
from runtime.responses.output_converter import chat_completion_to_response
from runtime.responses.response_stream import response_stream_encoder, wrap_streaming_chunks


def _events(chunks: list[Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for item in wrap_streaming_chunks(iter(chunks), "resp_reasoning", "gemma4:e4b"):
        for line in item.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
    return events


def _chunk(delta: dict[str, Any], finish: str | None = None, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "id": "chatcmpl-reasoning",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gemma4:e4b",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        chunk["usage"] = usage
    return chunk


def test_ollama_chat_surfaces_thinking_as_reasoning_content() -> None:
    adapter = OllamaAdapter("http://127.0.0.1:31434", worker={"worker_id": "node-01:31434"})
    completion = adapter._to_chat_completion(
        "gemma4:e4b",
        {"message": {"role": "assistant", "content": "Blue", "thinking": "The coat is dark blue."}, "done": True},
    )
    assert completion["choices"][0]["message"]["reasoning_content"] == "The coat is dark blue."


def test_ollama_chat_omits_reasoning_content_when_the_model_does_not_think() -> None:
    adapter = OllamaAdapter("http://127.0.0.1:31434", worker={"worker_id": "node-01:31434"})
    completion = adapter._to_chat_completion(
        "gemma4:e4b",
        {"message": {"role": "assistant", "content": "Blue"}, "done": True},
    )
    assert "reasoning_content" not in completion["choices"][0]["message"]


def test_ollama_stream_surfaces_thinking_as_reasoning_deltas() -> None:
    response = MagicMock(status_code=200)
    response.ok = True
    response.encoding = "utf-8"
    response.iter_lines.return_value = [
        json.dumps({"message": {"role": "assistant", "thinking": "Looking at the coat."}}),
        json.dumps({"message": {"content": "Blue"}}),
        json.dumps({"message": {}, "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5}),
    ]

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch.object(OllamaAdapter, "_chat_payload", return_value={"model": "gemma4:e4b"}),
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
    ):
        get_session.return_value.post.return_value = response
        adapter = OllamaAdapter("http://127.0.0.1:31434", worker={"worker_id": "node-01:31434"})
        chunks = [chunk for chunk in adapter.stream({"model": "gemma4:e4b", "messages": []}) if isinstance(chunk, dict)]

    deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
    assert deltas[0].get("reasoning_content") == "Looking at the coat."
    assert any(delta.get("content") == "Blue" for delta in deltas)


def test_non_stream_response_carries_a_reasoning_item() -> None:
    completion = {
        "id": "chatcmpl-1",
        "model": "gemma4:e4b",
        "choices": [{"message": {"role": "assistant", "content": "Blue", "reasoning_content": "The coat is navy."}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    }
    response = chat_completion_to_response(completion, "gemma4:e4b", response_id="resp_reasoning")
    items = [item.to_dict() for item in response.output]
    assert [item["type"] for item in items] == ["reasoning", "message"]
    assert items[0]["id"].startswith("rs_")
    assert items[0]["summary"] == [{"type": "summary_text", "text": "The coat is navy."}]


def test_stream_emits_reasoning_summary_events() -> None:
    events = _events(
        [
            _chunk({"role": "assistant", "reasoning_content": "The coat looks navy."}),
            _chunk({"content": "Blue"}),
            _chunk({}, finish="stop", usage={"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}),
            "[DONE]",
        ]
    )
    types = [event.get("type") for event in events]
    assert "response.reasoning_summary_part.added" in types
    assert "response.reasoning_summary_text.delta" in types
    assert "response.reasoning_summary_text.done" in types
    assert "response.reasoning_summary_part.done" in types

    announced = [event for event in events if event.get("type") == "response.output_item.added"]
    assert announced[0]["item"]["type"] == "reasoning"
    assert announced[0]["item"]["summary"] == []
    assert announced[0]["output_index"] == 0

    delta = next(event for event in events if event.get("type") == "response.reasoning_summary_text.delta")
    assert delta["delta"] == "The coat looks navy."
    assert delta["summary_index"] == 0

    reasoning_done = next(
        event
        for event in events
        if event.get("type") == "response.output_item.done" and event["item"]["type"] == "reasoning"
    )
    assert reasoning_done["item"]["summary"][0]["text"] == "The coat looks navy."

    message_added = next(
        event
        for event in events
        if event.get("type") == "response.output_item.added" and event["item"]["type"] == "message"
    )
    assert message_added["output_index"] == 1

    completed = events[-1]
    assert completed["type"] == "response.completed"
    assert [item["type"] for item in completed["response"]["output"]] == ["reasoning", "message"]
    assert completed["response"]["output"][0]["summary"][0]["text"] == "The coat looks navy."


def test_stream_without_reasoning_emits_no_summary_events() -> None:
    events = _events(
        [
            _chunk({"role": "assistant", "content": "Blue"}),
            _chunk({}, finish="stop", usage={"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}),
            "[DONE]",
        ]
    )
    types = [event.get("type") for event in events]
    assert not any(str(event_type).startswith("response.reasoning") for event_type in types)
    assert response_stream_encoder is not None
