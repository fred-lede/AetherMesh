from __future__ import annotations

import json
import logging
import threading
import uuid
from typing import Any, Iterable

from runtime.responses.output_converter import (
    incomplete_details_for,
    make_response_start_event,
    make_response_stream_error,
    make_response_completed_event,
    response_created_at,
)

logger = logging.getLogger("responses.stream")


class ResponseStreamEncoder:
    """Encode events as Codex-compatible SSE format: `data: {flat_json}\n\n`."""

    TERMINAL_EVENT_TYPES = frozenset(
        {"response.completed", "response.incomplete", "response.failed", "error"}
    )
    _MAX_TRACKED_STREAMS = 256

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sequences: dict[str, int] = {}

    def encode(self, event: dict[str, Any]) -> str:
        event_type = event.get("type", "event")
        data = event.get("data", {})
        flat: dict[str, Any] = {"type": event_type}
        if isinstance(data, dict):
            for k, v in data.items():
                if k != "type":
                    flat[k] = v
        flat["sequence_number"] = self._next_sequence(event_type, flat)
        return f"event: {event_type}\ndata: {json.dumps(flat, ensure_ascii=False, default=str)}\n\n"

    def encode_done(self) -> str:
        return "data: [DONE]\n\n"

    def _next_sequence(self, event_type: str, flat: dict[str, Any]) -> int:
        response = flat.get("response")
        stream_key = str(response["id"]) if isinstance(response, dict) and response.get("id") else "__unscoped__"
        with self._lock:
            sequence = self._sequences.get(stream_key, 0)
            if event_type in self.TERMINAL_EVENT_TYPES:
                self._sequences.pop(stream_key, None)
                return sequence
            if len(self._sequences) >= self._MAX_TRACKED_STREAMS and stream_key not in self._sequences:
                self._sequences.pop(next(iter(self._sequences)), None)
            self._sequences[stream_key] = sequence + 1
        return sequence


response_stream_encoder = ResponseStreamEncoder()


def wrap_streaming_chunks(
    chunks: Iterable[dict[str, Any] | str],
    response_id: str,
    model: str,
) -> Iterable[str]:
    yield response_stream_encoder.encode(make_response_start_event(response_id, model))
    yield response_stream_encoder.encode({
        "type": "response.in_progress",
        "data": {
            "type": "response.in_progress",
            "response": {
                "id": response_id,
                "object": "response",
                "created_at": response_created_at(),
                "model": model,
                "status": "in_progress",
            },
        },
    })

    emitted_done = False
    text_parts: list[str] = []
    item_id = f"msg_{uuid.uuid4().hex[:16]}"
    item_started = False
    content_started = False
    last_chunk: dict[str, Any] | None = None
    tool_calls: dict[int, dict[str, Any]] = {}
    reasoning_item: dict[str, Any] = {}

    for chunk in chunks:
        if isinstance(chunk, str):
            if chunk == "[DONE]":
                break
            try:
                chunk = json.loads(chunk)
            except (json.JSONDecodeError, TypeError):
                continue

        if isinstance(chunk, dict):
            if "error" in chunk:
                yield response_stream_encoder.encode(
                    make_response_stream_error(response_id, str(chunk["error"]))
                )
                yield response_stream_encoder.encode_done()
                return

            last_chunk = chunk

            reasoning_delta = _chunk_reasoning_delta(chunk)
            if reasoning_delta:
                if not reasoning_item:
                    reasoning_item = {"item_id": f"rs_{uuid.uuid4().hex[:16]}", "text": ""}
                    yield response_stream_encoder.encode(
                        _make_reasoning_item_added_event(response_id, reasoning_item["item_id"])
                    )
                    yield response_stream_encoder.encode(
                        _make_reasoning_summary_part_added_event(response_id, reasoning_item["item_id"])
                    )
                reasoning_item["text"] += reasoning_delta
                yield response_stream_encoder.encode(
                    _make_reasoning_summary_text_delta_event(
                        response_id, reasoning_item["item_id"], reasoning_delta,
                    )
                )

            chunk_tool_calls = _chunk_tool_call_deltas(chunk)
            if chunk_tool_calls:
                for tc in chunk_tool_calls:
                    idx = tc.get("index", 0)
                    fn = tc.get("function", {})
                    if idx not in tool_calls:
                        tool_calls[idx] = {
                            "item_id": f"fc_{uuid.uuid4().hex[:16]}",
                            "call_id": str(tc.get("id", "")),
                            "name": str(fn.get("name", "")),
                            "arguments": "",
                        }
                        yield response_stream_encoder.encode(
                            _make_tool_call_item_added_event(
                                response_id, tool_calls[idx]["item_id"],
                                tool_calls[idx]["call_id"], tool_calls[idx]["name"],
                                output_index=idx + (1 if item_started else 0),
                            )
                        )
                    call = tool_calls[idx]
                    if tc.get("id"):
                        call["call_id"] = str(tc["id"])
                    if fn.get("name"):
                        call["name"] = str(fn["name"])
                    arguments_delta = str(fn.get("arguments", "") or "")
                    call["arguments"] += arguments_delta
                    yield response_stream_encoder.encode(
                        _make_function_call_arguments_delta_event(
                            response_id, call["item_id"],
                            idx + (1 if item_started else 0), arguments_delta,
                        )
                    )

            for content in _chunk_text_deltas(chunk):
                if content and not item_started:
                    yield response_stream_encoder.encode(
                        _make_output_item_added_event(response_id, item_id, _message_index(reasoning_item))
                    )
                    item_started = True
                if content and not content_started:
                    yield response_stream_encoder.encode(
                        _make_content_part_added_event(response_id, item_id, _message_index(reasoning_item))
                    )
                    content_started = True
                if content:
                    text_parts.append(content)
                    yield response_stream_encoder.encode(
                        _make_output_text_delta_event(response_id, item_id, content, _message_index(reasoning_item))
                    )

            if _chunk_finished(chunk):
                full_text = "".join(text_parts)
                if content_started:
                    yield response_stream_encoder.encode(
                        _make_output_text_done_event(response_id, item_id, full_text, _message_index(reasoning_item))
                    )
                    yield response_stream_encoder.encode(
                        _make_content_part_done_event(response_id, item_id, full_text, _message_index(reasoning_item))
                    )
                if item_started:
                    yield response_stream_encoder.encode(
                        _make_output_item_done_event(response_id, item_id, full_text, _message_index(reasoning_item))
                    )
                for index, call in tool_calls.items():
                    output_index = index + (1 if item_started else 0) + (1 if reasoning_item else 0)
                    yield response_stream_encoder.encode(
                        _make_function_call_arguments_done_event(
                            response_id, call["item_id"], output_index, call["arguments"],
                        )
                    )
                    yield response_stream_encoder.encode(
                        _make_tool_call_item_done_event(
                            response_id, call, output_index,
                        )
                    )
                for event in _reasoning_done_events(response_id, reasoning_item):
                    yield response_stream_encoder.encode(event)
                completed_event = make_response_completed_event(
                    response_id,
                    model,
                    usage=_responses_usage(chunk),
                    output_text=full_text,
                    incomplete_details=incomplete_details_for(chunk),
                )
                _append_tool_call_outputs(completed_event, tool_calls)
                _prepend_reasoning_output(completed_event, reasoning_item)
                yield response_stream_encoder.encode(
                    completed_event
                )
                emitted_done = True
                break

    if not emitted_done:
        full_text = "".join(text_parts)
        if content_started:
            yield response_stream_encoder.encode(
                _make_output_text_done_event(response_id, item_id, full_text, _message_index(reasoning_item))
            )
            yield response_stream_encoder.encode(
                _make_content_part_done_event(response_id, item_id, full_text, _message_index(reasoning_item))
            )
        if item_started:
            yield response_stream_encoder.encode(
                _make_output_item_done_event(response_id, item_id, full_text, _message_index(reasoning_item))
            )
        for index, call in tool_calls.items():
            output_index = index + (1 if item_started else 0) + (1 if reasoning_item else 0)
            yield response_stream_encoder.encode(
                _make_function_call_arguments_done_event(
                    response_id, call["item_id"], output_index, call["arguments"],
                )
            )
            yield response_stream_encoder.encode(
                _make_tool_call_item_done_event(response_id, call, output_index)
            )
        for event in _reasoning_done_events(response_id, reasoning_item):
            yield response_stream_encoder.encode(event)
        completed_event = make_response_completed_event(
            response_id, model,
            usage=_responses_usage(last_chunk or {}),
            output_text=full_text,
            incomplete_details=incomplete_details_for(last_chunk),
        )
        _append_tool_call_outputs(completed_event, tool_calls)
        _prepend_reasoning_output(completed_event, reasoning_item)
        yield response_stream_encoder.encode(
            completed_event
        )

    yield response_stream_encoder.encode_done()


def make_function_call_queue_event(
    response_id: str,
    item_id: str,
    call_id: str,
    name: str,
    arguments: str = "",
) -> dict[str, Any]:
    return {
        "type": "response.function_call.queue",
        "data": {
            "type": "response.function_call.queue",
            "response": {"id": response_id},
            "item": {
                "id": item_id,
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "parsed_arguments": _try_parse_args(arguments),
                "arguments": arguments,
                "status": "in_progress",
            },
        },
    }


def make_function_call_call_event(
    response_id: str,
    item_id: str,
    call_id: str,
    name: str,
    arguments: str = "",
) -> dict[str, Any]:
    return {
        "type": "response.function_call.call",
        "data": {
            "type": "response.function_call.call",
            "response": {"id": response_id},
            "item": {
                "id": item_id,
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "parsed_arguments": _try_parse_args(arguments),
                "arguments": arguments,
                "status": "completed",
            },
        },
    }


def make_function_call_output_event(
    response_id: str,
    call_id: str,
    output: str,
    is_error: bool = False,
) -> dict[str, Any]:
    return {
        "type": "response.function_call.output",
        "data": {
            "type": "response.function_call.output",
            "response": {"id": response_id},
            "call_id": call_id,
            "output": output,
        },
    }


def make_function_call_arguments_delta_event(
    response_id: str,
    delta: str,
) -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.delta",
        "data": {
            "type": "response.function_call_arguments.delta",
            "response": {"id": response_id},
            "delta": delta,
        },
    }


def make_text_delta_event(
    response_id: str,
    delta: str,
    index: int = 0,
) -> dict[str, Any]:
    return {
        "type": "response.output_text.delta",
        "data": {
            "type": "response.output_text.delta",
            "response": {"id": response_id},
            "delta": delta,
            "index": index,
        },
    }


def _chunk_text_deltas(chunk: dict[str, Any]) -> list[str]:
    deltas: list[str] = []
    choices = chunk.get("choices", [])
    if not isinstance(choices, list):
        return deltas
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content", "")
            if content:
                deltas.append(str(content))
        message = choice.get("message")
        if isinstance(message, dict):
            content = message.get("content", "")
            if content:
                deltas.append(str(content))
    return deltas


def _chunk_tool_call_deltas(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    choices = chunk.get("choices", [])
    if not isinstance(choices, list):
        return calls
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        tc = delta.get("tool_calls")
        if isinstance(tc, list):
            calls.extend(tc)
        message = choice.get("message")
        if isinstance(message, dict):
            tc = message.get("tool_calls")
            if isinstance(tc, list):
                calls.extend(tc)
    return calls


def _make_tool_call_item_added_event(
    response_id: str, item_id: str, call_id: str, name: str, *, output_index: int,
) -> dict[str, Any]:
    return {
        "type": "response.output_item.added",
        "data": {
            "type": "response.output_item.added",
            "response": {"id": response_id},
            "output_index": output_index,
            "item": {
                "id": item_id,
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": "",
                "status": "in_progress",
            },
        },
    }


def _make_function_call_arguments_delta_event(
    response_id: str, item_id: str, output_index: int, delta: str,
) -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.delta",
        "data": {
            "type": "response.function_call_arguments.delta",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": output_index,
            "delta": delta,
        },
    }


def _make_function_call_arguments_done_event(
    response_id: str, item_id: str, output_index: int, arguments: str,
) -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.done",
        "data": {
            "type": "response.function_call_arguments.done",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": output_index,
            "arguments": arguments,
        },
    }


def _make_tool_call_item_done_event(
    response_id: str, call: dict[str, Any], output_index: int,
) -> dict[str, Any]:
    return {
        "type": "response.output_item.done",
        "data": {
            "type": "response.output_item.done",
            "response": {"id": response_id},
            "output_index": output_index,
            "item": {
                "id": call["item_id"],
                "type": "function_call",
                "status": "completed",
                "call_id": call["call_id"],
                "name": call["name"],
                "arguments": call["arguments"],
            },
        },
    }


def _append_tool_call_outputs(
    completed_event: dict[str, Any],
    tool_calls: dict[int, dict[str, Any]],
) -> None:
    response = completed_event["data"]["response"]
    output = response.setdefault("output", [])
    for index, call in tool_calls.items():
        output.append({
            "id": call["item_id"],
            "type": "function_call",
            "status": "completed",
            "call_id": call["call_id"],
            "name": call["name"],
            "arguments": call["arguments"],
        })


def _chunk_finished(chunk: dict[str, Any]) -> bool:
    choices = chunk.get("choices", [])
    if not isinstance(choices, list):
        return False
    return any(
        isinstance(choice, dict) and bool(choice.get("finish_reason"))
        for choice in choices
    )


def _responses_usage(chunk: dict[str, Any]) -> dict[str, Any]:
    usage = chunk.get("usage", {})
    if not isinstance(usage, dict):
        usage = {}
    return {
        "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens", 0)),
        "output_tokens": usage.get("completion_tokens", usage.get("output_tokens", 0)),
        "total_tokens": usage.get("total_tokens", 0),
    }


def _make_output_item_added_event(response_id: str, item_id: str, output_index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.output_item.added",
        "data": {
            "type": "response.output_item.added",
            "response": {"id": response_id},
            "output_index": output_index,
            "item": {
                "id": item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        },
    }


def _make_content_part_added_event(response_id: str, item_id: str, output_index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.content_part.added",
        "data": {
            "type": "response.content_part.added",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        },
    }


def _make_output_text_delta_event(response_id: str, item_id: str, delta: str, output_index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.output_text.delta",
        "data": {
            "type": "response.output_text.delta",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": output_index,
            "content_index": 0,
            "delta": delta,
        },
    }


def _make_output_text_done_event(response_id: str, item_id: str, text: str, output_index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.output_text.done",
        "data": {
            "type": "response.output_text.done",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": output_index,
            "content_index": 0,
            "text": text,
        },
    }


def _make_content_part_done_event(response_id: str, item_id: str, text: str, output_index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.content_part.done",
        "data": {
            "type": "response.content_part.done",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": text, "annotations": []},
        },
    }


def _make_output_item_done_event(response_id: str, item_id: str, text: str, output_index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.output_item.done",
        "data": {
            "type": "response.output_item.done",
            "response": {"id": response_id},
            "output_index": output_index,
            "item": {
                "id": item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                }],
            },
        },
    }


def _capture_text_delta(event: dict[str, Any], text_parts: list[str]) -> None:
    if event.get("type") not in {"response.output_text.delta", "response.text.delta"}:
        return
    data = event.get("data", {})
    if isinstance(data, dict):
        delta = data.get("delta", "")
        if delta:
            text_parts.append(str(delta))


def _attach_completed_output(event: dict[str, Any], text: str) -> None:
    if event.get("type") != "response.completed" or not text:
        return
    data = event.get("data", {})
    if not isinstance(data, dict):
        return
    response = data.get("response")
    if not isinstance(response, dict):
        return
    if response.get("output"):
        return
    response["output"] = make_response_completed_event(
        str(response.get("id") or ""),
        str(response.get("model") or ""),
        output_text=text,
    )["data"]["response"]["output"]
    response["output_text"] = text


def make_output_item_added_event(
    response_id: str,
    item_id: str,
    item_type: str,
    role: str,
    call_id: str = "",
    name: str = "",
    arguments: str = "",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": item_id,
        "type": item_type,
    }
    if role:
        item["role"] = role
    if item_type == "function_call":
        item.update({
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            "status": "completed",
        })
    return {
        "type": "response.output_item.added",
        "data": {
            "type": "response.output_item.added",
            "response": {"id": response_id},
            "item": item,
        },
    }


def make_content_part_added_event(
    response_id: str,
    part: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "response.content_part.added",
        "data": {
            "type": "response.content_part.added",
            "response": {"id": response_id},
            "part": part,
        },
    }


def _try_parse_args(raw: str) -> Any:
    """Try to parse JSON arguments string, return raw on failure."""
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def _chunk_reasoning_delta(chunk: dict[str, Any]) -> str:
    """Read a provider reasoning delta (``delta.reasoning_content``) from a chunk."""
    for choice in chunk.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        for key in ("delta", "message"):
            part = choice.get(key)
            if isinstance(part, dict):
                value = part.get("reasoning_content") or part.get("reasoning")
                if value:
                    return str(value)
    return ""


def _message_index(reasoning_item: dict[str, Any]) -> int:
    """A reasoning item, when present, is the first output item."""
    return 1 if reasoning_item else 0


def _make_reasoning_item_added_event(response_id: str, item_id: str) -> dict[str, Any]:
    return {
        "type": "response.output_item.added",
        "data": {
            "type": "response.output_item.added",
            "response": {"id": response_id},
            "output_index": 0,
            "item": {"id": item_id, "type": "reasoning", "summary": []},
        },
    }


def _make_reasoning_summary_part_added_event(response_id: str, item_id: str) -> dict[str, Any]:
    return {
        "type": "response.reasoning_summary_part.added",
        "data": {
            "type": "response.reasoning_summary_part.added",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": 0,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": ""},
        },
    }


def _make_reasoning_summary_text_delta_event(
    response_id: str, item_id: str, delta: str,
) -> dict[str, Any]:
    return {
        "type": "response.reasoning_summary_text.delta",
        "data": {
            "type": "response.reasoning_summary_text.delta",
            "response": {"id": response_id},
            "item_id": item_id,
            "output_index": 0,
            "summary_index": 0,
            "delta": delta,
        },
    }


def _reasoning_done_events(response_id: str, item: dict[str, Any]) -> list[dict[str, Any]]:
    if not item:
        return []
    item_id = str(item.get("item_id") or "")
    text = str(item.get("text") or "")
    summary = [{"type": "summary_text", "text": text}]
    return [
        {
            "type": "response.reasoning_summary_text.done",
            "data": {
                "type": "response.reasoning_summary_text.done",
                "response": {"id": response_id},
                "item_id": item_id,
                "output_index": 0,
                "summary_index": 0,
                "text": text,
            },
        },
        {
            "type": "response.reasoning_summary_part.done",
            "data": {
                "type": "response.reasoning_summary_part.done",
                "response": {"id": response_id},
                "item_id": item_id,
                "output_index": 0,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": text},
            },
        },
        {
            "type": "response.output_item.done",
            "data": {
                "type": "response.output_item.done",
                "response": {"id": response_id},
                "output_index": 0,
                "item": {"id": item_id, "type": "reasoning", "summary": summary},
            },
        },
    ]


def _prepend_reasoning_output(completed_event: dict[str, Any], item: dict[str, Any]) -> None:
    if not item:
        return
    response = completed_event["data"]["response"]
    output = response.setdefault("output", [])
    output.insert(0, {
        "id": str(item.get("item_id") or ""),
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": str(item.get("text") or "")}],
    })


def response_failed_event(response_id: str, failure: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "response.failed",
        "data": {
            "type": "response.failed",
            "response": {
                "id": response_id,
                "object": "response",
                "created_at": response_created_at(),
                "status": "failed",
                "error": {
                    "code": failure.get("code"),
                    "type": failure.get("type"),
                    "message": failure.get("message"),
                    "details": failure.get("details") or {},
                },
            },
        },
    }
