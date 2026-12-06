from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from providers.base import ProviderError
from providers.ollama_adapter import OllamaAdapter


def test_missing_model_fails_fast_without_retrying() -> None:
    response = MagicMock(status_code=404)
    response.text = '{"error":"model \'gemma4:e4b\' not found"}'

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
    ):
        get_session.return_value.post.return_value = response
        adapter = OllamaAdapter("http://127.0.0.1:31434", worker={"worker_id": "node-01:31434"})
        with pytest.raises(ProviderError) as raised:
            adapter._post_chat_with_retry({"model": "gemma4:e4b"}, stream=False)

    assert get_session.return_value.post.call_count == 1
    assert raised.value.status_code == 404
    assert raised.value.code == "model_not_found"


def test_transient_failure_still_retries_before_raising() -> None:
    response = MagicMock(status_code=503)
    response.text = "engine is busy"

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
        patch("providers.ollama_adapter.time.sleep") as sleep,
    ):
        get_session.return_value.post.return_value = response
        adapter = OllamaAdapter("http://127.0.0.1:31436", worker={"worker_id": "node-01:31436"})
        with pytest.raises(ProviderError) as raised:
            adapter._post_chat_with_retry({"model": "gemma4:e4b"}, stream=False)

    assert get_session.return_value.post.call_count == 5
    assert sleep.call_count == 4
    assert raised.value.code == "provider_overloaded"


def test_stream_uses_configured_read_timeout() -> None:
    response = MagicMock(status_code=200)

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch.object(OllamaAdapter, "_chat_payload", return_value={"model": "test"}),
        patch("providers.ollama_adapter.settings.request_timeout_s", 30),
        patch("providers.ollama_adapter.settings.stream_read_timeout_s", 1800),
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
    ):
        get_session.return_value.post.return_value = response
        adapter = OllamaAdapter("http://127.0.0.1:11434")
        adapter._post_chat_with_retry({"model": "test"}, stream=True)

    assert get_session.return_value.post.call_args.kwargs["timeout"] == (30, 1800)


def test_non_stream_chat_gets_its_own_read_timeout() -> None:
    response = MagicMock(status_code=200)

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch.object(OllamaAdapter, "_chat_payload", return_value={"model": "test"}),
        patch("providers.ollama_adapter.settings.request_timeout_s", 30),
        patch("providers.ollama_adapter.settings.ollama_read_timeout_s", 900),
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
    ):
        get_session.return_value.post.return_value = response
        adapter = OllamaAdapter("http://127.0.0.1:11434")
        adapter._post_chat_with_retry({"model": "test"}, stream=False)

    assert get_session.return_value.post.call_args.kwargs["timeout"] == (30, 900)


def test_stream_waits_at_least_the_ollama_read_budget_for_the_first_chunk() -> None:
    response = MagicMock(status_code=200)

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch.object(OllamaAdapter, "_chat_payload", return_value={"model": "test"}),
        patch("providers.ollama_adapter.settings.request_timeout_s", 30),
        patch("providers.ollama_adapter.settings.stream_read_timeout_s", 15),
        patch("providers.ollama_adapter.settings.ollama_read_timeout_s", 900),
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
    ):
        get_session.return_value.post.return_value = response
        adapter = OllamaAdapter("http://127.0.0.1:11434")
        adapter._post_chat_with_retry({"model": "test"}, stream=True)

    assert get_session.return_value.post.call_args.kwargs["timeout"] == (30, 900)


def test_the_timeout_error_names_the_budget_that_was_actually_used() -> None:
    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch.object(OllamaAdapter, "_chat_payload", return_value={"model": "test"}),
        patch("providers.ollama_adapter.settings.request_timeout_s", 30),
        patch("providers.ollama_adapter.settings.stream_read_timeout_s", 15),
        patch("providers.ollama_adapter.settings.ollama_read_timeout_s", 45),
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
        patch("providers.ollama_adapter.time.sleep"),
    ):
        get_session.return_value.post.side_effect = requests.exceptions.Timeout("read timed out")
        adapter = OllamaAdapter("http://127.0.0.1:11434")
        with pytest.raises(ProviderError) as raised:
            adapter._post_chat_with_retry({"model": "test"}, stream=True)

    assert "45s" in str(raised.value)


def test_a_read_timeout_does_not_reprefill_the_full_attempt_budget() -> None:
    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch.object(OllamaAdapter, "_chat_payload", return_value={"model": "test"}),
        patch("providers.ollama_adapter.time.sleep"),
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", False),
    ):
        get_session.return_value.post.side_effect = requests.exceptions.Timeout("read timed out")
        adapter = OllamaAdapter("http://127.0.0.1:11434")
        with pytest.raises(ProviderError) as raised:
            adapter._post_chat_with_retry({"model": "test"}, stream=False)

    assert get_session.return_value.post.call_count == 2
    assert raised.value.code == "provider_timeout"
    assert "AIIH_OLLAMA_READ_TIMEOUT" in str(raised.value)


def test_tools_for_ollama_flattens_codex_namespace_flat_format() -> None:
    adapter = OllamaAdapter("http://127.0.0.1:11434")
    schema = {"type": "object", "properties": {"id": {"type": "integer"}}}
    tools = adapter._tools_for_ollama([
        {
            "type": "namespace",
            "name": "tickets",
            "tools": [
                {"type": "function", "name": "lookup_ticket", "description": "Look up", "inputSchema": schema}
            ],
        }
    ])
    assert tools == [{
        "type": "function",
        "function": {
            "name": "tickets.lookup_ticket",
            "description": "Look up",
            "parameters": {"type": "object", "properties": {}},
        },
    }]


def test_tools_for_ollama_namespace_nested_format_stays_qualified() -> None:
    adapter = OllamaAdapter("http://127.0.0.1:11434")
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    tools = adapter._tools_for_ollama([
        {
            "type": "namespace",
            "name": "web",
            "tools": [{"type": "function", "function": {"name": "search", "description": "Search", "parameters": schema}}],
        }
    ])
    assert tools[0]["function"]["name"] == "web.search"
    assert tools[0]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_stream_emits_tool_calls_from_done_chunk() -> None:
    response = MagicMock(ok=True)
    response.iter_lines.return_value = [json.dumps({
        "done": True,
        "done_reason": "stop",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "function": {"name": "list_files", "arguments": {"path": "."}},
            }],
        },
    })]

    adapter = OllamaAdapter("http://127.0.0.1:11434")
    with patch.object(adapter, "_post_chat_with_retry", return_value=response):
        chunks = list(adapter.stream({"model": "qwen3-coder:30b", "messages": [], "tools": []}))

    tool_chunk = next(chunk for chunk in chunks if isinstance(chunk, dict) and chunk["choices"][0]["delta"].get("tool_calls"))
    tool_call = tool_chunk["choices"][0]["delta"]["tool_calls"][0]
    assert tool_call["function"]["name"] == "list_files"
    assert json.loads(tool_call["function"]["arguments"]) == {"path": "."}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_model_switch_unloads_different_loaded_model() -> None:
    ps_response = MagicMock(ok=True)
    ps_response.json.return_value = {"models": [{"name": "gemma4:31b-it-qat"}]}
    unload_response = MagicMock(ok=True)

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", True),
        patch.object(OllamaAdapter, "_wait_for_model_switch_turn", return_value=True),
    ):
        get_session.return_value.get.return_value = ps_response
        get_session.return_value.post.return_value = unload_response
        adapter = OllamaAdapter(
            "http://127.0.0.1:31435",
            worker={"worker_id": "node-01:31435", "assignment_id": "current"},
        )
        adapter._prepare_model_switch("qwen3-coder:30b")

    get_session.return_value.post.assert_called_once_with(
        "http://127.0.0.1:31435/api/generate",
        json={"model": "gemma4:31b-it-qat", "keep_alive": 0},
        timeout=120,
    )


def test_model_switch_keeps_requested_model_loaded() -> None:
    ps_response = MagicMock(ok=True)
    ps_response.json.return_value = {"models": [{"name": "qwen3-coder:30b"}]}

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", True),
    ):
        get_session.return_value.get.return_value = ps_response
        adapter = OllamaAdapter("http://127.0.0.1:31436")
        adapter._prepare_model_switch("qwen3-coder:30b")

    get_session.return_value.post.assert_not_called()


def test_model_switch_waits_for_older_assignment() -> None:
    older_assignment = MagicMock(ok=True)
    older_assignment.json.return_value = {
        "workers": [{
            "worker_id": "node-01:31437",
            "metadata": {"active_assignments": {"older": 1.0, "current": 2.0}},
        }],
    }
    current_assignment = MagicMock(ok=True)
    current_assignment.json.return_value = {
        "workers": [{
            "worker_id": "node-01:31437",
            "metadata": {"active_assignments": {"current": 2.0}},
        }],
    }

    with (
        patch("providers.ollama_adapter.get_session") as get_session,
        patch("providers.ollama_adapter.settings.ollama_evict_on_model_switch", True),
        patch("providers.ollama_adapter.time.sleep") as sleep,
    ):
        get_session.return_value.get.side_effect = [older_assignment, current_assignment]
        adapter = OllamaAdapter(
            "http://127.0.0.1:31437",
            worker={"worker_id": "node-01:31437", "assignment_id": "current"},
        )
        assert adapter._wait_for_model_switch_turn()

    sleep.assert_called_once_with(1)


def _one_line_then_closed_socket():
    yield json.dumps({"message": {"role": "assistant", "content": "hi"}, "done": False})
    raise AttributeError("'NoneType' object has no attribute 'read'")


def test_stream_ends_cleanly_when_abort_closes_the_socket() -> None:
    response = MagicMock(ok=True)
    response.iter_lines.return_value = _one_line_then_closed_socket()

    adapter = OllamaAdapter("http://127.0.0.1:11434")
    with patch.object(adapter, "_post_chat_with_retry", return_value=response):
        chunks = adapter.stream({"model": "gemma4:e2b", "messages": []})
        first = next(chunks)
        adapter.abort_stream()
        rest = list(chunks)

    assert first["choices"][0]["delta"]["content"] == "hi"
    assert not [chunk for chunk in rest if isinstance(chunk, dict) and "error" in json.dumps(chunk)]


def test_socket_errors_still_raise_when_the_stream_was_not_aborted() -> None:
    response = MagicMock(ok=True)
    response.iter_lines.return_value = _one_line_then_closed_socket()

    adapter = OllamaAdapter("http://127.0.0.1:11434")
    with patch.object(adapter, "_post_chat_with_retry", return_value=response):
        chunks = adapter.stream({"model": "gemma4:e2b", "messages": []})
        next(chunks)
        with pytest.raises(AttributeError):
            list(chunks)
