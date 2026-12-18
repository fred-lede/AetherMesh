from __future__ import annotations

import pytest
from fastapi import HTTPException

from runtime.orchestration.capabilities import required_anthropic_capabilities, required_openai_capabilities
from runtime.orchestration.openai_handler import RouterService
from runtime.orchestration.routing_engine import ModelRoutingEngine


def test_anthropic_required_capabilities_include_audio_vision_tools_thinking() -> None:
    required = required_anthropic_capabilities(
        {
            "model": "glm-4.7-flash:q4_K_M",
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": [{"name": "Search", "input_schema": {"type": "object"}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image", "source": {"type": "base64", "data": "img"}},
                        {"type": "audio", "source": {"type": "base64", "data": "aud"}},
                    ],
                }
            ],
        }
    )

    assert required == {"chat", "thinking", "tools", "vision", "audio"}


def test_openai_required_capabilities_include_nested_tool_result_image() -> None:
    required = required_openai_capabilities(
        {
            "model": "x",
            "messages": [
                {
                    "role": "tool",
                    "content": [
                        {
                            "type": "tool_result",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64,img"},
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    )

    assert required == {"chat", "vision"}


def test_routing_skips_exact_local_model_when_required_capability_missing() -> None:
    engine = ModelRoutingEngine()
    registry = [
        {
            "name": "text-only",
            "provider": "ollama",
            "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            "capabilities": ["chat", "tools"],
        },
        {
            "name": "vision-model",
            "provider": "ollama",
            "worker_bindings": [{"node_id": "node-01", "port": 11434}],
            "capabilities": ["chat", "tools", "vision"],
        },
    ]

    decision = engine.route(
        model="text-only",
        required_capabilities=["chat", "vision"],
        registry_models=registry,
    )

    assert decision.provider == "ollama"
    assert decision.model == "vision-model"
    assert any(
        "capability_fallback text-only -> vision-model" in rule
        for rule in decision.rules_applied
    )


def test_openai_resolver_uses_capability_fallback_before_dispatch(monkeypatch) -> None:
    # node_hosts comes from config/cluster.yaml on a real cluster; pin it so the test
    # asserts the resolver's behaviour instead of the machine's LAN address.
    monkeypatch.setattr("config.settings.Settings.node_hosts", lambda self: {})
    service = RouterService()
    service.registry = {
        "models": [
            {
                "name": "text-only",
                "provider": "ollama",
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
                "capabilities": ["chat"],
            },
            {
                "name": "vision-model",
                "provider": "ollama",
                "worker_bindings": [{"node_id": "node-01", "port": 11434}],
                "capabilities": ["chat", "vision"],
            },
        ]
    }
    payload = {
        "model": "text-only",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,img"},
                    }
                ],
            }
        ],
    }

    provider, worker = service._resolve_provider_and_worker(payload, allow_queue=False)

    assert provider == "ollama"
    assert payload["model"] == "vision-model"
    assert worker == {"base_url": "http://127.0.0.1:11434"}


def test_unknown_model_name_returns_404(monkeypatch: pytest.MonkeyPatch) -> None:
    service = RouterService()
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_find_registry_model", lambda model: None)

    payload = {"model": "definitely-not-a-model", "messages": [{"role": "user", "content": "hi"}]}

    with pytest.raises(HTTPException) as excinfo:
        service._resolve_provider_and_worker(payload, allow_queue=False)

    assert excinfo.value.status_code == 404
    assert excinfo.value.detail["code"] == "model_not_found"
    assert "definitely-not-a-model" in excinfo.value.detail["message"]


def test_unknown_model_with_provider_hint_is_not_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit provider/name hint keeps pass-through for models we do not list."""
    service = RouterService()
    monkeypatch.setattr(service, "_ensure_registry", lambda: None)
    monkeypatch.setattr(service, "_find_registry_model", lambda model: None)

    payload = {"model": "M4-Strata/some-unlisted-model", "messages": [{"role": "user", "content": "hi"}]}

    provider, worker = service._resolve_provider_and_worker(payload, allow_queue=False)

    assert provider == "M4-Strata"
    assert worker is None
