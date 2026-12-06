from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from config.settings import Settings
from router.openai import codex_catalog
from router.openai.codex_catalog import build_codex_catalog, create_codex_models_route

REQUIRED_CODEX_FIELDS = (
    "slug",
    "display_name",
    "description",
    "supported_reasoning_levels",
    "shell_type",
    "visibility",
    "supported_in_api",
    "priority",
    "availability_nux",
    "upgrade",
    "model_messages",
    "truncation_policy",
    "context_window",
    "max_context_window",
    "input_modalities",
)


def test_allowlist_keeps_only_the_requested_slugs_in_their_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(codex_catalog.settings), "codex_model_allowlist", ["iq3_s", "gemma4:e2b"])
    models = [_model("gemma4:e2b"), _model("qwen3.5:9b"), _model("iq3_s", provider="UM890-Strata")]
    catalog = build_codex_catalog(
        models,
        workers=[_worker(models=["gemma4:e2b", "qwen3.5:9b"])],
        configured_providers=["UM890-Strata"],
    )
    assert [entry["slug"] for entry in catalog] == ["iq3_s", "gemma4:e2b"]
    assert [entry["priority"] for entry in catalog] == [1, 2]


def test_unknown_allowlist_slug_does_not_invent_an_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(codex_catalog.settings), "codex_model_allowlist", ["gemma4:e2b", "not-installed"])
    catalog = build_codex_catalog([_model("gemma4:e2b")], workers=[_worker(models=["gemma4:e2b"])])
    assert [entry["slug"] for entry in catalog] == ["gemma4:e2b"]


def _model(
    model_id: str,
    *,
    name: str | None = None,
    provider: str = "ollama",
    capabilities: list[str] | None = None,
    context_length: int | None = 262144,
) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": provider,
        "metadata": {
            "name": name or model_id,
            "provider": provider,
            "capabilities": capabilities if capabilities is not None else ["chat", "tools"],
            "context_length": context_length,
        },
    }


def _worker(*, port: int = 11434, models: list[str], free_mb: int | None = 20000, status: str = "healthy") -> dict[str, Any]:
    return {
        "worker_id": f"node-01:{port}",
        "node_id": "node-01",
        "provider": "ollama",
        "port": port,
        "status": status,
        "models": models,
        "gpu_memory_free_mb": free_mb,
    }


def _estimate(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setattr(type(Settings()), "model_vram_estimate_mb", lambda self, name: value)


def test_chat_model_becomes_a_codex_entry_with_every_required_field() -> None:
    catalog = build_codex_catalog(
        [_model("gemma4:e4b")],
        workers=[_worker(models=["gemma4:e4b"])],
        configured_providers=[],
        context_cap=65536,
    )

    assert [entry["slug"] for entry in catalog] == ["gemma4:e4b"]
    entry = catalog[0]
    for field in REQUIRED_CODEX_FIELDS:
        assert field in entry, f"missing {field}"
    assert entry["visibility"] == "list"
    assert entry["supported_in_api"] is True
    assert entry["shell_type"] == "unified_exec"
    assert entry["truncation_policy"] == {"mode": "tokens", "limit": 10000}
    assert entry["model_messages"]["instructions_template"].strip()
    assert "{{" not in entry["model_messages"]["instructions_template"]


def test_non_chat_models_are_left_out_of_the_catalog() -> None:
    catalog = build_codex_catalog(
        [
            _model("gemma4:e4b"),
            _model("qwen3-embedding:0.6b", capabilities=["embeddings", "tools", "thinking"]),
            _model("phonon", capabilities=["tts", "audio", "chat"]),
            _model("bge-reranker-v2-m3", provider="llama-server", capabilities=["rerank"]),
            _model("x/flux2-klein:4b", capabilities=["image_gen"]),
        ],
        workers=[_worker(models=["gemma4:e4b", "qwen3-embedding:0.6b", "phonon"])],
        configured_providers=[],
        context_cap=65536,
    )

    assert [entry["slug"] for entry in catalog] == ["gemma4:e4b"]


def test_ollama_model_without_a_healthy_worker_is_left_out() -> None:
    workers = [_worker(models=["gemma4:e2b"]), _worker(port=11435, models=["gemma4:e4b"], status="dead")]

    assert build_codex_catalog([_model("gemma4:e2b")], workers=workers, context_cap=65536)
    assert build_codex_catalog([_model("gemma4:e4b")], workers=workers, context_cap=65536) == []
    assert build_codex_catalog([_model("gemma4:31b")], workers=workers, context_cap=65536) == []


def test_ollama_model_that_does_not_fit_free_vram_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    _estimate(monkeypatch, 12000)

    tight = build_codex_catalog(
        [_model("gemma4:e4b")],
        workers=[_worker(models=["gemma4:e4b"], free_mb=5000)],
        context_cap=65536,
    )
    assert tight == []

    roomy = build_codex_catalog(
        [_model("gemma4:e4b")],
        workers=[_worker(models=["gemma4:e4b"], free_mb=20000)],
        context_cap=65536,
    )
    assert [entry["slug"] for entry in roomy] == ["gemma4:e4b"]


def test_workers_without_a_vram_reading_still_admit_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _estimate(monkeypatch, 12000)

    catalog = build_codex_catalog(
        [_model("gemma4:e4b-mlx")],
        workers=[_worker(models=["gemma4:e4b-mlx"], free_mb=None)],
        context_cap=65536,
    )

    assert [entry["slug"] for entry in catalog] == ["gemma4:e4b-mlx"]


def test_context_window_is_capped_but_the_model_max_is_kept() -> None:
    catalog = build_codex_catalog(
        [_model("gemma4:e4b", context_length=262144), _model("gemma4:e2b", context_length=32768)],
        workers=[_worker(models=["gemma4:e4b", "gemma4:e2b"])],
        context_cap=65536,
    )

    by_slug = {entry["slug"]: entry for entry in catalog}
    assert by_slug["gemma4:e4b"]["context_window"] == 65536
    assert by_slug["gemma4:e4b"]["max_context_window"] == 262144
    assert by_slug["gemma4:e2b"]["context_window"] == 32768
    assert by_slug["gemma4:e2b"]["max_context_window"] == 32768


def test_models_are_ordered_by_the_context_they_advertise() -> None:
    catalog = build_codex_catalog(
        [_model("small", context_length=8192), _model("big", context_length=262144)],
        workers=[_worker(models=["small", "big"])],
        context_cap=65536,
    )

    assert [entry["slug"] for entry in catalog] == ["big", "small"]
    assert catalog[0]["priority"] < catalog[1]["priority"]


def test_cloud_models_need_configured_credentials() -> None:
    models = [_model("UM890-Strata/iq3_xxs", name="iq3_xxs", provider="UM890-Strata")]

    assert build_codex_catalog(models, workers=[], configured_providers=set(), context_cap=65536) == []

    catalog = build_codex_catalog(models, workers=[], configured_providers={"UM890-Strata"}, context_cap=65536)
    assert [entry["slug"] for entry in catalog] == ["UM890-Strata/iq3_xxs"]


def test_cloud_models_are_hidden_while_every_credential_is_cooling() -> None:
    models = [_model("UM890-Strata/iq3_xxs", name="iq3_xxs", provider="UM890-Strata")]

    catalog = build_codex_catalog(
        models,
        configured_providers={"UM890-Strata"},
        cooling_providers={"UM890-Strata"},
        context_cap=65536,
    )

    assert catalog == []


def test_the_catalog_follows_the_openai_path_not_the_routing_provider_switch() -> None:
    """AetherMesh routes /v1/responses by credentials, so a routing-state switch must not hide a
    provider that would still answer. The catalog therefore never reads routing state."""
    models = [_model("UM890-Strata/iq3_xxs", name="iq3_xxs", provider="UM890-Strata")]

    catalog = build_codex_catalog(models, configured_providers={"UM890-Strata"}, context_cap=65536)

    assert [entry["slug"] for entry in catalog] == ["UM890-Strata/iq3_xxs"]


def test_reasoning_levels_and_modalities_follow_the_declared_capabilities() -> None:
    catalog = build_codex_catalog(
        [
            _model("thinking-model", capabilities=["chat", "tools", "thinking"]),
            _model("plain-model", capabilities=["chat"]),
            _model("vision-model", capabilities=["chat", "vision", "audio"]),
        ],
        workers=[_worker(models=["thinking-model", "plain-model", "vision-model"])],
        context_cap=65536,
    )

    by_slug = {entry["slug"]: entry for entry in catalog}
    assert [level["effort"] for level in by_slug["thinking-model"]["supported_reasoning_levels"]] == ["low", "medium", "high"]
    assert by_slug["thinking-model"]["default_reasoning_level"] == "medium"
    assert by_slug["plain-model"]["supported_reasoning_levels"] == []
    assert by_slug["plain-model"]["default_reasoning_level"] is None
    assert by_slug["vision-model"]["input_modalities"] == ["text", "image", "audio"]
    assert by_slug["plain-model"]["input_modalities"] == ["text"]


def test_slugs_stay_unique_and_usable_when_names_collide_across_providers() -> None:
    catalog = build_codex_catalog(
        [
            _model("ollama/gemma4:e4b", name="gemma4:e4b", provider="ollama"),
            _model("UM890-Strata/gemma4:e4b", name="gemma4:e4b", provider="UM890-Strata"),
        ],
        workers=[_worker(models=["gemma4:e4b"])],
        configured_providers={"UM890-Strata"},
        context_cap=65536,
    )

    slugs = [entry["slug"] for entry in catalog]
    assert len(slugs) == len(set(slugs)) == 2
    assert all(slug.strip() for slug in slugs)


def test_a_provider_with_one_free_credential_is_not_counted_as_cooling() -> None:
    live = codex_catalog.credential_pool_status
    try:
        codex_catalog.credential_pool_status = lambda: {
            "UM890-Strata": [{"label": "a", "on_cooldown": True}, {"label": "b", "on_cooldown": False}],
            "agnes": [{"label": "a", "on_cooldown": True}],
        }
        assert codex_catalog._cooling_providers() == {"agnes"}
    finally:
        codex_catalog.credential_pool_status = live


def test_route_wraps_the_catalog_in_the_models_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codex_catalog, "_cluster_workers", lambda: [_worker(models=["gemma4:e4b"])])
    monkeypatch.setattr(codex_catalog, "_configured_providers", lambda: set())
    monkeypatch.setattr(codex_catalog, "_cooling_providers", lambda: set())

    app = FastAPI()
    app.get("/codex/models")(create_codex_models_route(_ServiceStub([_model("gemma4:e4b")])))

    payload = TestClient(app).get("/codex/models?client_version=0.174.0").json()

    assert list(payload) == ["models"]
    assert [entry["slug"] for entry in payload["models"]] == ["gemma4:e4b"]


class _ServiceStub:
    def __init__(self, models: list[dict[str, Any]]) -> None:
        self._models = models

    def list_models(self) -> dict[str, Any]:
        return {"object": "list", "data": self._models}
