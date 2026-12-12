from __future__ import annotations

import pytest
import yaml
from fastapi import HTTPException

import dashboard.dashboard_server as dashboard_server
from config.settings import settings


REGISTRY = {
    "models": [
        {"name": "gemma4:e4b", "provider": "ollama", "capabilities": ["chat", "tools"]},
        {"name": "qwen3.8-basalt", "provider": "UM890-Strata", "capabilities": ["chat", "thinking", "tools", "vision"]},
        {"name": "iq3_xxs", "provider": "UM890-Strata", "capabilities": ["chat"]},
        {"name": "iq3_xxs", "provider": "K9-Strata", "capabilities": ["chat"]},
        {"name": "text-embedding:8b", "provider": "ollama", "capabilities": ["embeddings"]},
        {"name": "unsloth/Qwen4-35B-A3B-MLX-4bit", "provider": "M4-Strata", "capabilities": ["chat", "vision", "tools"]},
    ]
}


@pytest.fixture
def config_dir(monkeypatch, tmp_path):
    (tmp_path / "routing_rules.yaml").write_text(
        "fallback:\n"
        "  # chosen in the dashboard\n"
        "  default_model: gemma4:e4b\n"
        "  ollama_default_model: gemma4:e4b\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "config_dir", tmp_path)
    monkeypatch.setattr(type(settings), "model_registry", lambda self: REGISTRY)
    return tmp_path


def _rules(tmp_path):
    return yaml.safe_load((tmp_path / "routing_rules.yaml").read_text(encoding="utf-8"))["fallback"]


def test_options_list_every_registry_model_with_provider(config_dir) -> None:
    payload = dashboard_server.model_fallback_options()
    values = {option["value"] for option in payload["options"]}
    assert "gemma4:e4b" in values
    assert "qwen3.8-basalt" in values
    assert "text-embedding:8b" in values
    assert payload["current"] == "gemma4:e4b"
    by_name = {option["value"]: option for option in payload["options"]}
    assert by_name["gemma4:e4b"]["provider"] == "ollama"
    assert by_name["gemma4:e4b"]["local"] is True
    assert by_name["qwen3.8-basalt"]["local"] is False
    assert by_name["qwen3.8-basalt"]["capabilities"] == ["chat", "thinking", "tools", "vision"]
    assert by_name["qwen3.8-basalt"]["chat_capable"] is True
    assert by_name["text-embedding:8b"]["chat_capable"] is False


def test_ambiguous_names_are_disambiguated_with_provider(config_dir) -> None:
    payload = dashboard_server.model_fallback_options()
    dupes = [option for option in payload["options"] if option["model"] == "iq3_xxs"]
    assert {option["value"] for option in dupes} == {"UM890-Strata/iq3_xxs", "K9-Strata/iq3_xxs"}
    assert "iq3_xxs" not in {option["value"] for option in payload["options"]}


def test_update_writes_the_selected_model(config_dir) -> None:
    result = dashboard_server.model_fallback_update({"model": "qwen3.8-basalt"})
    assert result["ok"] is True
    assert result["model"] == "qwen3.8-basalt"
    assert _rules(config_dir)["default_model"] == "qwen3.8-basalt"
    assert "# chosen in the dashboard" in (config_dir / "routing_rules.yaml").read_text(encoding="utf-8")


def test_update_accepts_provider_slash_model(config_dir) -> None:
    dashboard_server.model_fallback_update({"model": "UM890-Strata/iq3_xxs"})
    rules = _rules(config_dir)
    assert rules["default_model"] == "iq3_xxs"
    assert rules["default_provider"] == "UM890-Strata"
    assert settings.default_fallback_model() == "iq3_xxs"
    assert settings.default_fallback_provider() == "UM890-Strata"


def test_update_accepts_a_model_whose_name_contains_a_slash(config_dir) -> None:
    result = dashboard_server.model_fallback_update({"model": "unsloth/Qwen4-35B-A3B-MLX-4bit"})
    assert result["model"] == "unsloth/Qwen4-35B-A3B-MLX-4bit"
    assert result["provider"] == "M4-Strata"
    rules = _rules(config_dir)
    assert rules["default_model"] == "unsloth/Qwen4-35B-A3B-MLX-4bit"
    assert settings.default_fallback_model() == "unsloth/Qwen4-35B-A3B-MLX-4bit"


def test_update_prefers_an_explicit_provider_field(config_dir) -> None:
    result = dashboard_server.model_fallback_update({"model": "iq3_xxs", "provider": "K9-Strata"})
    assert result["provider"] == "K9-Strata"
    rules = _rules(config_dir)
    assert rules["default_model"] == "iq3_xxs"
    assert rules["default_provider"] == "K9-Strata"


def test_update_rejects_unknown_model(config_dir) -> None:
    with pytest.raises(HTTPException) as exc:
        dashboard_server.model_fallback_update({"model": "does-not-exist"})
    assert exc.value.status_code == 400
    assert "does-not-exist" in str(exc.value.detail)


def test_update_rejects_blank_model(config_dir) -> None:
    with pytest.raises(HTTPException) as exc:
        dashboard_server.model_fallback_update({})
    assert exc.value.status_code == 400
