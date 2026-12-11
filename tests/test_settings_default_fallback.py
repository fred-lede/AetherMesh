from __future__ import annotations

import yaml

from config.settings import settings


SAMPLE = """model_overrides: {}

fallback:
  # Chosen from the dashboard.
  default_model: qwen3.8-basalt
  ollama_default_model: gemma4:e4b

rules:
  - name: "Prefer local"
    model: "*"
    provider: ollama
"""


def _prepare(monkeypatch, tmp_path, text: str = SAMPLE) -> None:
    (tmp_path / "routing_rules.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(settings, "config_dir", tmp_path)


def test_default_fallback_model_reads_fallback_block(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path)
    assert settings.default_fallback_model() == "qwen3.8-basalt"


def test_save_replaces_value_and_keeps_comments_and_siblings(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path)
    settings.save_default_fallback_model("gemma4:e4b")
    text = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
    assert "# Chosen from the dashboard." in text
    assert "ollama_default_model: gemma4:e4b" in text
    data = yaml.safe_load(text)
    assert data["fallback"]["default_model"] == "gemma4:e4b"
    assert data["rules"][0]["name"] == "Prefer local"


def test_save_adds_key_when_block_has_no_default_model(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path, "fallback:\n  ollama_default_model: gemma4:e4b\n")
    settings.save_default_fallback_model("UM890-Strata/iq3_s")
    data = yaml.safe_load((tmp_path / "routing_rules.yaml").read_text(encoding="utf-8"))
    assert data["fallback"]["default_model"] == "UM890-Strata/iq3_s"
    assert data["fallback"]["ollama_default_model"] == "gemma4:e4b"


def test_save_records_provider_hint_and_clearing_removes_it(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path)
    settings.save_default_fallback_model("iq3_xxs", provider="UM890-Strata")
    text = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert data["fallback"]["default_model"] == "iq3_xxs"
    assert data["fallback"]["default_provider"] == "UM890-Strata"
    assert settings.default_fallback_provider() == "UM890-Strata"

    settings.save_default_fallback_model("qwen3.8-basalt")
    text = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert data["fallback"]["default_model"] == "qwen3.8-basalt"
    assert "default_provider" not in data["fallback"]


def test_save_creates_fallback_block_when_absent(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path, "model_overrides: {}\n")
    settings.save_default_fallback_model("gemma4:e4b")
    data = yaml.safe_load((tmp_path / "routing_rules.yaml").read_text(encoding="utf-8"))
    assert data["fallback"]["default_model"] == "gemma4:e4b"
    assert data["model_overrides"] == {}


def test_quotes_values_yaml_would_misread(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path)
    settings.save_default_fallback_model("model: with spaces")
    data = yaml.safe_load((tmp_path / "routing_rules.yaml").read_text(encoding="utf-8"))
    assert data["fallback"]["default_model"] == "model: with spaces"
