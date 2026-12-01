from __future__ import annotations

from config.settings import Settings


def test_learned_vram_profile_is_persisted_and_used(tmp_path) -> None:
    settings = Settings(config_dir=tmp_path, vram_reserve_mb=0)

    settings.record_model_vram_profiles({"learned-model": 12345})

    assert settings.model_vram_estimate_mb("learned-model") == 12345
    assert (tmp_path / "model_vram_profiles.json").exists()


def test_learned_vram_profile_without_device_delta_uses_reserve(tmp_path) -> None:
    settings = Settings(config_dir=tmp_path, vram_reserve_mb=4096)

    settings.record_model_vram_profiles({"learned-model": 12345})

    # A plain observed value carries no device delta, so admission must add
    # the configured reserve to stay safe against Ollama's under-reporting.
    assert settings.model_vram_estimate_mb("learned-model") == 12345 + 4096


def test_learned_vram_profile_with_device_delta_adds_it(tmp_path) -> None:
    settings = Settings(config_dir=tmp_path, vram_reserve_mb=0)

    settings.record_model_vram_profiles(
        {"learned-model": {"vram_mb": 12345, "device_delta_mb": 2800}}
    )

    assert settings.model_vram_estimate_mb("learned-model") == 12345 + 2800
    entry = settings._load_model_vram_profiles()["learned-model"]
    assert entry["vram_mb"] == 12345
    assert entry["device_delta_mb"] == 2800


def test_plain_observation_preserves_recorded_device_delta(tmp_path) -> None:
    settings = Settings(config_dir=tmp_path, vram_reserve_mb=0)

    settings.record_model_vram_profiles(
        {"cuda-model": {"vram_mb": 18000, "device_delta_mb": 2800}}
    )
    # A later plain Ollama observation must not wipe the recorded delta.
    settings.record_model_vram_profiles({"cuda-model": 18500})

    entry = settings._load_model_vram_profiles()["cuda-model"]
    assert entry["vram_mb"] == 18500
    assert entry.get("device_delta_mb") == 2800
    assert settings.model_vram_estimate_mb("cuda-model") == 18500 + 2800


def test_configured_vram_estimate_overrides_learned_profile(tmp_path) -> None:
    (tmp_path / "models.yaml").write_text(
        "models:\n  - name: configured-model\n    estimated_vram_mb: 20000\n",
        encoding="utf-8",
    )
    settings = Settings(config_dir=tmp_path, vram_reserve_mb=0)
    settings.record_model_vram_profiles({"configured-model": 10000})

    assert settings.model_vram_estimate_mb("configured-model") == 20000
