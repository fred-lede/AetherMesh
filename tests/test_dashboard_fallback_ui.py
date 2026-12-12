from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "dashboard" / "templates" / "index.html"
SCRIPT = REPO_ROOT / "dashboard" / "static" / "dashboard.js"


def test_fallback_picker_markup_exists() -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    assert 'id="fallback-model-select"' in html
    assert 'onclick="saveDefaultFallbackModel(event)"' in html


def test_script_wires_the_picker_to_the_api() -> None:
    js = SCRIPT.read_text(encoding="utf-8")
    assert "async function saveDefaultFallbackModel" in js
    assert "async function loadFallbackModelOptions" in js
    assert "'/api/model-fallbacks/options'" in js
    assert "loadFallbackModelOptions().catch" in js
    assert "option.chat_capable ? '' : ' disabled'" in js
    assert 'data-provider="${option.provider}"' in js
    assert "{ model: select.value, provider }" in js


def test_status_line_shows_provider_not_the_ollama_worker() -> None:
    js = SCRIPT.read_text(encoding="utf-8")
    assert "` via ${fallback.resolved_provider}`" in js
    assert "` @ ${fallback.resolved_base_url}`" in js
    assert "Default fallback: " in js
    assert "fallback.worker?.base_url" not in js


def test_new_handlers_share_scope_with_a_known_working_one() -> None:
    js = SCRIPT.read_text(encoding="utf-8")
    known = next(line for line in js.splitlines() if "async function setLocalOnlyMode" in line)
    indent = known[: len(known) - len(known.lstrip())]
    for name in ("saveDefaultFallbackModel", "loadFallbackModelOptions"):
        line = next((line for line in js.splitlines() if f"async function {name}" in line), "")
        assert line[: len(indent)] == indent and line.startswith(indent), (
            f"{name} is nested differently from setLocalOnlyMode, so the inline "
            "onclick handler would not find it."
        )
