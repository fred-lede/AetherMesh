from __future__ import annotations

from unittest.mock import MagicMock

import node.node_agent as node_agent_module
from node.node_agent import NodeAgent


def _ps_response() -> MagicMock:
    response = MagicMock(ok=True, status_code=200)
    response.json.return_value = {
        "models": [{"name": "gemma4:e4b", "size_vram": 512 * 1024 * 1024, "details": {"processor": "CPU"}}]
    }
    return response


def test_discover_worker_runtime_reports_the_models_the_worker_serves(monkeypatch) -> None:
    ps = _ps_response()
    tags = MagicMock(ok=True, status_code=200)
    tags.json.return_value = {"models": [{"name": "phonon:latest"}, {"name": "gemma4:e4b"}]}

    def fake_get(url: str, timeout: float | None = None):
        return tags if url.endswith("/api/tags") else ps

    monkeypatch.setattr(node_agent_module.requests, "get", fake_get)

    runtime = NodeAgent().discover_worker_runtime([11434])

    assert runtime["11434"]["available_models"] == ["gemma4:e4b", "phonon:latest"]
    assert runtime["11434"]["ps_models"] == ["gemma4:e4b"]


def test_discover_worker_runtime_keeps_ps_telemetry_when_tags_probe_fails(monkeypatch) -> None:
    ps = _ps_response()

    def fake_get(url: str, timeout: float | None = None):
        if url.endswith("/api/tags"):
            raise node_agent_module.requests.ConnectionError("refused")
        return ps

    monkeypatch.setattr(node_agent_module.requests, "get", fake_get)

    runtime = NodeAgent().discover_worker_runtime([11434])

    assert runtime["11434"]["available_models"] == []
    assert runtime["11434"]["ps_models"] == ["gemma4:e4b"]
    assert runtime["11434"]["error"] is None
