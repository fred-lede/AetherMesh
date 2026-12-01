from __future__ import annotations

import time

from control_plane.worker_registry import WorkerRegistry


def _registry_with_worker() -> WorkerRegistry:
    registry = WorkerRegistry()
    registry.register_node_workers(
        node_id="node-01",
        host="127.0.0.1",
        gpus=[{"id": 0, "name": "RTX 5090", "memory": 32768}],
        workers=[11434],
        model_assignments={"node-01:11434": ["gemma4:26b"]},
    )
    return registry


def test_worker_models_are_pruned_to_models_the_worker_reports() -> None:
    registry = WorkerRegistry()
    registry.register_node_workers(
        node_id="node-01",
        host="127.0.0.1",
        gpus=[{"id": 0, "name": "Tesla P40", "memory": 23040}],
        workers=[11434, 11435],
        model_assignments={
            "node-01:11434": ["gemma4:e4b", "phonon"],
            "node-01:11435": ["gemma4:e4b", "phonon"],
        },
        node_metadata={
            "worker_runtime": {
                "11434": {"available_models": ["gemma4:e4b"]},
                "11435": {"available_models": ["gemma4:e4b", "phonon:latest"]},
            }
        },
    )

    assert registry.get_worker("node-01:11434")["models"] == ["gemma4:e4b"]
    assert registry.get_worker("node-01:11435")["models"] == ["gemma4:e4b", "phonon"]


def test_worker_models_are_kept_when_the_worker_reports_nothing() -> None:
    registry = WorkerRegistry()
    registry.register_node_workers(
        node_id="node-01",
        host="127.0.0.1",
        gpus=[{"id": 0, "name": "Tesla P40", "memory": 23040}],
        workers=[11434],
        model_assignments={"node-01:11434": ["gemma4:e4b"]},
        node_metadata={"worker_runtime": {"11434": {"error": "/api/tags status=500"}}},
    )

    assert registry.get_worker("node-01:11434")["models"] == ["gemma4:e4b"]


def test_available_workers_skips_a_worker_without_the_model() -> None:
    registry = WorkerRegistry()
    registry.register_node_workers(
        node_id="node-01",
        host="127.0.0.1",
        gpus=[{"id": 0, "name": "Tesla P40", "memory": 23040}],
        workers=[11434, 11435],
        model_assignments={
            "node-01:11434": ["gemma4:e4b"],
            "node-01:11435": ["gemma4:e4b"],
        },
        node_metadata={
            "worker_runtime": {
                "11434": {"available_models": ["tev1:0.8b"]},
                "11435": {"available_models": ["gemma4:e4b"]},
            }
        },
    )

    workers = registry.available_workers(model="gemma4:e4b", provider="ollama")

    assert [worker["worker_id"] for worker in workers] == ["node-01:11435"]


def test_release_removes_matching_assignment() -> None:
    registry = _registry_with_worker()

    registry.acquire("node-01:11434", assignment_id="a1")
    registry.acquire("node-01:11434", assignment_id="a2")
    registry.release("node-01:11434", assignment_id="a1")

    worker = registry.get_worker("node-01:11434")
    assert worker is not None
    assert worker["queue_size"] == 1
    assert worker["metadata"]["active_assignments"] == {"a2": worker["metadata"]["active_assignments"]["a2"]}


def test_expired_assignments_are_reclaimed(monkeypatch) -> None:
    registry = _registry_with_worker()
    registry.acquire("node-01:11434", assignment_id="stale")
    monkeypatch.setattr("control_plane.worker_registry.settings.worker_assignment_ttl_s", 1)

    worker = registry._workers["node-01:11434"]
    worker.metadata["active_assignments"]["stale"] = time.time() - 10

    refreshed = registry.get_worker("node-01:11434")

    assert refreshed is not None
    assert refreshed["queue_size"] == 0
    assert "active_assignments" not in refreshed["metadata"]
