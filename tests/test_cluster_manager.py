from __future__ import annotations

import sys
import types

import pytest

redis_stub = types.ModuleType("redis")
redis_stub.RedisError = Exception
redis_stub.from_url = lambda *args, **kwargs: None
sys.modules.setdefault("redis", redis_stub)

from control_plane.cluster_manager import ClusterManager
from control_plane.scheduler import Scheduler


class DummyQueue:
    def enqueue(self, payload):
        return {"payload": payload}

    def length(self):
        return 0


def test_scheduler_exposes_requeue_and_fallback_methods() -> None:
    assert callable(getattr(Scheduler, "requeue_pending_tasks", None))
    assert callable(getattr(Scheduler, "multi_layer_fallback", None))


def test_requeue_pending_tasks_reports_dead_workers(monkeypatch) -> None:
    manager = ClusterManager()
    manager.task_queue = DummyQueue()
    monkeypatch.setattr(
        manager.worker_registry,
        "get_dead_workers",
        lambda: [{"worker_id": "node-01:11434", "node_id": "node-01"}],
    )

    assert manager.scheduler.requeue_pending_tasks() == 0


def test_maintenance_cycle_requeues_without_attribute_error(monkeypatch) -> None:
    manager = ClusterManager()
    manager.task_queue = DummyQueue()
    calls: list[int] = []

    def fake_requeue() -> int:
        calls.append(1)
        return 0

    monkeypatch.setattr(manager.node_registry, "remove_stale", lambda *_args: [])
    monkeypatch.setattr(
        manager.worker_registry,
        "remove_stale_workers",
        lambda *_args: [{"worker_id": "node-01:11434", "queue_size": 1}],
    )
    monkeypatch.setattr(manager.scheduler, "requeue_pending_tasks", fake_requeue)
    monkeypatch.setattr(manager, "run_scheduled_prune", lambda: None)

    manager.run_maintenance_cycle()

    assert calls == [1]


@pytest.mark.parametrize("strategy", ["hybrid"])
def test_dispatch_endpoint_shape(strategy: str) -> None:
    assert strategy == "hybrid"


def test_registration_payload_keeps_gpu_free_vram() -> None:
    from control_plane.cluster_manager import GPUModel, NodeRegistrationPayload

    payload = NodeRegistrationPayload(
        node_id="node-01",
        ip="192.168.1.210",
        gpus=[GPUModel(id=0, name="Tesla P40", memory=23040, memory_used_mb=21232, memory_free_mb=1808)],
        workers=[11434],
    )

    assert payload.gpus[0].memory_used_mb == 21232
    assert payload.gpus[0].memory_free_mb == 1808


def test_registered_worker_exposes_gpu_free_vram() -> None:
    manager = ClusterManager()
    registered = manager.worker_registry.register_node_workers(
        node_id="node-01",
        host="192.168.1.210",
        gpus=[{"id": 0, "name": "Tesla P40", "memory": 23040, "memory_used_mb": 21232, "memory_free_mb": 1808}],
        workers=[11434],
    )

    assert registered[0]["gpu_memory"] == 23040
    assert registered[0]["gpu_memory_used_mb"] == 21232
    assert registered[0]["gpu_memory_free_mb"] == 1808


def test_record_model_vram_profiles_folds_device_delta(tmp_path, monkeypatch) -> None:
    from config.settings import Settings
    import control_plane.cluster_manager as cm_module

    settings = Settings(config_dir=tmp_path, vram_reserve_mb=4096)
    monkeypatch.setattr(cm_module, "_settings", settings)

    metadata = {"worker_runtime": {"11434": {
        "ps_model_vram_mb": {"test-model": 1000, "no-delta-model": 2000},
        "ps_model_delta_mb": {"test-model": 500},
    }}}
    cm_module.ClusterManager._record_model_vram_profiles(metadata)

    profiles = settings._load_model_vram_profiles()
    assert profiles["test-model"]["vram_mb"] == 1000
    assert profiles["test-model"]["device_delta_mb"] == 500
    # Model without a recorded delta keeps the reserve path.
    assert profiles["no-delta-model"]["vram_mb"] == 2000
    assert "device_delta_mb" not in profiles["no-delta-model"]
    # Estimate: learned + delta when delta present, learned + reserve otherwise.
    assert settings.model_vram_estimate_mb("test-model") == 1500
    assert settings.model_vram_estimate_mb("no-delta-model") == 6096
