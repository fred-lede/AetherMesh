from __future__ import annotations

from runtime.errors import candidates
from runtime.errors.delist_cache import DelistCache, should_remember_delist


def test_alternatives_exclude_the_failed_worker(monkeypatch):
    monkeypatch.setattr(
        candidates,
        "get_models",
        lambda: [
            {
                "name": "m",
                "worker_bindings": [
                    {"node_id": "n1", "port": 11434},
                    {"node_id": "n1", "port": 11435},
                ],
            }
        ],
    )
    out = candidates.alternatives_for("m", exclude_worker="n1:11434")
    assert [a["worker"] for a in out] == ["n1:11435"]


def test_alternatives_are_empty_when_no_model_matches(monkeypatch):
    monkeypatch.setattr(candidates, "get_models", lambda: [])
    assert candidates.alternatives_for("m") == []


def test_alternatives_fall_back_to_same_capability_models(monkeypatch):
    monkeypatch.setattr(
        candidates,
        "get_models",
        lambda: [
            {"name": "m", "capabilities": ["chat"], "worker_bindings": []},
            {
                "name": "n",
                "capabilities": ["chat", "vision"],
                "worker_bindings": [{"node_id": "n2", "port": 11434}],
            },
        ],
    )
    out = candidates.alternatives_for("m", exclude_worker="n1:11434")
    assert [(a["model"], a["worker"]) for a in out] == [("n", "n2:11434")]


def test_delist_cache_degrades_when_redis_is_down():
    cache = DelistCache(redis_url="redis://127.0.0.1:1/0")
    cache.remember("m", "p")
    assert cache.is_delisted("m", "p") is False


def test_temporarily_unloaded_model_is_not_permanently_delisted():
    assert should_remember_delist(model_in_tags=True, upstream_status=404) is False
    assert should_remember_delist(model_in_tags=False, upstream_status=404) is True