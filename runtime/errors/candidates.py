from __future__ import annotations

from typing import Any, Callable

from runtime.orchestration.model_registry_store import get_models


def _binding_candidates(
    entry: dict[str, Any],
    bindings: list[dict[str, Any]] | None,
    exclude_worker: str | None,
    cooldown_lookup: Callable[[str], float | None] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for binding in bindings or []:
        node_id = str(binding.get("node_id") or "")
        port = binding.get("port")
        if not node_id or port is None:
            continue
        worker = f"{node_id}:{port}"
        if exclude_worker and worker == exclude_worker:
            continue
        out.append(
            {
                "model": entry.get("name"),
                "provider": binding.get("provider") or entry.get("provider"),
                "worker": worker,
                "cooldown_remaining_s": cooldown_lookup(worker) if cooldown_lookup else None,
            }
        )
    return out


def alternatives_for(
    model: str,
    *,
    exclude_worker: str | None = None,
    cooldown_lookup: Callable[[str], float | None] | None = None,
) -> list[dict[str, Any]]:
    entries = get_models()
    target = next((entry for entry in entries if entry.get("name") == model), None)
    if target is None:
        return []
    out = _binding_candidates(target, target.get("worker_bindings"), exclude_worker, cooldown_lookup)
    if out:
        return out
    wanted = set(target.get("capabilities") or [])
    if not wanted:
        return []
    for entry in entries:
        if entry.get("name") == model:
            continue
        if not (wanted & set(entry.get("capabilities") or [])):
            continue
        out.extend(_binding_candidates(entry, entry.get("worker_bindings"), exclude_worker, cooldown_lookup))
    return out