from __future__ import annotations

"""Codex CLI/desktop model catalog.

Codex reads ``model_catalog_url`` and decodes the body as ``{"models": [...]}``
with strict rules: unique non-empty slugs and a non-empty instruction template per
model. ``/v1/models`` keeps the OpenAI list envelope, so this adapter builds the
Codex shape from the same registry plus live cluster availability.
"""

import json
import logging
from typing import Any, Callable, Iterable

import requests

from config.settings import settings
from runtime.orchestration.provider_router import credential_pool_status

logger = logging.getLogger("router.codex_catalog")

REGISTRY_TIMEOUT_S = 3.0
NON_CHAT_CAPABILITIES = frozenset({"embeddings", "tts", "rerank", "image_gen"})
REASONING_LEVELS = (
    {"effort": "low", "description": "Fast responses with lighter reasoning"},
    {"effort": "medium", "description": "Balances speed and reasoning depth for everyday tasks"},
    {"effort": "high", "description": "Greater reasoning depth for complex problems"},
)

CODEX_INSTRUCTIONS_TEMPLATE = """You are a coding agent running on the user's machine through AetherMesh.

# Working style
- Keep working until the request is fully resolved. Do not stop to ask about details you can
  determine yourself; read the file, run the command, or search the repository instead.
- Ask only when a choice is genuinely blocked on the user and the cost of guessing is high.
- Prefer small, verifiable steps. After changing code, run the narrowest check that proves the
  change works before moving on.
- Use the tools you have. Shell and file tools are expected; do not describe work you could do
  with them, do it.
- When a command fails, read the error and adjust. Do not repeat an identical failing command.

# Repository etiquette
- Follow the conventions of the surrounding code: naming, formatting, comment density, and
  existing helper functions.
- Do not reformat, rename, or delete code that the request did not touch.
- Keep changes scoped to the request. If you notice an unrelated problem, mention it at the end
  rather than fixing it silently.

# Environment
- AetherMesh routes your model across the user's local and cloud workers. Tool output, not the
  model, is the source of truth about the machine.
- Long-running work is normal here; prefer steady progress over a single large answer."""


def _cluster_workers() -> list[dict[str, Any]]:
    try:
        response = requests.get(f"{settings.control_plane_url}/cluster/workers", timeout=REGISTRY_TIMEOUT_S)
        if not response.ok:
            return []
        payload = response.json()
    except (requests.RequestException, ValueError):
        logger.warning("codex catalog: cluster workers unavailable", exc_info=True)
        return []
    workers = payload.get("workers", []) if isinstance(payload, dict) else []
    return [worker for worker in workers if isinstance(worker, dict)]


def _configured_providers() -> set[str]:
    """Providers with a usable credential: custom providers or credentials.json entries."""
    names = set(settings.load_custom_providers().keys())
    path = settings.config_path("credentials.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if isinstance(data, dict):
        for provider, entries in data.items():
            if isinstance(entries, list) and any(isinstance(e, dict) and e.get("api_key") for e in entries):
                names.add(str(provider))
    return names


def _cooling_providers() -> set[str]:
    """Providers whose every credential is currently in cooldown."""
    try:
        status = credential_pool_status()
    except Exception:
        logger.warning("codex catalog: credential pool status unavailable", exc_info=True)
        return set()
    cooling: set[str] = set()
    for provider, credentials in status.items():
        if credentials and all(entry.get("on_cooldown") for entry in credentials if isinstance(entry, dict)):
            cooling.add(str(provider))
    return cooling


def _is_chat_model(capabilities: list[str]) -> bool:
    return not (set(capabilities) & NON_CHAT_CAPABILITIES)


def _worker_takes(worker: dict[str, Any], name: str) -> bool:
    if str(worker.get("status", "")) == "dead":
        return False
    if str(worker.get("provider", "ollama")) != "ollama":
        return False
    return any(_same_model(str(claimed), name) for claimed in worker.get("models", []) or [])


def _same_model(claimed: str, name: str) -> bool:
    claimed = claimed.strip()
    name = name.strip()
    return claimed == name or claimed.split(":", 1)[0] == name or name.split(":", 1)[0] == claimed


def _fits_worker(worker: dict[str, Any], name: str) -> bool:
    free = worker.get("gpu_memory_free_mb")
    if free is None:
        return True
    try:
        required = int(settings.model_vram_estimate_mb(name))
    except (TypeError, ValueError):
        return True
    return int(free) >= required


def _input_modalities(capabilities: list[str]) -> list[str]:
    modalities = ["text"]
    if "vision" in capabilities:
        modalities.append("image")
    if "audio" in capabilities:
        modalities.append("audio")
    return modalities


def _display_name(model_id: str, name: str) -> str:
    provider, _, model = model_id.rpartition("/")
    label = model or name
    if ":" in label:
        head, _, tail = label.partition(":")
        label = f"{head} {tail}"
    return f"{provider} {label}" if provider else label


def _codex_entry(model_id: str, metadata: dict[str, Any], *, context_cap: int, priority: int) -> dict[str, Any]:
    name = str(metadata.get("name") or model_id)
    provider = str(metadata.get("provider") or metadata.get("owned_by") or "ollama")
    capabilities = [str(cap) for cap in metadata.get("capabilities", []) or []]
    declared = metadata.get("context_length") or metadata.get("context_window")
    try:
        context = int(declared)
    except (TypeError, ValueError):
        context = context_cap
    window = min(context, context_cap)
    thinking = "thinking" in capabilities
    return {
        "slug": model_id,
        "display_name": _display_name(model_id, name),
        "description": f"{name} on {provider}; {context} token context",
        "supported_reasoning_levels": list(REASONING_LEVELS) if thinking else [],
        "default_reasoning_level": "medium" if thinking else None,
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": True,
        "priority": priority,
        "availability_nux": None,
        "upgrade": None,
        "model_messages": {"instructions_template": CODEX_INSTRUCTIONS_TEMPLATE},
        "input_modalities": _input_modalities(capabilities),
        "context_window": window,
        "max_context_window": max(window, context),
        "effective_context_window_percent": 95,
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "supports_search_tool": False,
        "supports_image_detail_original": False,
        "supports_experimental_context": False,
        "supports_reasoning_effort_updates": False,
        "support_verbosity": False,
        "default_verbosity": None,
        "default_reasoning_summary": "none",
        "additional_speed_tiers": [],
        "service_tiers": [],
        "experimental_supported_tools": [],
        "include_apps_usage_instructions": False,
        "include_plugin_usage_instructions": False,
        "include_skills_usage_instructions": False,
        "use_responses_lite": False,
        "web_search_tool_type": "text",
        "apply_patch_tool_type": "freeform",
        "node_repl_auto_review_required": False,
        "node_repl_disabled": False,
    }


def build_codex_catalog(
    models: Iterable[dict[str, Any]],
    *,
    workers: list[dict[str, Any]] | None = None,
    configured_providers: Iterable[str] | None = None,
    cooling_providers: Iterable[str] | None = None,
    context_cap: int | None = None,
    allowlist: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Advertise only models AetherMesh can serve right now, in Codex's catalog shape.

    Availability follows the path a Codex request actually takes (``/v1/responses``): ollama
    models need a live worker with room for them, cloud models need a credential that is not
    cooling. The routing engine's provider switches only gate the Anthropic/agent path, so they
    must not hide an entry that would still answer.
    """
    cap = int(context_cap or settings.codex_context_window)
    workers = _cluster_workers() if workers is None else workers
    configured = set(configured_providers) if configured_providers is not None else _configured_providers()
    cooling = set(cooling_providers) if cooling_providers is not None else _cooling_providers()

    entries: list[dict[str, Any]] = []
    for model in models:
        metadata = model.get("metadata") or {}
        model_id = str(model.get("id", ""))
        if not model_id.strip():
            continue
        capabilities = [str(item) for item in metadata.get("capabilities", []) or []]
        name = str(metadata.get("name") or model_id)
        provider = str(metadata.get("provider") or model.get("owned_by") or "ollama")
        if not _is_chat_model(capabilities):
            continue
        if provider == "ollama":
            if not any(_worker_takes(worker, name) and _fits_worker(worker, name) for worker in workers):
                continue
        elif provider not in configured or provider in cooling:
            continue
        entries.append(_codex_entry(model_id, metadata, context_cap=cap, priority=len(entries) + 1))

    entries.sort(key=lambda entry: -int(entry["context_window"]))
    allowed = [str(item).strip() for item in (allowlist if allowlist is not None else settings.codex_model_allowlist) if str(item).strip()]
    if allowed:
        ranks = {slug.lower(): rank for rank, slug in enumerate(allowed)}
        entries = [entry for entry in entries if entry["slug"].lower() in ranks]
        entries.sort(key=lambda entry: ranks[entry["slug"].lower()])
    for priority, entry in enumerate(entries, start=1):
        entry["priority"] = priority
    return entries


def create_codex_models_route(service: Any) -> Callable[..., dict[str, Any]]:
    def handler(client_version: str = "") -> dict[str, Any]:
        catalog = build_codex_catalog(service.list_models().get("data", []))
        logger.info("codex catalog served %d model(s) for client_version=%s", len(catalog), client_version or "-")
        return {"models": catalog}

    return handler
