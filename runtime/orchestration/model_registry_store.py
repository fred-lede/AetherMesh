from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml

from config.settings import settings
from providers.registry import CAPABILITY_ALIASES, CANONICAL_CAPABILITIES

logger = logging.getLogger("runtime.orchestration.model_registry_store")

_TOP_LEVEL_KEY = "models"
_cache: list[dict[str, Any]] | None = None
_cache_mtime: float = -1.0


def models_path() -> Path:
    return settings.config_path("models.yaml")


def models_mtime() -> float:
    try:
        return models_path().stat().st_mtime
    except OSError:
        return -1.0


def duplicate_key(entry: dict[str, Any]) -> str:
    """Case-insensitive uniqueness key for registry entries.

    Two entries are distinct only when (name, provider) differ.  The same
    model name on different providers/computers is allowed; the same name
    on the same provider is a duplicate.
    """
    return f"{str(entry.get('name', '')).strip().casefold()}::{str(entry.get('provider', '')).strip().casefold()}"


def load_models() -> list[dict[str, Any]]:
    path = models_path()
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        doc = yaml.safe_load(handle) or {}
    if not isinstance(doc, dict):
        logger.warning("models.yaml is not a mapping; ignoring")
        return []
    models = doc.get(_TOP_LEVEL_KEY) or []
    if not isinstance(models, list):
        return []
    return [m for m in models if isinstance(m, dict) and str(m.get("name", "")).strip()]


def get_models() -> list[dict[str, Any]]:
    global _cache, _cache_mtime
    current = models_mtime()
    if _cache is not None and current == _cache_mtime:
        return _cache
    _cache = load_models()
    _cache_mtime = current
    return _cache


def save_models(models: list[dict[str, Any]]) -> None:
    path = models_path()
    existing: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if isinstance(loaded, dict):
            existing = loaded
    existing[_TOP_LEVEL_KEY] = list(models)
    text = yaml.safe_dump(existing, allow_unicode=True, sort_keys=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    bak = path.with_suffix(path.suffix + ".bak")
    tmp.write_text(text, encoding="utf-8")
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            if path.exists():
                os.replace(path, bak)
            os.replace(tmp, path)
            reload_models()
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.1 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def reload_models() -> None:
    global _cache, _cache_mtime
    _cache = None
    _cache_mtime = -1.0
    get_models()


LOCAL_PROVIDERS: set[str] = {"ollama", "xtts", "llama-server", "oMLX", "LM-Studio"}
CLOUD_PROVIDERS: set[str] = {"openai", "gemini", "nvidia_nim", "ollama_cloud"}
_NAME_RE = re.compile(r"^[A-Za-z0-9._:/+-]+$")


def cloud_providers() -> set[str]:
    providers = set(CLOUD_PROVIDERS)
    try:
        providers |= set(settings.load_custom_providers().keys())
    except Exception:
        pass
    return providers


def cluster_nodes() -> set[str] | None:
    try:
        cluster = settings.load_yaml("cluster.yaml") or {}
        nodes = {str(n) for n in (cluster.get("node_hosts") or {}).keys()}
        return nodes or None
    except Exception:
        return None


def is_local_model(entry: dict[str, Any]) -> bool:
    return str(entry.get("provider", "")).strip() not in cloud_providers()


def _canonical_capability(value: str) -> str:
    key = str(value).strip().lower()
    parsed = CAPABILITY_ALIASES.get(key)
    if parsed is not None:
        return parsed.value
    return key


def normalize_model(entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": str(entry.get("name", "")).strip(),
        "provider": str(entry.get("provider", "")).strip(),
    }
    if entry.get("worker_bindings") is not None:
        out["worker_bindings"] = [
            {"node_id": str(b.get("node_id", "")).strip(), "port": int(b.get("port", 0))}
            if isinstance(b, dict) else {"node_id": str(b).strip(), "port": 0}
            for b in (entry.get("worker_bindings") or [])
        ]
    else:
        out["worker_ports"] = list(entry.get("worker_ports") or [])
    caps = sorted({_canonical_capability(c) for c in (entry.get("capabilities") or [])})
    out["capabilities"] = caps
    vram = entry.get("estimated_vram_mb")
    out["estimated_vram_mb"] = int(vram) if vram is not None else None
    ctx = entry.get("context_length")
    out["context_length"] = int(ctx) if ctx is not None else None
    mot = entry.get("max_output_tokens")
    out["max_output_tokens"] = int(mot) if mot is not None else None
    pfb = entry.get("provider_fallbacks")
    if pfb is not None:
        out["provider_fallbacks"] = [str(p).strip() for p in pfb if str(p).strip()]
    return out


def validate_model(
    entry: dict[str, Any],
    existing: set[str] | None = None,
    allowed_nodes: set[str] | None = None,
    *,
    existing_names: set[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    name = str(entry.get("name", "")).strip()
    if not name:
        errors.append("name is required")
    elif not _NAME_RE.match(name):
        errors.append(f"invalid name: {name!r}")

    provider = str(entry.get("provider", "")).strip()
    if not provider:
        errors.append("provider is required")
    elif provider not in LOCAL_PROVIDERS and provider not in cloud_providers():
        errors.append(f"unknown provider: {provider!r}")

    if existing is not None:
        dup_key = duplicate_key(entry)
        if dup_key in existing:
            errors.append(f"duplicate model: {name!r} on provider {provider!r}")
    elif existing_names is not None:
        if name.casefold() in {n.casefold() for n in existing_names}:
            errors.append(f"duplicate name: {name!r}")

    bindings = entry.get("worker_bindings")
    if is_local_model(entry):
        if not bindings:
            errors.append("worker_bindings is required for local models")
        else:
            for binding in bindings:
                if not isinstance(binding, dict):
                    errors.append(f"invalid worker_binding: {binding!r}")
                    continue
                node_id = str(binding.get("node_id", "")).strip()
                if not node_id:
                    errors.append("worker_binding node_id is required")
                elif allowed_nodes and node_id not in allowed_nodes:
                    errors.append(f"unknown node_id: {node_id!r}")
                port = binding.get("port")
                try:
                    port_int = int(port)
                except (TypeError, ValueError):
                    errors.append(f"invalid port: {port!r}")
                    continue
                if not 1 <= port_int <= 65535:
                    errors.append(f"port out of range: {port_int}")

    caps = entry.get("capabilities") or []
    for cap in caps:
        if _canonical_capability(cap) not in CANONICAL_CAPABILITIES:
            errors.append(f"unknown capability: {cap!r}")

    ctx = entry.get("context_length")
    if ctx is not None:
        try:
            if int(ctx) <= 0:
                errors.append("context_length must be a positive integer")
        except (TypeError, ValueError):
            errors.append(f"invalid context_length: {ctx!r}")

    mot = entry.get("max_output_tokens")
    if mot is not None:
        try:
            if int(mot) <= 0:
                errors.append("max_output_tokens must be a positive integer")
        except (TypeError, ValueError):
            errors.append(f"invalid max_output_tokens: {mot!r}")

    pfb = entry.get("provider_fallbacks")
    if pfb is not None:
        if not isinstance(pfb, list):
            errors.append("provider_fallbacks must be a list of provider names")
        else:
            for p in pfb:
                if not str(p).strip():
                    errors.append(f"provider_fallbacks contains empty entry: {p!r}")

    if errors:
        return entry, errors
    return normalize_model(entry), []
