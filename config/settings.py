from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


_MODEL_VRAM_PROFILE_LOCK = threading.Lock()


def _env_bool(name: str, default: str = "false") -> bool:
    value = os.getenv(name, default).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _env_csv(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default).strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _detect_config_dir() -> Path:
    env_dir = os.getenv("AIIH_CONFIG_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    try:
        file_dir = Path(__file__).resolve().parent
        if (file_dir / "models.yaml").exists():
            return file_dir
    except NameError:
        pass
    cwd_config = Path.cwd() / "config"
    if (cwd_config / "models.yaml").exists():
        return cwd_config
    return Path.cwd()


@dataclass(slots=True)
class Settings:
    host: str = field(default_factory=lambda: os.getenv("AIIH_HOST", "0.0.0.0"))
    router_port: int = field(default_factory=lambda: _env_int("AIIH_ROUTER_PORT", 8001))
    dashboard_port: int = field(default_factory=lambda: _env_int("AIIH_DASHBOARD_PORT", 9001))
    metrics_port: int = field(default_factory=lambda: _env_int("AIIH_METRICS_PORT", 9100))
    control_plane_port: int = field(default_factory=lambda: _env_int("AIIH_CONTROL_PORT", 9200))
    worker_rpc_port: int = field(default_factory=lambda: _env_int("AIIH_WORKER_RPC_PORT", 9300))
    node_agent_port: int = field(default_factory=lambda: _env_int("AIIH_NODE_PORT", 9400))
    control_plane_url: str = field(default_factory=lambda: os.getenv("AIIH_CONTROL_URL", "http://127.0.0.1:9200"))
    router_url: str = field(default_factory=lambda: os.getenv("AIIH_ROUTER_URL", "http://127.0.0.1:8001"))
    anthropic_router_url: str = field(default_factory=lambda: os.getenv("AIIH_ANTHROPIC_URL", "http://127.0.0.1:8002"))
    metrics_url: str = field(default_factory=lambda: os.getenv("AIIH_METRICS_URL", "http://127.0.0.1:9100"))
    redis_url: str = field(default_factory=lambda: os.getenv("AIIH_REDIS_URL", "redis://127.0.0.1:6379/0"))
    request_timeout_s: int = field(default_factory=lambda: _env_int("AIIH_REQUEST_TIMEOUT", 120))
    stream_read_timeout_s: int = field(default_factory=lambda: _env_int("AIIH_STREAM_READ_TIMEOUT", 30))
    ollama_read_timeout_s: int = field(default_factory=lambda: _env_int("AIIH_OLLAMA_READ_TIMEOUT", 600))
    default_max_tokens: int = field(default_factory=lambda: _env_int("AIIH_DEFAULT_MAX_TOKENS", 1024))
    ollama_evict_on_model_switch: bool = field(
        default_factory=lambda: _env_bool("AIIH_OLLAMA_EVICT_ON_MODEL_SWITCH", "true")
    )
    ollama_model_switch_wait_timeout_s: int = field(
        default_factory=lambda: _env_int("AIIH_OLLAMA_MODEL_SWITCH_WAIT_TIMEOUT", 900)
    )
    vram_admission_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_VRAM_ADMISSION_ENABLED", "true"))
    vram_reserve_mb: int = field(default_factory=lambda: _env_int("AIIH_VRAM_RESERVE_MB", 4096))
    queue_timeout_s: int = field(default_factory=lambda: _env_int("AIIH_QUEUE_TIMEOUT", 120))
    heartbeat_interval_s: int = field(default_factory=lambda: _env_int("AIIH_HEARTBEAT_INTERVAL", 15))
    stale_after_s: int = field(default_factory=lambda: _env_int("AIIH_STALE_AFTER", 45))
    max_worker_queue_size: int = field(default_factory=lambda: _env_int("AIIH_MAX_WORKER_QUEUE", 8))
    worker_assignment_ttl_s: int = field(default_factory=lambda: _env_int("AIIH_WORKER_ASSIGNMENT_TTL", 900))
    max_task_retries: int = field(default_factory=lambda: _env_int("AIIH_MAX_TASK_RETRIES", 3))
    worker_degrade_after_errors: int = field(default_factory=lambda: _env_int("AIIH_WORKER_DEGRADE_AFTER_ERRORS", 2))
    worker_degrade_cooldown_s: int = field(default_factory=lambda: _env_int("AIIH_WORKER_DEGRADE_COOLDOWN", 30))
    provider_cooldown_s: int = field(default_factory=lambda: _env_int("AIIH_PROVIDER_COOLDOWN", 180))
    dashboard_refresh_s: int = field(default_factory=lambda: _env_int("AIIH_DASHBOARD_REFRESH", 5))
    dashboard_auth_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_DASHBOARD_AUTH_ENABLED", "false"))
    dashboard_auth_username: str = field(default_factory=lambda: os.getenv("AIIH_DASHBOARD_AUTH_USERNAME", "admin"))
    dashboard_auth_password: str = field(default_factory=lambda: os.getenv("AIIH_DASHBOARD_AUTH_PASSWORD", ""))
    debug_tool_calls: bool = field(default_factory=lambda: _env_bool("AIIH_DEBUG_TOOL_CALLS", "false"))
    debug_responses: bool = field(default_factory=lambda: _env_bool("AIIH_DEBUG_RESPONSES", "false"))
    server_tool_mode: str = field(default_factory=lambda: os.getenv("AIIH_SERVER_TOOL_MODE", "reject").strip().lower())
    web_server_tools_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_WEB_SERVER_TOOLS_ENABLED", "false"))
    web_tools_auto_search: bool = field(default_factory=lambda: _env_bool("AIIH_WEB_TOOLS_AUTO_SEARCH", "false"))
    web_tool_timeout_s: int = field(default_factory=lambda: _env_int("AIIH_WEB_TOOL_TIMEOUT", 15))
    web_search_max_results: int = field(default_factory=lambda: _env_int("AIIH_WEB_SEARCH_MAX_RESULTS", 5))
    task_prune_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_TASK_PRUNE_ENABLED", "true"))
    task_prune_hour: int = field(default_factory=lambda: _env_int("AIIH_TASK_PRUNE_HOUR", 3))
    task_prune_minute: int = field(default_factory=lambda: _env_int("AIIH_TASK_PRUNE_MINUTE", 30))
    task_retention_hours: int = field(default_factory=lambda: _env_int("AIIH_TASK_RETENTION_HOURS", 72))
    task_prune_statuses: list[str] = field(
        default_factory=lambda: _env_csv("AIIH_TASK_PRUNE_STATUSES", "completed,failed")
    )
    # Rate limiting (per IP)
    rate_limit_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_RATE_LIMIT_ENABLED", "true"))
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("AIIH_RATE_LIMIT_PER_MINUTE", 60))
    rate_limit_burst: int = field(default_factory=lambda: _env_int("AIIH_RATE_LIMIT_BURST", 10))
    ssl_certfile: str = field(default_factory=lambda: os.getenv("AIIH_SSL_CERTFILE", "").strip())
    ssl_keyfile: str = field(default_factory=lambda: os.getenv("AIIH_SSL_KEYFILE", "").strip())
    local_worker_ports: list[int] = field(default_factory=lambda: [11434, 11435, 11436, 11437])
    config_dir: Path = field(default_factory=_detect_config_dir)
    responses_max_turns: int = field(default_factory=lambda: _env_int("AIIH_RESPONSES_MAX_TURNS", 16))
    codex_context_window: int = field(default_factory=lambda: _env_int("AIIH_CODEX_CONTEXT_WINDOW", 65536))
    codex_model_allowlist: list[str] = field(default_factory=lambda: _env_csv("AIIH_CODEX_MODEL_ALLOWLIST", ""))
    sandbox_profiles: dict[str, Any] = field(default_factory=dict)
    upload_dir: Path = field(
        default_factory=lambda: Path(os.getenv("AIIH_UPLOAD_DIR", "/tmp/aethermesh/uploads"))
    )
    rag_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_RAG_ENABLED", "false"))
    rag_auto_inject: bool = field(default_factory=lambda: _env_bool("AIIH_RAG_AUTO_INJECT", "false"))
    rag_embedding_model: str = field(
        default_factory=lambda: os.getenv("AIIH_RAG_EMBEDDING_MODEL", "nomic-embed-text-v2-moe:latest")
    )
    session_summary_model: str = field(
        default_factory=lambda: os.getenv("AIIH_SESSION_SUMMARY_MODEL", "gpt-4o-mini")
    )
    session_summarize_threshold: int = field(default_factory=lambda: _env_int("AIIH_SESSION_SUMMARIZE_THRESHOLD", 40))
    otel_endpoint: str = field(default_factory=lambda: os.getenv("AIIH_OTEL_ENDPOINT", ""))
    otel_export_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_OTEL_EXPORT_ENABLED", "false"))
    traces_url: str = field(default_factory=lambda: os.getenv("AIIH_TRACES_URL", "http://127.0.0.1:8001"))
    max_upload_size_mb: int = field(default_factory=lambda: _env_int("AIIH_MAX_UPLOAD_SIZE_MB", 50))
    mineru_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_MINERU_ENABLED", "false"))
    mineru_python: str = field(default_factory=lambda: os.getenv("AIIH_MINERU_PYTHON", "").strip())
    mineru_timeout_s: int = field(default_factory=lambda: _env_int("AIIH_MINERU_TIMEOUT", 900))
    mineru_backend: str = field(
        default_factory=lambda: os.getenv("AIIH_MINERU_BACKEND", "pipeline").strip() or "pipeline"
    )
    mineru_method: str = field(
        default_factory=lambda: os.getenv("AIIH_MINERU_METHOD", "auto").strip() or "auto"
    )
    allowed_upload_mime_types: list[str] = field(
        default_factory=lambda: _env_csv("AIIH_ALLOWED_UPLOAD_MIME_TYPES",
            ",".join([
                "application/pdf",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                "text/plain",
                "text/markdown",
            ])
        )
    )
    tesseract_langs: str = field(default_factory=lambda: os.getenv("AIIH_TESSERACT_LANGS", "eng"))
    file_cleanup_ttl_seconds: int = field(default_factory=lambda: _env_int("AIIH_FILE_CLEANUP_TTL", 600))
    ocr_concurrency: int = field(default_factory=lambda: _env_int("AIIH_OCR_CONCURRENCY", 2))
    tts_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_TTS_ENABLED", "false"))
    tts_model_name: str = field(
        default_factory=lambda: os.getenv("AIIH_TTS_MODEL",
                                          "tts_models/multilingual/multi-dataset/xtts_v2")
    )
    tts_device: str = field(default_factory=lambda: os.getenv("AIIH_TTS_DEVICE", "cuda:0"))
    tts_voices_dir: str = field(default_factory=lambda: os.getenv("AIIH_TTS_VOICES_DIR", "data/voices"))
    tts_models_dir: str | None = field(default_factory=lambda: os.getenv("AIIH_TTS_MODELS_DIR"))
    tts_dtype: str = field(default_factory=lambda: os.getenv("AIIH_TTS_DTYPE", "fp32").strip().lower())
    tts_max_ref_seconds: float = field(default_factory=lambda: float(os.getenv("AIIH_TTS_MAX_REF_SECONDS", "10")))
    asr_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_ASR_ENABLED", "false"))
    asr_model: str = field(default_factory=lambda: os.getenv("AIIH_ASR_MODEL", "large-v3"))
    asr_device: str = field(default_factory=lambda: os.getenv("AIIH_ASR_DEVICE", "cuda"))
    asr_device_index: int = field(default_factory=lambda: int(os.getenv("AIIH_ASR_DEVICE_INDEX", "0")))
    asr_compute_type: str = field(default_factory=lambda: os.getenv("AIIH_ASR_COMPUTE_TYPE", "float16"))
    asr_models_dir: str | None = field(default_factory=lambda: os.getenv("AIIH_ASR_MODELS_DIR"))
    asr_provider: str = field(default_factory=lambda: os.getenv("AIIH_ASR_PROVIDER", "faster_whisper").strip().lower())
    image_gen_enabled: bool = field(default_factory=lambda: _env_bool("AIIH_IMAGE_GEN_ENABLED", "false"))
    image_gen_default_model: str = field(
        default_factory=lambda: os.getenv("AIIH_IMAGE_GEN_DEFAULT_MODEL", "x/z-image-turbo:fp8")
    )
    image_gen_default_worker: str = field(
        default_factory=lambda: os.getenv("AIIH_IMAGE_GEN_DEFAULT_WORKER", "http://192.168.1.100:11434")
    )
    rerank_default_base_url: str = field(
        default_factory=lambda: os.getenv("AIIH_RERANK_BASE_URL", "http://127.0.0.1:11436")
    )

    @property
    def tls_enabled(self) -> bool:
        return bool(self.ssl_certfile and self.ssl_keyfile)

    @property
    def api_scheme(self) -> str:
        return "https" if self.tls_enabled else "http"

    def config_path(self, filename: str) -> Path:
        return self.config_dir / filename

    def load_yaml(self, filename: str) -> dict[str, Any]:
        path = self.config_path(filename)
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    def load_custom_providers(self) -> dict[str, Any]:
        path = self.config_path("custom_providers.json")
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return data

    def model_registry(self) -> dict[str, Any]:
        return self.load_yaml("models.yaml")

    def provider_fallbacks_for(self, model_name: str) -> list[str]:
        name = str(model_name or "").strip()
        if not name:
            return []
        seen: list[str] = []
        for model in self.model_registry().get("models", []):
            if str(model.get("name", "")).strip() != name:
                continue
            for fb in model.get("provider_fallbacks") or []:
                fb_str = str(fb).strip()
                if fb_str and fb_str not in seen:
                    seen.append(fb_str)
        return seen

    def model_vram_estimate_mb(self, model_name: str) -> int:
        for model in self.model_registry().get("models", []):
            if model.get("name") == model_name:
                try:
                    configured = int(model.get("estimated_vram_mb", 0))
                    if configured > 0:
                        return configured
                except (TypeError, ValueError):
                    pass
                break
        profiles = self._load_model_vram_profiles()
        entry = profiles.get(model_name, {})
        learned_mb = 0
        try:
            learned_mb = max(0, int(entry.get("vram_mb", 0)))
        except (AttributeError, TypeError, ValueError):
            learned_mb = 0
        if learned_mb <= 0:
            return 0
        delta_mb = 0
        try:
            delta_mb = int(entry.get("device_delta_mb", 0))
        except (TypeError, ValueError):
            delta_mb = 0
        # Learned profiles come from Ollama /api/ps size_vram, which under-reports
        # the real resident footprint of CUDA workers. Add the device delta (when
        # the node agent supplied one) on top of the learned value; a profile
        # without a delta keeps the configured reserve so admission stays safe
        # even if Ollama is under-reporting.
        if delta_mb > 0:
            return learned_mb + delta_mb
        return learned_mb + max(0, self.vram_reserve_mb)

    def record_model_vram_profiles(self, profiles: dict[str, int | dict[str, Any]]) -> None:
        """Record observed per-model VRAM usage.

        Values are either a plain MB number (Ollama ``size_vram``) or a dict
        carrying ``vram_mb`` plus an optional ``device_delta_mb`` — the gap
        between what Ollama reports and what the worker actually occupies
        (CUDA workers are reported low). Dict entries replace plain ones;
        plain entries do not clobber a recorded device delta.
        """
        normalized: dict[str, dict[str, Any]] = {}
        now = int(time.time())
        for name, value in profiles.items():
            if isinstance(value, dict):
                vram_mb = value.get("vram_mb")
                delta_mb = value.get("device_delta_mb")
                try:
                    vram_mb = int(vram_mb)
                    delta_mb = int(delta_mb)
                except (TypeError, ValueError):
                    continue
                if str(name).strip() and vram_mb > 0:
                    entry = {"vram_mb": vram_mb, "device_delta_mb": max(0, delta_mb), "updated_at": now}
                    normalized[str(name)] = entry
            else:
                try:
                    parsed_vram_mb = int(value)
                except (TypeError, ValueError):
                    continue
                if not (str(name).strip() and parsed_vram_mb > 0):
                    continue
                # Preserve a previously recorded device delta when only a plain
                # observation arrives.
                existing = self._load_model_vram_profiles().get(str(name), {})
                delta_mb = 0
                try:
                    delta_mb = int(existing.get("device_delta_mb", 0))
                except (TypeError, ValueError):
                    delta_mb = 0
                entry = {"vram_mb": parsed_vram_mb}
                if delta_mb > 0:
                    entry["device_delta_mb"] = delta_mb
                entry["updated_at"] = now
                normalized[str(name)] = entry
        if not normalized:
            return
        path = self.config_path("model_vram_profiles.json")
        with _MODEL_VRAM_PROFILE_LOCK:
            current = self._load_model_vram_profiles()
            changed = False
            for name, entry in normalized.items():
                if current.get(name) != entry:
                    current[name] = entry
                    changed = True
            if not changed:
                return
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"models": current}, indent=2, sort_keys=True), encoding="utf-8")
            temporary.replace(path)

    def _load_model_vram_profiles(self) -> dict[str, dict[str, Any]]:
        path = self.config_path("model_vram_profiles.json")
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        profiles = data.get("models", {}) if isinstance(data, dict) else {}
        return profiles if isinstance(profiles, dict) else {}

    def routing_rules_config(self) -> dict[str, Any]:
        return self.load_yaml("routing_rules.yaml")

    def model_aliases(self) -> dict[str, str]:
        config = self.routing_rules_config().get("model_aliases", {})
        if not isinstance(config, dict):
            return {}

        entries = config.get("entries")
        if isinstance(entries, dict):
            aliases = {str(alias): str(target) for alias, target in entries.items()}
            prefix = str(config.get("alias_prefix", "") or "").strip().strip("/")
            if prefix:
                aliases.update({f"{prefix}/{alias}": target for alias, target in list(aliases.items())})
            return aliases

        reserved_keys = {"alias_prefix", "entries"}
        return {str(alias): str(target) for alias, target in config.items() if alias not in reserved_keys}

    def model_alias_entries(self) -> dict[str, str]:
        config = self.routing_rules_config().get("model_aliases", {})
        if not isinstance(config, dict):
            return {}
        entries = config.get("entries")
        if isinstance(entries, dict):
            return {str(alias): str(target) for alias, target in entries.items()}
        reserved_keys = {"alias_prefix", "entries"}
        return {str(alias): str(target) for alias, target in config.items() if alias not in reserved_keys}

    def model_alias_prefix(self) -> str:
        config = self.routing_rules_config().get("model_aliases", {})
        if not isinstance(config, dict):
            return ""
        return str(config.get("alias_prefix", "") or "").strip().strip("/")

    def strip_model_route_prefix(self, model: str) -> str:
        clean_model = str(model or "")
        prefixes = ["anthropic/", "nvidia_nim/", "ollama_cloud/", "ollama/", "openai/", "gemini/", "xtts/"]
        alias_prefix = self.model_alias_prefix()
        if alias_prefix:
            prefixes.append(f"{alias_prefix}/")
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if clean_model.startswith(prefix):
                    clean_model = clean_model[len(prefix):]
                    changed = True
                    break
        return clean_model

    def resolve_model_alias(self, model: str) -> str:
        aliases = self.model_aliases()
        if not aliases:
            return self.strip_model_route_prefix(model)

        raw_model = str(model or "")
        clean_model = self.strip_model_route_prefix(raw_model)
        for candidate in (raw_model, clean_model):
            target = aliases.get(candidate)
            if target:
                return target
        return clean_model

    def ollama_fallback_model(self) -> str:
        from_env = os.getenv("AIIH_OLLAMA_FALLBACK_MODEL", "").strip()
        if from_env:
            return from_env
        fallback = self.routing_rules_config().get("fallback", {})
        if isinstance(fallback, dict):
            return str(fallback.get("ollama_default_model", "") or "").strip()
        return ""

    def ollama_fallback_base_url(self) -> str:
        from_env = os.getenv("AIIH_OLLAMA_FALLBACK_BASE_URL", "").strip()
        if from_env:
            return from_env.rstrip("/")
        fallback = self.routing_rules_config().get("fallback", {})
        if isinstance(fallback, dict):
            return str(fallback.get("ollama_base_url", "") or "").strip().rstrip("/")
        return ""

    def default_fallback_model(self) -> str:
        fallback = self.routing_rules_config().get("fallback", {})
        if isinstance(fallback, dict):
            configured = str(fallback.get("default_model", "") or "").strip()
            if configured:
                return configured
        return self.ollama_fallback_model()

    def default_fallback_provider(self) -> str:
        fallback = self.routing_rules_config().get("fallback", {})
        if isinstance(fallback, dict):
            return str(fallback.get("default_provider", "") or "").strip()
        return ""

    _FALLBACK_KEY_RE = re.compile(r"^(\s*)(default_model|default_provider):(.*)$")

    @staticmethod
    def _yaml_scalar(value: str) -> str:
        text = str(value)
        if not text:
            return '""'
        needs_quote = (
            text.strip() != text
            or ": " in text
            or " #" in text
            or text[0] in "-?:[]{}#,`&*!|>'\"%@%"
            or text.lower() in {"true", "false", "yes", "no", "null", "on", "off"}
        )
        if needs_quote:
            escaped = text.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'
        return text

    @staticmethod
    def _fallback_block_start(lines: list[str]) -> int | None:
        for index, line in enumerate(lines):
            if line.rstrip() == "fallback:":
                return index
        return None

    @staticmethod
    def _fallback_block_end(lines: list[str], start: int) -> int:
        index = start + 1
        while index < len(lines):
            stripped = lines[index].strip()
            if stripped and not lines[index][:1].isspace() and not stripped.startswith("#"):
                break
            index += 1
        return index

    def save_default_fallback_model(self, model: str, provider: str = "") -> None:
        name = str(model or "").strip()
        hint = str(provider or "").strip()
        if not name:
            raise ValueError("default fallback model is required")
        path = self.config_path("routing_rules.yaml")
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        start = self._fallback_block_start(lines)
        if start is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines.append("fallback:")
            lines.append(f"  default_model: {self._yaml_scalar(name)}")
            if hint:
                lines.append(f"  default_provider: {self._yaml_scalar(hint)}")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return

        end = self._fallback_block_end(lines, start)
        updated: dict[str, str] = {"default_model": name}
        if hint:
            updated["default_provider"] = hint
        written: set[str] = set()
        rebuilt: list[str] = []
        for index, line in enumerate(lines):
            if index < start or index >= end:
                rebuilt.append(line)
                continue
            match = self._FALLBACK_KEY_RE.match(line)
            key = match.group(2) if match else ""
            if key in updated:
                rebuilt.append(f"{match.group(1)}{key}: {self._yaml_scalar(updated[key])}")
                written.add(key)
            elif key == "default_provider":
                continue
            else:
                rebuilt.append(line)
        insertion = start + 1
        for key in ("default_model", "default_provider"):
            if key in updated and key not in written:
                rebuilt.insert(insertion, f"  {key}: {self._yaml_scalar(updated[key])}")
                insertion += 1
        path.write_text("\n".join(rebuilt) + "\n", encoding="utf-8")

    def cluster_config(self) -> dict[str, Any]:
        return self.load_yaml("cluster.yaml")

    def node_hosts(self) -> dict[str, str]:
        configured = self.cluster_config().get("node_hosts", {})
        if not isinstance(configured, dict):
            return {}
        return {str(node_id): str(host) for node_id, host in configured.items() if str(host).strip()}

    def worker_base_url(self, binding: dict[str, Any]) -> str | None:
        explicit_base_url = str(binding.get("base_url", "") or "").strip().rstrip("/")
        if explicit_base_url:
            return explicit_base_url

        port = binding.get("port")
        if port is None:
            return None

        host = str(binding.get("host") or binding.get("ip") or "").strip()
        node_id = str(binding.get("node_id", "") or "").strip()
        if not host and node_id:
            host = self.node_hosts().get(node_id, "")
        if not host and node_id:
            host = node_id if self._looks_like_host(node_id) else "127.0.0.1"
        if not host:
            host = "127.0.0.1"
        return f"http://{host}:{int(port)}"

    def _looks_like_host(self, value: str) -> bool:
        lowered = value.lower()
        if lowered in {"localhost", "127.0.0.1", "::1"}:
            return True
        return "." in value or ":" in value

    def local_node_id(self) -> str:
        from_env = os.getenv("AIIH_NODE_ID", "").strip()
        if from_env:
            return from_env
        configured = self.cluster_config().get("local_node_id")
        return str(configured or "node-local")

    def local_node_ip(self) -> str | None:
        configured = os.getenv("AIIH_NODE_IP", "").strip()
        return configured or None

    def local_rerank_workers(self) -> list[dict[str, Any]]:
        """``local_workers`` entries on this machine that run a rerank server."""
        entries = [
            worker
            for worker in self.cluster_config().get("local_workers", []) or []
            if isinstance(worker, dict) and str(worker.get("role", "")).strip().lower() == "rerank"
        ]
        if entries:
            return entries
        return [{"port": int(str(self.rerank_default_base_url).rsplit(":", 1)[-1]), "gpu_id": 0}]

    def rerank_pool_from_env(self) -> list[str]:
        """Endpoints from ``AIIH_RERANK_POOL``, in the given priority order."""
        endpoints: list[str] = []
        for item in os.getenv("AIIH_RERANK_POOL", "").split(","):
            url = item.strip().rstrip("/")
            if url and url not in endpoints:
                endpoints.append(url)
        return endpoints

    def rerank_pool(self) -> list[str]:
        """Ordered rerank endpoints, first entry is preferred.

        ``AIIH_RERANK_POOL`` (comma separated) wins outright. Otherwise the
        ``rerank`` model's ``worker_bindings`` are resolved, with the local node
        mapped to the loopback default because every rerank server binds to its
        own machine (``AIIH_RERANK_HOST`` defaults to ``127.0.0.1``).
        """
        endpoints = self.rerank_pool_from_env()
        if endpoints:
            return endpoints

        local_node = self.local_node_id()
        for entry in self.model_registry().get("models", []) or []:
            if not isinstance(entry, dict):
                continue
            if "rerank" not in set(entry.get("capabilities", []) or []):
                continue
            for binding in entry.get("worker_bindings", []) or []:
                node_id = str(binding.get("node_id", "") or "").strip()
                if node_id and node_id == local_node:
                    url = self.rerank_default_base_url
                else:
                    url = self.worker_base_url(binding)
                if url and url not in endpoints:
                    endpoints.append(url)

        return endpoints or [self.rerank_default_base_url]

    def cloud_credentials_for(self, provider: str) -> list[dict[str, Any]]:
        """Return list of credential dicts for *provider* from ``config/credentials.json``.

        Returns an empty list if the file or provider section is missing,
        allowing the caller to fall back to single-key env-var configuration.
        """
        credentials_file = self.config_path("credentials.json")
        if not credentials_file.exists():
            return []
        try:
            data = json.loads(credentials_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, dict):
            return []
        entries = data.get(provider, [])
        if not isinstance(entries, list):
            return []
        return [e for e in entries if isinstance(e, dict) and e.get("api_key")]

    def save_cloud_credentials(self, provider: str, credentials: list[dict[str, Any]]) -> None:
        """Persist credential list for *provider* to ``config/credentials.json``."""
        path = self.config_path("credentials.json")
        existing: dict[str, list[dict[str, Any]]] = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
            if not isinstance(existing, dict):
                existing = {}
        existing[provider] = credentials
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def save_custom_providers(self, data: dict[str, Any]) -> None:
        path = self.config_path("custom_providers.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def load_web_search_config(self) -> dict[str, Any]:
        path = self.config_path("web_search.json")
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_web_search_config(self, data: dict[str, Any]) -> None:
        path = self.config_path("web_search.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def load_asr_config(self) -> dict[str, Any]:
        path = self.config_path("asr_config.json")
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_asr_config(self, data: dict[str, Any]) -> None:
        path = self.config_path("asr_config.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def sandbox_manager(self) -> Any:
        from runtime.security.sandbox.manager import SandboxManager
        from runtime.security.sandbox.profile import SandboxProfile, builtin_profiles

        profiles = builtin_profiles()
        for tool_name, overrides in self.sandbox_profiles.items():
            if not isinstance(overrides, dict):
                continue
            if tool_name in profiles:
                existing = profiles[tool_name]
                profiles[tool_name] = SandboxProfile(
                    enabled=overrides.get("enabled", existing.enabled),
                    sandbox_type=overrides.get("sandbox_type", existing.sandbox_type),
                    allow_network=overrides.get("allow_network", existing.allow_network),
                    max_cpu_time_sec=overrides.get("max_cpu_time_sec", existing.max_cpu_time_sec),
                    max_memory_bytes=overrides.get("max_memory_bytes", existing.max_memory_bytes),
                    allowed_paths=overrides.get("allowed_paths", existing.allowed_paths),
                    allowed_domains=overrides.get("allowed_domains", existing.allowed_domains),
                    timeout_sec=overrides.get("timeout_sec", existing.timeout_sec),
                )
            else:
                profiles[tool_name] = SandboxProfile(
                    enabled=overrides.get("enabled", True),
                    sandbox_type=overrides.get("sandbox_type", "process"),
                    allow_network=overrides.get("allow_network", False),
                    max_cpu_time_sec=overrides.get("max_cpu_time_sec", 30.0),
                    max_memory_bytes=overrides.get("max_memory_bytes", 524288000),
                    allowed_paths=overrides.get("allowed_paths", None),
                    allowed_domains=overrides.get("allowed_domains", None),
                    timeout_sec=overrides.get("timeout_sec", 30),
                )

        return SandboxManager(profiles=profiles)


settings = Settings()
