from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote as url_quote, urlparse

from dotenv import load_dotenv
import requests
import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Body, Query
from sqlalchemy.orm import Session as SASession
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi import APIRouter

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
from jinja2 import Environment, FileSystemLoader, Template

from config.settings import settings
from providers.http_client import get_session
from providers.rerank_adapter import RerankAdapter
from metrics.request_metrics import request_metrics
from runtime.orchestration.provider_router import canonical_provider_name, credential_pool_status, reload_credential_pools, custom_provider_status, reload_custom_providers
from runtime.orchestration import model_references, model_registry_store
from runtime.orchestration.routing_engine import routing_engine
from runtime.multi_agent import coordinator
from runtime.gpu_os import gpu_manager, model_scheduler
from runtime.security import rate_limiter, input_validator, SessionLocal
from runtime.security.database import get_db, init_db
from runtime.security.models import ApiKey, User
from runtime.security.auth.password import hash_password
from runtime.security.auth.jwt import create_access_token
from runtime.observability import metrics_collector, graph_event_bus

ROUTER_BASE_URL = os.environ.get("AIIH_ROUTER_URL") or "http://127.0.0.1:8001"

LOGGER = logging.getLogger("aiih.dashboard")

BASE_DIR = Path(__file__).resolve().parent

_TEMPLATES_DIR = str(BASE_DIR / "templates")
_ENV = Environment(loader=FileSystemLoader(_TEMPLATES_DIR))
_ENV.cache = None

_compiled_templates: dict[str, Template] = {}
for _tpl_name in ("index.html", "login.html", "task_detail.html", "change_password.html", "profile.html", "admin_users.html", "admin_api_keys.html", "admin_audio.html"):
    _source, _filename, _uptodate = _ENV.loader.get_source(_ENV, _tpl_name)
    _compiled_templates[_tpl_name] = _ENV.from_string(_source)


class _Templates:
    """Pre-compiled template renderer that bypasses Jinja2 3.1.5 _load_template
    bug where get_template() passes globals dict as the first positional arg."""

    def TemplateResponse(
        self,
        name: str,
        context: dict[str, Any],
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        media_type: str | None = None,
    ) -> HTMLResponse:
        template = _compiled_templates.get(name)
        if template is None:
            template = _compiled_templates.get("index.html")
        content = template.render(**context)
        return HTMLResponse(content, status_code=status_code, headers=headers, media_type=media_type)


templates = _Templates()
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="AetherMesh Dashboard", version="4.0.0")


@app.on_event("startup")
def _on_startup() -> None:
    try:
        init_db()
        from runtime.security.auth.admin_bootstrap import bootstrap_admin

        bootstrap_admin()
    except Exception as exc:
        LOGGER.warning("DB init failed (dashboard will still start): %s", exc)
LOGGER.info("Dashboard starting — auth=%s, refresh=%ss", settings.dashboard_auth_enabled, settings.dashboard_refresh_s)
api = APIRouter(prefix="/api")

AUTH_EXEMPT_PATHS = {"/health", "/api/health", "/favicon.ico", "/login", "/change-password"}
AUTH_EXEMPT_PREFIXES = ("/static/",)
DASHBOARD_SESSION_COOKIE = "aiih_dashboard_session"
_dashboard_session_token: str = secrets.token_urlsafe(32)
_sessions: dict[str, dict] = {}


def _rotate_session_token(user_info: dict | None = None) -> str:
    global _dashboard_session_token
    _dashboard_session_token = secrets.token_urlsafe(32)
    if user_info:
        _sessions[_dashboard_session_token] = user_info
    return _dashboard_session_token


def _session_user_role(request: Request) -> str | None:
    token = request.cookies.get(DASHBOARD_SESSION_COOKIE, "")
    info = _sessions.get(token)
    return info.get("role") if info else None


def _session_user_name(request: Request) -> str:
    token = request.cookies.get(DASHBOARD_SESSION_COOKIE, "")
    info = _sessions.get(token)
    if info:
        return info.get("display_name", info.get("email", info.get("role", "admin")))
    username = _basic_auth_username(request)
    return username or "admin"


def _current_user(request: Request) -> User | None:
    token = request.cookies.get(DASHBOARD_SESSION_COOKIE, "")
    info = _sessions.get(token)
    if not info or "id" not in info:
        return None
    db = SessionLocal()
    try:
        return db.query(User).filter(User.id == info["id"]).first()
    finally:
        db.close()


def _unauthorized_response() -> Response:
    return Response(
        content="Dashboard authentication required.",
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="AetherMesh Dashboard"'},
    )


def _auth_credentials_configured() -> bool:
    if settings.dashboard_auth_username and settings.dashboard_auth_password:
        return True
    try:
        db = SessionLocal()
        has_users = db.query(User).first() is not None
        db.close()
        return has_users
    except Exception:
        return False


def _basic_auth_valid(request: Request) -> bool:
    return _basic_auth_username(request) is not None


def _basic_auth_username(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    scheme, _, encoded = auth.partition(" ")
    if scheme.lower() != "basic" or not encoded:
        return None

    import base64
    import binascii

    try:
        decoded = base64.b64decode(encoded).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return None

    username, separator, password = decoded.partition(":")
    if not separator:
        return None

    if _auth_credentials_configured():
        username_ok = secrets.compare_digest(username, settings.dashboard_auth_username)
        password_ok = secrets.compare_digest(password, settings.dashboard_auth_password)
        if username_ok and password_ok:
            return username

    try:
        from runtime.security.auth.password import verify_password
        db = SessionLocal()
        user = db.query(User).filter(User.email == username.strip().lower(), User.is_active == True).first()
        db.close()
        if user and verify_password(password, user.password_hash):
            return username
    except Exception:
        pass

    return None


def _session_auth_valid(request: Request) -> bool:
    session = request.cookies.get(DASHBOARD_SESSION_COOKIE, "")
    return bool(session) and session in _sessions


def _wants_html(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    return "text/html" in accept or "*/*" in accept


def _dashboard_actor(request: Request) -> str:
    if settings.dashboard_auth_enabled:
        basic_username = _basic_auth_username(request)
        if basic_username:
            return basic_username
        if _session_auth_valid(request):
            info = _sessions.get(request.cookies.get(DASHBOARD_SESSION_COOKIE, ""), {})
            return info.get("display_name", "dashboard-user")
    return "local-dashboard"


def _require_admin(request: Request) -> None:
    role = _session_user_role(request)
    if role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")


@app.middleware("http")
async def dashboard_basic_auth(request: Request, call_next):
    path = request.url.path
    if (
        not settings.dashboard_auth_enabled
        or path in AUTH_EXEMPT_PATHS
        or any(path.startswith(prefix) for prefix in AUTH_EXEMPT_PREFIXES)
    ):
        return await call_next(request)

    if not _auth_credentials_configured():
        return Response(
            content="Dashboard authentication is enabled but credentials are not configured.",
            status_code=503,
        )

    if _session_auth_valid(request) or _basic_auth_valid(request):
        return await call_next(request)

    if request.url.path.startswith("/api/"):
        return JSONResponse(
            status_code=401,
            content={"detail": "Session expired, please login again"},
        )

    if request.method == "GET" and _wants_html(request):
        return RedirectResponse(url="/login", status_code=303)

    return RedirectResponse(url="/login", status_code=303)


def _api_key_auth_status() -> dict[str, Any]:
    try:
        db = SessionLocal()
        try:
            count = db.query(ApiKey).filter(ApiKey.is_active == True).count()
            return {"enabled": count > 0, "key_count": count}
        finally:
            db.close()
    except Exception:
        return {"enabled": False, "key_count": 0}


def _web_search_providers() -> list[dict[str, Any]]:
    try:
        from runtime.tools.web_search import web_search_manager
        return [
            {
                "name": p.name,
                "configured": bool(getattr(p, "configured", False)),
            }
            for p in web_search_manager.providers
        ]
    except Exception:
        LOGGER.warning("web_search_providers: failed to list providers", exc_info=True)
        return []


def _check_cloud_provider(name: str, base_url_env: str, api_key_env: str, default_base: str) -> dict[str, Any]:
    """Check health of a cloud provider by calling its /models or /api/tags endpoint."""
    base_url = os.getenv(base_url_env, default_base).rstrip("/")
    api_key = os.getenv(api_key_env, "")
    if not api_key:
        return {"name": name, "ok": False, "status": "not_configured", "message": f"{api_key_env} is not set"}

    headers = {"Authorization": f"Bearer {api_key}"}
    params = {}
    is_gemini = name == "gemini"
    if is_gemini:
        headers.pop("Authorization", None)
        params["key"] = api_key

    endpoints_to_try = ["/models", "/api/tags"]

    for endpoint in endpoints_to_try:
        try:
            response = requests.get(f"{base_url}{endpoint}", headers=headers, params=params, timeout=2)
            if response.ok:
                data = response.json()
                model_count = 0
                if isinstance(data, dict):
                    if "data" in data:
                        model_count = len(data["data"])
                    elif "models" in data:
                        model_count = len(data["models"])
                elif isinstance(data, list):
                    model_count = len(data)
                return {
                    "name": name,
                    "ok": True,
                    "status": "healthy",
                    "base_url": base_url,
                    "model_count": model_count,
                    "latency_ms": int(response.elapsed.total_seconds() * 1000),
                }
        except requests.RequestException:
            continue

    return {
        "name": name,
        "ok": False,
        "status": "unreachable",
        "base_url": base_url,
        "message": f"Failed to connect to {base_url}",
    }


def _check_cloud_providers() -> list[dict[str, Any]]:
    """Check health of all configured cloud providers in parallel."""
    configs: list[tuple[str, str, str, str]] = []

    if os.getenv("NVIDIA_NIM_API_KEY"):
        configs.append(("nvidia_nim", "NVIDIA_NIM_API_BASE", "NVIDIA_NIM_API_KEY", "https://integrate.api.nvidia.com/v1"))
    if os.getenv("OLLAMA_CLOUD_API_KEY"):
        configs.append(("ollama_cloud", "OLLAMA_CLOUD_API_BASE", "OLLAMA_CLOUD_API_KEY", "https://ollama.com"))
    if os.getenv("OPENAI_API_KEY"):
        configs.append(("openai", "OPENAI_API_BASE", "OPENAI_API_KEY", "https://api.openai.com/v1"))
    if os.getenv("GEMINI_API_KEY"):
        configs.append(("gemini", "GEMINI_API_BASE", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta"))

    if not configs:
        return []

    providers: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(configs)) as executor:
        futures = {executor.submit(_check_cloud_provider, *cfg): cfg[0] for cfg in configs}
        for future in as_completed(futures):
            try:
                providers.append(future.result())
            except Exception:
                name = futures[future]
                LOGGER.warning("cloud_probe failed for %s", name, exc_info=True)
                providers.append({"name": name, "ok": False, "status": "error", "message": "Probe failed"})

    return providers


def _probe_local_ollama() -> dict[str, Any]:
    base_url = settings.ollama_fallback_base_url() or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    base_url = base_url.rstrip("/")
    try:
        response = get_session().get(f"{base_url}/api/tags", timeout=2)
    except requests.RequestException as exc:
        return {
            "name": "ollama",
            "ok": False,
            "status": "unreachable",
            "base_url": base_url,
            "message": str(exc),
        }

    if not response.ok:
        return {
            "name": "ollama",
            "ok": False,
            "status": "unhealthy",
            "base_url": base_url,
            "message": f"Ollama returned HTTP {response.status_code}",
        }

    data = response.json()
    models = data.get("models", []) if isinstance(data, dict) else []
    return {
        "name": "ollama",
        "ok": True,
        "status": "healthy",
        "base_url": base_url,
        "model_count": len(models),
        "latency_ms": int(response.elapsed.total_seconds() * 1000),
    }


_LOCAL_AUX_PROVIDERS = {"image_gen", "xtts", "asr"}


def _probe_rerank() -> dict[str, Any]:
    base_url = settings.rerank_default_base_url.rstrip("/")
    for endpoint in ("/health", "/v1/models"):
        try:
            response = get_session().get(f"{base_url}{endpoint}", timeout=2)
            if response.ok:
                return {
                    "name": "rerank",
                    "ok": True,
                    "status": "healthy",
                    "base_url": base_url,
                    "latency_ms": int(response.elapsed.total_seconds() * 1000),
                }
        except requests.RequestException:
            continue
    return {
        "name": "rerank",
        "ok": False,
        "status": "unreachable",
        "base_url": base_url,
        "message": f"Rerank server not reachable at {base_url}",
    }


def _probe_provider(provider: str) -> dict[str, Any]:
    provider = provider.lower()
    if provider == "ollama":
        return _probe_local_ollama()
    from runtime.orchestration.provider_router import is_custom_provider
    if is_custom_provider(provider):
        return _probe_custom_provider(provider)
    if provider == "rerank":
        return _probe_rerank()
    if provider in _LOCAL_AUX_PROVIDERS:
        return {
            "name": provider,
            "ok": False,
            "status": "no_http_probe",
            "message": (
                f"'{provider}' is a local service without an HTTP health endpoint; "
                "start it from the launcher and check logs / service status."
            ),
        }
    cloud_configs = {
        "nvidia_nim": (
            "NVIDIA_NIM_API_BASE",
            "NVIDIA_NIM_API_KEY",
            "https://integrate.api.nvidia.com/v1",
        ),
        "ollama_cloud": ("OLLAMA_CLOUD_API_BASE", "OLLAMA_CLOUD_API_KEY", "https://ollama.com"),
        "openai": ("OPENAI_API_BASE", "OPENAI_API_KEY", "https://api.openai.com/v1"),
        "gemini": ("GEMINI_API_BASE", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta"),
    }
    if provider not in cloud_configs:
        raise HTTPException(status_code=404, detail=f"Unknown provider: {provider}")
    base_url_env, api_key_env, default_base = cloud_configs[provider]
    return _check_cloud_provider(provider, base_url_env, api_key_env, default_base)


def _probe_custom_provider(name: str) -> dict[str, Any]:
    data = settings.load_custom_providers()
    cfg = data.get(name)
    if not isinstance(cfg, dict):
        for key, value in data.items():
            if isinstance(value, dict) and key.lower() == name.lower():
                cfg = value
                name = key
                break
    if not isinstance(cfg, dict):
        return {"name": name, "ok": False, "status": "not_found", "message": f"Provider '{name}' not found"}
    base_url = str(cfg.get("base_url", "")).rstrip("/")
    api_key = str(cfg.get("api_key", "")).strip()
    if not api_key:
        return {"name": name, "ok": False, "status": "not_configured", "message": "No API key"}
    headers = {"Authorization": f"Bearer {api_key}"}
    endpoints_to_try = ["/models", "/api/tags"]
    for endpoint in endpoints_to_try:
        try:
            response = get_session().get(f"{base_url}{endpoint}", headers=headers, timeout=2)
            if response.ok:
                data_json = response.json()
                model_count = 0
                if isinstance(data_json, dict):
                    if "data" in data_json:
                        model_count = len(data_json["data"])
                    elif "models" in data_json:
                        model_count = len(data_json["models"])
                elif isinstance(data_json, list):
                    model_count = len(data_json)
                return {
                    "name": name,
                    "ok": True,
                    "status": "healthy",
                    "base_url": base_url,
                    "model_count": model_count,
                    "latency_ms": int(response.elapsed.total_seconds() * 1000),
                }
        except requests.RequestException:
            continue
    return {
        "name": name,
        "ok": False,
        "status": "unreachable",
        "base_url": base_url,
        "message": f"Failed to connect to {base_url}",
    }


def _fetch_json(path: str) -> Any:
    try:
        response = get_session().get(f"{settings.control_plane_url}{path}", timeout=5)
    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail=f"Control plane unavailable: {exc}") from exc
    if not response.ok:
        raise HTTPException(status_code=response.status_code, detail=response.text)
    return response.json()


def _fetch_overview_json(path: str, fallback: dict[str, Any], errors: list[dict[str, str]]) -> dict[str, Any]:
    try:
        data = _fetch_json(path)
        return data if isinstance(data, dict) else fallback
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        errors.append({"path": path, "status": str(exc.status_code), "message": detail})
    except Exception as exc:
        errors.append({"path": path, "status": "error", "message": str(exc)})
    return fallback


def _fetch_router_metrics(endpoint: str) -> dict[str, Any]:
    """Fetch metrics directly from the Anthropic router process."""
    try:
        response = get_session().get(f"{settings.anthropic_router_url}{endpoint}", timeout=5)
        if response.ok:
            return response.json()
    except requests.RequestException:
        LOGGER.debug("router_metrics unavailable: %s", endpoint, exc_info=True)
    return {}


@api.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str):
    try:
        response = requests.post(f"{settings.control_plane_url}/cluster/tasks/{task_id}/cancel", timeout=5)
        return response.json()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api.post("/workers/{worker_id}/restart")
async def restart_worker(worker_id: str):
    try:
        response = requests.post(f"{settings.control_plane_url}/cluster/workers/{worker_id}/restart", timeout=5)
        return response.json()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _enrich_models(models: list[dict[str, Any]], workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    worker_ids = {str(worker.get("worker_id", "")) for worker in workers}
    workers_by_port: dict[int, list[str]] = {}
    # Map who is resident where
    resident_map: dict[str, list[str]] = {}
    
    for worker in workers:
        worker_id = str(worker.get("worker_id", ""))
        port = worker.get("port")
        if port is None or not worker_id:
            continue
        workers_by_port.setdefault(int(port), []).append(worker_id)
        
        # Track resident models
        metadata = worker.get("metadata", {})
        ps_models = metadata.get("ps_models", [])
        if isinstance(ps_models, list):
            for m_name in ps_models:
                resident_map.setdefault(m_name, []).append(worker_id)

    enriched: list[dict[str, Any]] = []
    for model in models:
        model_name = model.get("name", "") # Registry uses 'name' or 'model'
        if not model_name:
            # Fallback to checking both common keys
            model_name = model.get("model", "")

        configured: list[str] = []
        for binding in model.get("worker_bindings", []):
            node_id = str(binding.get("node_id", "")).strip()
            port = binding.get("port")
            if not node_id or port is None:
                continue
            configured.append(f"{node_id}:{int(port)}")

        if not configured:
            for port in model.get("worker_ports", []):
                configured.extend(sorted(workers_by_port.get(int(port), [])))

        configured = sorted(set(configured))
        online = [worker_id for worker_id in configured if worker_id in worker_ids]
        resident = resident_map.get(model_name, [])

        row = dict(model)
        row["workers_configured"] = configured
        row["workers_online"] = online
        row["workers_resident"] = resident
        row["workers_configured_count"] = len(configured)
        row["workers_online_count"] = len(online)
        row["workers_resident_count"] = len(resident)
        row["provider_fallbacks"] = settings.provider_fallbacks_for(model_name) if model_name else []
        enriched.append(row)
    return enriched


def _get_gpu_tier(gpu_name: str) -> str:
    name = gpu_name.lower()
    if "5090" in name: return "S"
    if "4070 ti super" in name: return "A"
    if "p40" in name: return "B"
    return "C"

def _rerank_worker_records(workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        worker
        for worker in workers
        if str(worker.get("provider", "")).lower() == "llama-server"
        or str((worker.get("metadata") or {}).get("kind", "")).lower() == "rerank"
    ]


def _rerank_pool_status(workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Live health + cooldown state of every rerank endpoint, in pool priority order."""
    local_node = settings.local_node_id()

    worker_index: dict[tuple[str, int], dict[str, Any]] = {}
    registry_endpoints: list[str] = []
    for worker in sorted(
        _rerank_worker_records(workers),
        key=lambda item: (str(item.get("node_id", "")) != local_node, -int(item.get("gpu_memory") or 0)),
    ):
        parsed = urlparse(str(worker.get("base_url", "")))
        port = parsed.port
        if not port:
            continue
        endpoint = (
            f"http://127.0.0.1:{int(port)}"
            if str(worker.get("node_id", "")) == local_node
            else str(worker.get("base_url", "")).strip().rstrip("/")
        )
        if endpoint and endpoint not in registry_endpoints:
            registry_endpoints.append(endpoint)
        host = (parsed.hostname or "").strip().lower()
        if host:
            worker_index[(host, int(port))] = worker
            if str(worker.get("node_id", "")) == local_node:
                worker_index[("127.0.0.1", int(port))] = worker

    endpoints: list[str] = []
    for endpoint in settings.rerank_pool_from_env() + registry_endpoints + settings.rerank_pool():
        if endpoint and endpoint not in endpoints:
            endpoints.append(endpoint)

    router_entries = _router_rerank_pool()
    if router_entries:
        return _enrich_pool_entries(router_entries, worker_index)

    try:
        entries = RerankAdapter(endpoints=endpoints or None).pool_status()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("rerank pool status unavailable: %s", exc)
        return []

    return _enrich_pool_entries(entries, worker_index)


def _endpoint_port(base_url: str) -> str:
    port = urlparse(str(base_url or "")).port
    return str(port) if port else ""


def _router_rerank_pool() -> list[dict[str, Any]]:
    """Router-process pool state: cooldowns and last-used are only real there."""
    try:
        response = get_session().get(
            f"{ROUTER_BASE_URL}/api/rerank/pool",
            headers={"x-api-key": _router_api_key()},
            timeout=5,
        )
        if response.ok:
            payload = response.json() or {}
            entries = payload.get("endpoints")
            if isinstance(entries, list):
                return [entry for entry in entries if isinstance(entry, dict)]
    except (requests.RequestException, ValueError):
        LOGGER.debug("router rerank pool unavailable", exc_info=True)
    return []


def _router_model_fallbacks(limit: int = 25) -> dict[str, Any]:
    """Substitution events live only in the router process that served the request."""
    empty = {"substitutions": 0, "pairs": []}
    events: list[dict[str, Any]] = []
    pairs: dict[tuple[str, str], int] = {}
    substitutions = 0
    for base_url in {ROUTER_BASE_URL, settings.anthropic_router_url}:
        try:
            response = get_session().get(
                f"{base_url}/api/model-fallbacks",
                params={"limit": limit},
                headers={"x-api-key": _router_api_key()},
                timeout=5,
            )
            if not response.ok:
                continue
            payload = response.json() or {}
        except (requests.RequestException, ValueError):
            LOGGER.debug("router model fallbacks unavailable (%s)", base_url, exc_info=True)
            continue
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        substitutions += int(summary.get("substitutions", 0) or 0)
        for pair in summary.get("pairs") or []:
            if not isinstance(pair, dict):
                continue
            key = (str(pair.get("requested_model", "")), str(pair.get("served_model", "")))
            pairs[key] = pairs.get(key, 0) + int(pair.get("count", 0) or 0)
        raw_events = payload.get("events")
        if isinstance(raw_events, list):
            for entry in raw_events:
                if isinstance(entry, dict):
                    events.append({**entry, "router": base_url})
    events.sort(key=lambda entry: float(entry.get("timestamp", 0.0) or 0.0), reverse=True)
    merged_pairs = [
        {"requested_model": requested, "served_model": served, "count": count}
        for (requested, served), count in sorted(pairs.items(), key=lambda item: item[1], reverse=True)
    ]
    if not events and not merged_pairs:
        return {"summary": empty, "events": []}
    return {
        "summary": {"substitutions": substitutions, "pairs": merged_pairs},
        "events": events[:limit],
    }


def _enrich_pool_entries(entries: list[dict[str, Any]], worker_index: dict[tuple[str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for priority, entry in enumerate(entries):
        parsed = urlparse(str(entry.get("base_url", "")))
        port = parsed.port
        worker = worker_index.get((str(parsed.hostname or "").lower(), int(port))) if port else None
        metadata = (worker or {}).get("metadata") or {}
        enriched.append(
            {
                **entry,
                "priority": priority,
                "node_id": str((worker or {}).get("node_id", "") or ""),
                "gpu_name": str((worker or {}).get("gpu_name", "") or ""),
                "engine": str(metadata.get("engine") or "llama-server"),
            }
        )
    return enriched


def _enrich_cluster_nodes(
    nodes: list[dict[str, Any]],
    rerank_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pool_by_node: dict[str, list[dict[str, Any]]] = {}
    for entry in rerank_pool:
        node_id = str(entry.get("node_id", "") or "")
        if node_id:
            pool_by_node.setdefault(node_id, []).append(entry)

    enriched: list[dict[str, Any]] = []
    for node in nodes:
        row = dict(node)
        node_id = str(node.get("node_id", "") or "")
        entries = pool_by_node.get(node_id, [])
        discovered = [item for item in (node.get("metadata") or {}).get("rerank_workers", []) if isinstance(item, dict)]
        engines = {str(entry.get("engine") or "") for entry in entries if entry.get("engine")}
        engines |= {str(item.get("engine") or "") for item in discovered if item.get("engine")}
        ports = [_endpoint_port(entry.get("base_url", "")) for entry in entries]
        ports += [str(item.get("port", "")) for item in discovered if item.get("port")]
        seen: list[str] = []
        for port in ports:
            if port and port not in seen:
                seen.append(port)
        if entries:
            rerank = {
                "healthy": any(entry.get("ok") for entry in entries),
                "endpoints": seen,
                "engines": sorted(engines),
            }
        else:
            rerank = {
                "healthy": any(bool(item.get("healthy")) for item in discovered),
                "endpoints": seen,
                "engines": sorted(engines),
            }
        asr = (node.get("metadata") or {}).get("asr_worker") or {}
        enriched.append(
            {
                **row,
                "rerank": rerank,
                "asr": {
                    "healthy": bool(asr.get("healthy")),
                    "engine": str(asr.get("engine") or "") or None,
                    "model": str(asr.get("model") or "") or None,
                    "loaded": asr.get("loaded") if isinstance(asr.get("loaded"), bool) else None,
                },
            }
        )
    return enriched


def _build_alerts(
    *,
    nodes: list[dict[str, Any]],
    workers: list[dict[str, Any]],
    metrics: dict[str, Any],
    rerank_pool: list[dict[str, Any]] | None = None,
    model_fallbacks: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    queue_length = int(metrics.get("queue_length", 0))
    vision_stats = metrics.get("vision_error_rate_5m", {}).get("model", {})
    vision_error_rate = float(vision_stats.get("error_rate", 0.0))
    vision_requests = int(vision_stats.get("requests", 0))

    if not workers:
        alerts.append({"level": "critical", "message": "No workers registered in cluster."})

    dead_workers = [w for w in workers if str(w.get("status", "")).lower() == "dead"]
    if dead_workers:
        alerts.append(
            {
                "level": "critical",
                "message": f"{len(dead_workers)} worker(s) marked dead.",
            }
        )

    degraded_workers = [
        w for w in workers if str(w.get("status", "")).lower() in {"degraded", "stale"}
    ]
    if degraded_workers:
        alerts.append(
            {
                "level": "warning",
                "message": f"{len(degraded_workers)} worker(s) degraded/stale.",
            }
        )

    unhealthy_nodes = [n for n in nodes if str(n.get("status", "")).lower() != "healthy"]
    if unhealthy_nodes:
        alerts.append(
            {
                "level": "warning",
                "message": f"{len(unhealthy_nodes)} node(s) not healthy.",
            }
        )

    if queue_length >= settings.max_worker_queue_size:
        alerts.append(
            {
                "level": "warning",
                "message": (
                    f"Queue length {queue_length} reached worker queue limit "
                    f"{settings.max_worker_queue_size}."
                ),
            }
        )

    if vision_requests >= 3 and vision_error_rate >= 0.20:
        alerts.append(
            {
                "level": "warning",
                "message": (
                    f"Vision error rate 5m is {vision_error_rate * 100:.1f}% "
                    f"({vision_stats.get('errors', 0)}/{vision_requests})."
                ),
            }
        )

    if rerank_pool:
        healthy_endpoints = [entry for entry in rerank_pool if entry.get("ok")]
        if not healthy_endpoints:
            alerts.append(
                {
                    "level": "critical",
                    "message": f"All {len(rerank_pool)} rerank endpoint(s) are down.",
                }
            )
        else:
            down_endpoints = [entry for entry in rerank_pool if not entry.get("ok")]
            if down_endpoints:
                alerts.append(
                    {
                        "level": "warning",
                        "message": (
                            f"{len(down_endpoints)} rerank endpoint(s) unavailable "
                            f"({', '.join(str(entry.get('base_url', '')) for entry in down_endpoints)})."
                        ),
                    }
                )
            cooling = [entry for entry in rerank_pool if entry.get("in_cooldown")]
            if cooling:
                alerts.append(
                    {
                        "level": "warning",
                        "message": f"{len(cooling)} rerank endpoint(s) cooling down after failures.",
                    }
                )

    if model_fallbacks:
        summary = model_fallbacks.get("summary") or {}
        pairs = summary.get("pairs") or []
        substitutions = int(summary.get("substitutions") or 0)
        if substitutions and pairs:
            top = pairs[0]
            alerts.append(
                {
                    "level": "warning",
                    "message": (
                        f"{substitutions} recent request(s) were served by a substitute model; "
                        f"most frequent: {top.get('requested_model')} -> {top.get('served_model')} "
                        f"({top.get('count')} time(s))."
                    ),
                }
            )

    if not alerts:
        alerts.append({"level": "ok", "message": "No active alerts."})
    return alerts


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "dashboard"}


@api.get("/health")
def api_health() -> dict[str, Any]:
    """
    Detailed health check for monitoring systems.
    Returns status suitable for Prometheus /healthz or Kubernetes liveness probes.
    """
    status = "healthy"
    checks: dict[str, Any] = {}

    # Check control plane connectivity
    try:
        cp = _fetch_json("/cluster/metrics")
        checks["control_plane"] = {"ok": True, "workers": len(cp.get("workers", []))}
    except Exception as e:
        status = "degraded"
        LOGGER.warning("health check: control_plane unavailable: %s", e)
        checks["control_plane"] = {"ok": False, "error": str(e)}

    # Check nodes and workers
    try:
        nodes = _fetch_json("/cluster/nodes")
        workers = _fetch_json("/cluster/workers")
        healthy_workers = [w for w in workers.get("workers", []) if w.get("status") == "healthy"]
        checks["cluster"] = {
            "ok": True,
            "nodes": len(nodes.get("nodes", [])),
            "workers_total": len(workers.get("workers", [])),
            "workers_healthy": len(healthy_workers),
        }
    except Exception as e:
        status = "degraded"
        LOGGER.warning("health check: cluster unavailable: %s", e)
        checks["cluster"] = {"ok": False, "error": str(e)}

    # Check queue
    try:
        tasks = _fetch_json("/cluster/tasks")
        queue_length = len(tasks.get("tasks", []))
        queued = [t for t in tasks.get("tasks", []) if t.get("status") in {"pending", "queued"}]
        checks["queue"] = {
            "ok": True,
            "total": queue_length,
            "pending": len(queued),
        }
    except Exception as e:
        LOGGER.warning("health check: queue unavailable: %s", e)
        checks["queue"] = {"ok": False, "error": str(e)}

    return {
        "status": status,
        "service": "dashboard",
        "checks": checks,
    }


@app.get("/favicon.ico")
def favicon():
    return ""


@app.get("/static/{file_path:path}")
def static_files(file_path: str):
    full_path = STATIC_DIR / file_path
    if not full_path.exists() or not full_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    return FileResponse(full_path)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, error: str | None = None):
    if not settings.dashboard_auth_enabled:
        return RedirectResponse(url="/", status_code=303)

    return templates.TemplateResponse(
        "login.html",
        {
            "request": request,
            "error": error,
            "credentials_configured": _auth_credentials_configured(),
        },
    )


@app.post("/login")
async def login(request: Request):
    if not settings.dashboard_auth_enabled:
        return RedirectResponse(url="/", status_code=303)

    raw_body = (await request.body()).decode("utf-8")
    form = parse_qs(raw_body, keep_blank_values=True)
    username = form.get("username", [""])[0]
    password = form.get("password", [""])[0]

    authenticated = False
    db_user = None
    if _auth_credentials_configured():
        username_ok = secrets.compare_digest(username, settings.dashboard_auth_username)
        password_ok = secrets.compare_digest(password, settings.dashboard_auth_password)
        authenticated = username_ok and password_ok

    try:
        db = SessionLocal()
        from sqlalchemy import func, or_
        from runtime.security.auth.password import verify_password
        lowered = username.strip().lower()
        db_user = db.query(User).filter(
            or_(User.email == lowered, func.lower(User.display_name) == lowered),
            User.is_active == True,
        ).first()
        if db_user and verify_password(password, db_user.password_hash):
            authenticated = True
        db.close()
    except Exception as exc:
        LOGGER.warning("DB login fallback failed: %s", exc)

    if not authenticated:
        return RedirectResponse(url="/login?error=invalid_credentials", status_code=303)

    user_info = {"role": "admin"}
    if db_user:
        user_info = {"id": db_user.id, "email": db_user.email, "display_name": db_user.display_name, "role": db_user.role}
    token = _rotate_session_token(user_info=user_info)

    if db_user and db_user.must_change_password:
        resp = RedirectResponse(url=f"/change-password?email={url_quote(db_user.email)}", status_code=303)
        resp.set_cookie(DASHBOARD_SESSION_COOKIE, token, httponly=True, samesite="lax", secure=request.url.scheme == "https")
        return resp

    response = RedirectResponse(url="/", status_code=303)
    response.set_cookie(DASHBOARD_SESSION_COOKIE, token, httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return response


@app.get("/logout")
@app.post("/logout")
def logout():
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie(DASHBOARD_SESSION_COOKIE)
    return response


@app.get("/change-password", response_class=HTMLResponse)
def change_password_page(request: Request, email: str = ""):
    return templates.TemplateResponse(
        "change_password.html",
        {
            "request": request,
            "email": email,
        },
    )


@app.post("/change-password")
async def change_password_form(request: Request):
    raw_body = (await request.body()).decode("utf-8")
    form = parse_qs(raw_body, keep_blank_values=True)
    email = form.get("email", [""])[0].strip().lower()
    old_password = form.get("old_password", [""])[0]
    new_password = form.get("new_password", [""])[0]
    confirm_password = form.get("confirm_password", [""])[0]

    if not email or not old_password or not new_password:
        return RedirectResponse(url=f"/change-password?email={url_quote(email)}&error=missing_fields", status_code=303)
    if new_password != confirm_password:
        return RedirectResponse(url=f"/change-password?email={url_quote(email)}&error=password_mismatch", status_code=303)
    if len(new_password) < 8:
        return RedirectResponse(url=f"/change-password?email={url_quote(email)}&error=password_too_short", status_code=303)

    try:
        from runtime.security.auth.password import verify_password
        db = SessionLocal()
        user = db.query(User).filter(User.email == email, User.is_active == True).first()
        if not user or not verify_password(old_password, user.password_hash):
            db.close()
            return RedirectResponse(url=f"/change-password?email={url_quote(email)}&error=invalid_credentials", status_code=303)
        user.password_hash = hash_password(new_password)
        user.must_change_password = False
        db.commit()
        db.close()
    except Exception:
        return RedirectResponse(url=f"/change-password?email={url_quote(email)}&error=server_error", status_code=303)

    response = RedirectResponse(url="/login", status_code=303)
    token = _rotate_session_token()
    response.set_cookie(
        DASHBOARD_SESSION_COOKIE,
        token,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    return response


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    user_role = _session_user_role(request) or "user"
    user_name = _session_user_name(request)
    from runtime.orchestration.provider_router import _CUSTOM_PROVIDERS
    custom_providers = sorted(_CUSTOM_PROVIDERS.keys())
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "refresh_seconds": settings.dashboard_refresh_s,
            "control_plane_url": settings.control_plane_url,
            "auth_enabled": settings.dashboard_auth_enabled,
            "user_role": user_role,
            "user_name": user_name,
            "custom_providers": custom_providers,
        },
    )


@app.get("/profile", response_class=HTMLResponse)
def profile_page(request: Request):
    token = request.cookies.get(DASHBOARD_SESSION_COOKIE, "")
    info = _sessions.get(token)
    if not info:
        return RedirectResponse(url="/login", status_code=303)
    user_role = info.get("role", "user")
    return templates.TemplateResponse(
        "profile.html",
        {"request": request, "user_role": user_role},
    )


@app.get("/admin/users", response_class=HTMLResponse)
def admin_users_page(request: Request):
    _require_admin(request)
    return templates.TemplateResponse(
        "admin_users.html",
        {"request": request, "user_role": "admin"},
    )


@app.get("/admin/api-keys", response_class=HTMLResponse)
def admin_api_keys_page(request: Request):
    _require_admin(request)
    return templates.TemplateResponse(
        "admin_api_keys.html",
        {"request": request, "user_role": "admin"},
    )


@app.get("/admin/audio", response_class=HTMLResponse)
def admin_audio_page(request: Request):
    _require_admin(request)
    return templates.TemplateResponse(
        "admin_audio.html",
        {"request": request, "user_role": "admin"},
    )


@app.get("/v1/tts/voices")
async def proxy_tts_voices(request: Request):
    query_model = request.query_params.get("model", "")
    headers = {}
    auth = request.headers.get("authorization")
    if auth:
        headers["authorization"] = auth
    api_key = request.headers.get("x-api-key")
    if api_key:
        headers["x-api-key"] = api_key
    if not auth and not api_key:
        env_key = os.environ.get("AIIH_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if env_key:
            headers["x-api-key"] = env_key.strip().split(",")[0].strip()
        elif hasattr(settings, "api_key") and settings.api_key:
            headers["x-api-key"] = str(settings.api_key)
    query = f"?model={url_quote(query_model)}"
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.get(f"{ROUTER_BASE_URL}/v1/tts/voices{query}", headers=headers)
        media_type = resp.headers.get("content-type") or "application/json"
        return Response(content=resp.content, status_code=resp.status_code, media_type=media_type)
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"TTS voices proxy error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS voices proxy error: {e}")


@app.post("/v1/audio/speech")
async def proxy_audio_speech(request: Request):
    try:
        body = await request.body()
    except Exception:
        body = b""
    headers = {}
    content_type = request.headers.get("content-type")
    if content_type:
        headers["content-type"] = content_type
    auth = request.headers.get("authorization")
    if auth:
        headers["authorization"] = auth
    api_key = request.headers.get("x-api-key")
    if api_key:
        headers["x-api-key"] = api_key
    if not auth and not api_key:
        env_key = os.environ.get("AIIH_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if env_key:
            headers["x-api-key"] = env_key.strip().split(",")[0].strip()
        elif hasattr(settings, "api_key") and settings.api_key:
            headers["x-api-key"] = str(settings.api_key)
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(f"{ROUTER_BASE_URL}/v1/audio/speech", content=body, headers=headers)
        media_type = resp.headers.get("content-type") or "application/octet-stream"
        return Response(content=resp.content, status_code=resp.status_code, media_type=media_type)
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Audio proxy error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio proxy error: {e}")


@app.api_route("/v1/voices", methods=["GET", "POST"])
async def proxy_voices(request: Request):
    try:
        body = await request.body()
    except Exception:
        body = b""
    headers = {}
    content_type = request.headers.get("content-type")
    if content_type:
        headers["content-type"] = content_type
    auth = request.headers.get("authorization")
    if auth:
        headers["authorization"] = auth
    api_key = request.headers.get("x-api-key")
    if api_key:
        headers["x-api-key"] = api_key
    if not auth and not api_key:
        env_key = os.environ.get("AIIH_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if env_key:
            headers["x-api-key"] = env_key.strip().split(",")[0].strip()
        elif hasattr(settings, "api_key") and settings.api_key:
            headers["x-api-key"] = str(settings.api_key)
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            if request.method == "GET":
                resp = await client.get(f"{ROUTER_BASE_URL}/v1/voices", headers=headers)
            else:
                resp = await client.post(f"{ROUTER_BASE_URL}/v1/voices", content=body, headers=headers)
        media_type = resp.headers.get("content-type") or "application/json"
        return Response(content=resp.content, status_code=resp.status_code, media_type=media_type)
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Audio proxy error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio proxy error: {e}")


@app.api_route("/v1/voices/{voice_id}", methods=["GET", "PATCH", "DELETE"])
@app.api_route("/v1/voices/{voice_id}/{rest:path}", methods=["GET", "PATCH", "DELETE", "POST"])
async def proxy_voices_detail(request: Request, voice_id: str, rest: str = ""):
    try:
        body = await request.body()
    except Exception:
        body = b""
    headers = {}
    content_type = request.headers.get("content-type")
    if content_type:
        headers["content-type"] = content_type
    auth = request.headers.get("authorization")
    if auth:
        headers["authorization"] = auth
    api_key = request.headers.get("x-api-key")
    if api_key:
        headers["x-api-key"] = api_key
    if not auth and not api_key:
        env_key = os.environ.get("AIIH_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if env_key:
            headers["x-api-key"] = env_key.strip().split(",")[0].strip()
        elif hasattr(settings, "api_key") and settings.api_key:
            headers["x-api-key"] = str(settings.api_key)
    path = f"/v1/voices/{voice_id}"
    if rest:
        path = f"{path}/{rest}"
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.request(request.method, f"{ROUTER_BASE_URL}{path}", content=body, headers=headers)
        media_type = resp.headers.get("content-type") or "application/octet-stream"
        return Response(content=resp.content, status_code=resp.status_code, media_type=media_type)
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Audio proxy error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio proxy error: {e}")


@app.api_route("/v1/audio/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_audio_other(request: Request, path: str):
    try:
        body = await request.body()
    except Exception:
        body = b""
    headers = {}
    content_type = request.headers.get("content-type")
    if content_type:
        headers["content-type"] = content_type
    auth = request.headers.get("authorization")
    if auth:
        headers["authorization"] = auth
    api_key = request.headers.get("x-api-key")
    if api_key:
        headers["x-api-key"] = api_key
    if not auth and not api_key:
        env_key = os.environ.get("AIIH_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if env_key:
            headers["x-api-key"] = env_key.strip().split(",")[0].strip()
        elif hasattr(settings, "api_key") and settings.api_key:
            headers["x-api-key"] = str(settings.api_key)
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.request(request.method, f"{ROUTER_BASE_URL}/v1/audio/{path}", content=body, headers=headers)
        media_type = resp.headers.get("content-type") or "application/octet-stream"
        return Response(content=resp.content, status_code=resp.status_code, media_type=media_type)
    except httpx.RequestError as e:
        raise HTTPException(status_code=503, detail=f"Audio proxy error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio proxy error: {e}")


def _build_overview() -> dict[str, Any]:
    overview_errors: list[dict[str, str]] = []
    nodes = _fetch_overview_json("/cluster/nodes", {"nodes": []}, overview_errors)
    workers = _fetch_overview_json("/cluster/workers", {"workers": []}, overview_errors)
    gpus = _fetch_overview_json("/cluster/gpu", {"gpus": []}, overview_errors)
    tasks = _fetch_overview_json("/cluster/tasks", {"tasks": []}, overview_errors)
    metrics = _fetch_overview_json("/cluster/metrics", {}, overview_errors)
    models = _fetch_overview_json("/cluster/models", {"models": []}, overview_errors)

    node_items = nodes.get("nodes", [])
    worker_items = workers.get("workers", [])
    model_items = models.get("models", [])
    overview_metrics = dict(metrics)
    overview_metrics["max_worker_queue_size"] = settings.max_worker_queue_size
    models_enriched = _enrich_models(model_items, worker_items)
    rerank_pool = _rerank_pool_status(worker_items)
    node_items = _enrich_cluster_nodes(node_items, rerank_pool)
    model_fallbacks = _router_model_fallbacks()
    rerank_summary = {
        "endpoints": len(rerank_pool),
        "healthy": sum(1 for entry in rerank_pool if entry.get("ok")),
        "active": next(
            (entry["base_url"] for entry in rerank_pool if entry.get("ok") and not entry.get("in_cooldown")),
            None,
        ),
    }
    alerts = _build_alerts(
        nodes=node_items,
        workers=worker_items,
        metrics=metrics,
        rerank_pool=rerank_pool,
        model_fallbacks=model_fallbacks,
    )
    if overview_errors:
        alerts = [alert for alert in alerts if alert.get("level") != "ok"]
    for error in overview_errors:
        alerts.append(
            {
                "level": "critical" if error["status"] in {"503", "504"} else "warning",
                "message": f"Overview source {error['path']} returned {error['status']}: {error['message']}",
            }
        )
    cloud_providers = _check_cloud_providers()
    custom_providers = custom_provider_status()
    for cp in custom_providers:
        cloud_providers.append({
            "name": cp["name"],
            "ok": cp["configured"],
            "status": "configured" if cp["configured"] else "not_configured",
            "is_custom": True,
        })

    gpus_enriched = [
        {**g, "tier": _get_gpu_tier(g.get("name", ""))} 
        for g in gpus.get("gpus", [])
    ]
    workers_enriched = [
        {**w, "tier": _get_gpu_tier(w.get("gpu_name", ""))} 
        for w in worker_items
    ]

    return {
        "nodes": node_items,
        "workers": workers_enriched,
        "gpus": gpus_enriched,
        "rerank_pool": rerank_pool,
        "rerank_summary": rerank_summary,
        "model_fallbacks": model_fallbacks,
        "tasks": tasks.get("tasks", []),
        "metrics": overview_metrics,
        "models": model_items,
        "models_enriched": models_enriched,
        "alerts": alerts,
        "cloud_providers": cloud_providers,
        "custom_providers": custom_providers,
        "request_metrics": _fetch_router_metrics("/api/metrics/requests") or request_metrics.get_summary(),
        "provider_metrics": (_fetch_router_metrics("/api/metrics/providers") or {}).get("providers", request_metrics.get_provider_metrics()),
        "provider_diagnostics": (_fetch_router_metrics("/api/metrics/provider-diagnostics") or {}).get("providers", request_metrics.get_provider_diagnostics()),
        "routing_status": routing_engine.get_routing_status(),
        "overview_status": "degraded" if overview_errors else "ok",
        "overview_errors": overview_errors,
        "web_search_providers": _web_search_providers(),
        "gpu_os": {
            "devices": gpu_manager.refresh() or gpu_manager.snapshot(),
            "scheduler": model_scheduler.snapshot(),
        },
        "multi_agent": {
            "agents": coordinator.list_agents(),
        },
        "security": {
            "api_key_auth": _api_key_auth_status(),
            "rate_limiter_buckets": len(rate_limiter._buckets) if hasattr(rate_limiter, '_buckets') else 0,
            "max_text_length": input_validator.MAX_TEXT_LENGTH,
            "max_messages": input_validator.MAX_MESSAGES,
        },
        "observability": {
            "metrics": metrics_collector.snapshot(),
        },
    }


@api.get("/overview")
def overview(request: Request) -> Response:
    data = _build_overview()
    etag = hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest()
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304)
    return JSONResponse(content=data, headers={"ETag": etag, "Cache-Control": "no-cache"})


@api.get("/events")
async def events(request: Request):
    loop = asyncio.get_event_loop()
    last_etag: str | None = None

    async def event_generator():
        nonlocal last_etag
        while True:
            try:
                if await request.is_disconnected():
                    break
                data = await loop.run_in_executor(None, _build_overview)
                body = json.dumps(data)
                etag = hashlib.md5(body.encode()).hexdigest()
                if etag != last_etag:
                    yield f"data: {body}\n\n"
                    last_etag = etag
            except asyncio.CancelledError:
                break
            await asyncio.sleep(settings.dashboard_refresh_s)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@api.get("/providers/health")
def providers_health() -> dict[str, Any]:
    """Check health of all cloud providers."""
    return {"providers": _check_cloud_providers()}


@api.get("/credentials/{provider}")
def credentials_get(provider: str) -> list[dict[str, Any]]:
    """Return credential list for a cloud provider."""
    return settings.cloud_credentials_for(provider)


@api.get("/credentials/{provider}/status")
def credentials_status(provider: str) -> list[dict[str, Any]]:
    """Return credential cooldown status for a cloud provider."""
    all_status = credential_pool_status()
    return all_status.get(provider, [])


@api.put("/credentials/{provider}")
def credentials_put(provider: str, body: list[Any] = Body(...)) -> dict[str, Any]:
    """Save credential list for a cloud provider."""
    valid = [
        {"api_key": str(e["api_key"]), "label": str(e.get("label", "")),
         "base_url": str(e["base_url"]) if e.get("base_url") else "",
         "cooldown_s": int(e["cooldown_s"]) if e.get("cooldown_s") else None}
        for e in body if isinstance(e, dict) and e.get("api_key")
    ]
    settings.save_cloud_credentials(provider, valid)
    reload_credential_pools()
    return {"ok": True, "provider": provider, "count": len(valid)}


@api.get("/custom-providers")
def custom_providers_list() -> dict[str, Any]:
    data = settings.load_custom_providers()
    safe = {}
    for name, cfg in data.items():
        if isinstance(cfg, dict):
            safe[name] = {
                "name": name,
                "api_type": cfg.get("api_type", "openai"),
                "base_url": cfg.get("base_url", ""),
                "has_key": bool(str(cfg.get("api_key", "")).strip()),
            }
    return {"providers": safe}


@api.post("/custom-providers")
def custom_providers_create(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    name = str(body.get("name", "")).strip()
    if not name:
        raise HTTPException(status_code=400, detail="Provider name is required")
    base_url = str(body.get("base_url", "")).strip().rstrip("/")
    if not base_url:
        raise HTTPException(status_code=400, detail="Base URL is required")
    api_key = str(body.get("api_key", "")).strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="API key is required")
    data = settings.load_custom_providers()
    if name in data:
        raise HTTPException(status_code=409, detail=f"Provider '{name}' already exists")
    data[name] = {
        "api_type": "openai",
        "base_url": f"{base_url}/v1" if "/v1" not in base_url else base_url,
        "api_key": api_key,
    }
    settings.save_custom_providers(data)
    reload_custom_providers()
    _notify_routers_custom_providers_reload()
    return {"ok": True, "name": name}


@api.put("/custom-providers/{name}")
def custom_providers_update(name: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    data = settings.load_custom_providers()
    if name not in data:
        raise HTTPException(status_code=404, detail=f"Provider '{name}' not found")
    cfg = data[name]
    if not isinstance(cfg, dict):
        cfg = {}
    if "base_url" in body:
        base_url = str(body["base_url"]).strip().rstrip("/")
        if base_url:
            cfg["base_url"] = f"{base_url}/v1" if "/v1" not in base_url else base_url
    if "api_key" in body:
        val = str(body["api_key"]).strip()
        if val:
            cfg["api_key"] = val
    data[name] = cfg
    settings.save_custom_providers(data)
    reload_custom_providers()
    _notify_routers_custom_providers_reload()
    return {"ok": True, "name": name}


@api.delete("/custom-providers/{name}")
def custom_providers_delete(name: str) -> dict[str, Any]:
    data = settings.load_custom_providers()
    if name not in data:
        raise HTTPException(status_code=404, detail=f"Provider '{name}' not found")
    del data[name]
    settings.save_custom_providers(data)
    reload_custom_providers()
    _notify_routers_custom_providers_reload()
    return {"ok": True, "name": name}


@api.post("/custom-providers/{name}/probe")
def custom_providers_probe(name: str) -> dict[str, Any]:
    result = _probe_custom_provider(name)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])
    return result


@api.post("/custom-providers/reload")
def custom_providers_reload() -> dict[str, Any]:
    reloaded = reload_custom_providers()
    _notify_routers_custom_providers_reload()
    return {"ok": True, "providers": list(reloaded.keys())}


@api.get("/model-fallbacks/options")
def model_fallback_options() -> dict[str, Any]:
    registry = settings.model_registry()
    entries = [item for item in registry.get("models", []) if isinstance(item, dict) and item.get("name")]
    counts: dict[str, int] = {}
    for item in entries:
        name = str(item.get("name"))
        counts[name] = counts.get(name, 0) + 1
    options: list[dict[str, Any]] = []
    for item in entries:
        name = str(item.get("name"))
        provider = str(item.get("provider", "ollama"))
        capabilities = [str(c) for c in (item.get("capabilities") or [])]
        options.append({
            "value": f"{provider}/{name}" if counts[name] > 1 else name,
            "model": name,
            "provider": provider,
            "label": f"{name} ({provider})",
            "local": provider.lower() == "ollama",
            "capabilities": capabilities,
            "chat_capable": not capabilities or "chat" in capabilities,
        })
    return {
        "options": options,
        "current": settings.default_fallback_model(),
        "current_provider": settings.default_fallback_provider(),
        "ollama_default_model": settings.ollama_fallback_model(),
    }


@api.post("/model-fallbacks")
def model_fallback_update(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    raw = str(body.get("model", "")).strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Fallback model is required")
    explicit_provider = str(body.get("provider", "")).strip()
    candidates: list[tuple[str, str]] = []
    if explicit_provider:
        candidates.append((explicit_provider, raw))
    candidates.append(("", raw))
    if "/" in raw and not raw.startswith(("http://", "https://")):
        candidates.append((raw.split("/", 1)[0], raw.split("/", 1)[1]))
    hint, name, match = "", raw, None
    for candidate_hint, candidate_name in candidates:
        for item in settings.model_registry().get("models", []):
            if not isinstance(item, dict) or str(item.get("name", "")) != candidate_name:
                continue
            if candidate_hint and canonical_provider_name(str(item.get("provider", ""))) != canonical_provider_name(candidate_hint):
                continue
            hint, name, match = candidate_hint, candidate_name, item
            break
        if match is not None:
            break
    if match is None:
        raise HTTPException(status_code=400, detail=f"Model '{raw}' is not in config/models.yaml")
    settings.save_default_fallback_model(name, hint)
    return {
        "ok": True,
        "model": name,
        "provider": str(match.get("provider", hint)),
        "ollama_default_model": settings.ollama_fallback_model(),
    }


_CAPABILITY_GROUPS: list[dict[str, str]] = [
    {"value": "chat", "label": "Chat", "group": "core"},
    {"value": "responses", "label": "Responses", "group": "core"},
    {"value": "streaming", "label": "Streaming", "group": "core"},
    {"value": "thinking", "label": "Reasoning", "group": "reasoning"},
    {"value": "tools", "label": "Tool", "group": "reasoning"},
    {"value": "mcp", "label": "MCP", "group": "reasoning"},
    {"value": "web_search", "label": "Web Search", "group": "reasoning"},
    {"value": "vision", "label": "Vision", "group": "modality"},
    {"value": "image_gen", "label": "Image", "group": "modality"},
    {"value": "audio", "label": "Audio", "group": "modality"},
    {"value": "video", "label": "Video", "group": "modality"},
    {"value": "documents", "label": "Documents", "group": "modality"},
    {"value": "embeddings", "label": "Embedding", "group": "other"},
    {"value": "rerank", "label": "Reranker", "group": "other"},
    {"value": "decision", "label": "Decision", "group": "other"},
    {"value": "tts", "label": "TTS", "group": "modality"},
]

_MODEL_LOCAL_PROVIDERS = ["ollama", "xtts", "llama-server", "oMLX", "LM-Studio"]
_MODEL_CLOUD_PROVIDERS = ["openai", "gemini", "nvidia_nim", "ollama_cloud"]


def _model_uid(entry: dict[str, Any]) -> str:
    """Stable per-entry identifier: same name on different providers get distinct uids."""
    import hashlib
    raw = f"{entry.get('name','').casefold()}::{entry.get('provider','').casefold()}"
    return hashlib.md5(raw.encode()).hexdigest()[:8]


def _model_public(entry: dict[str, Any]) -> dict[str, Any]:
    local = model_registry_store.is_local_model(entry)
    workers = entry.get("worker_bindings") or []
    out: dict[str, Any] = {
        **entry,
        "uid": _model_uid(entry),
        "category": "local" if local else "cloud",
        "workers": [f"{b.get('node_id')}:{b.get('port')}" for b in workers],
    }
    pfb = entry.get("provider_fallbacks")
    out["provider_fallbacks"] = pfb if pfb is not None else []
    return out


@api.get("/models")
def list_models() -> dict[str, Any]:
    models = model_registry_store.get_models()
    return {"models": [_model_public(m) for m in models]}


@api.get("/models/capabilities")
def list_model_capabilities() -> dict[str, Any]:
    return {"capabilities": _CAPABILITY_GROUPS}


@api.get("/models/providers")
def list_model_providers() -> dict[str, Any]:
    custom = sorted(settings.load_custom_providers().keys())
    return {"local": _MODEL_LOCAL_PROVIDERS, "cloud": _MODEL_CLOUD_PROVIDERS + custom}


@api.get("/models/nodes")
def list_model_nodes() -> dict[str, Any]:
    cluster = settings.load_yaml("cluster.yaml") or {}
    hosts = cluster.get("node_hosts") or {}
    return {"nodes": sorted(hosts.keys())}


@api.post("/models")
def create_model(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    _require_admin(request)
    models = model_registry_store.get_models()
    existing = {model_registry_store.duplicate_key(m) for m in models}
    new_name = str(body.get("name", "")).strip()
    new_provider = str(body.get("provider", "")).strip()
    dup_key = f"{new_name.casefold()}::{new_provider.casefold()}"
    if dup_key in existing:
        raise HTTPException(status_code=409, detail=f"Model '{new_name}' already exists on provider '{new_provider}'")
    clean, errors = model_registry_store.validate_model(
        body, existing=existing, allowed_nodes=model_registry_store.cluster_nodes()
    )
    if errors:
        raise HTTPException(status_code=400, detail=errors)
    models.append(clean)
    model_registry_store.save_models(models)
    return {"model": _model_public(clean)}


@api.put("/models/{name:path}")
def update_model(
    name: str,
    request: Request,
    body: dict[str, Any] = Body(...),
    update_references: bool = False,
    rename_only: bool = False,
    provider: str | None = Query(None),
) -> dict[str, Any]:
    _require_admin(request)
    models = model_registry_store.get_models()
    index = _find_model_index(models, name, provider)
    if index is None:
        raise HTTPException(status_code=404, detail="model not found")
    return _update_model_by_index(models, index, body, update_references, rename_only)


def _update_model_by_index(
    models: list[dict[str, Any]],
    index: int,
    body: dict[str, Any],
    update_references: bool,
    rename_only: bool,
) -> dict[str, Any]:
    name = str(models[index].get("name", ""))
    old_provider = str(models[index].get("provider", ""))
    new_name = str(body.get("name", name)).strip()
    new_provider = str(body.get("provider", old_provider)).strip()
    others = [m for i, m in enumerate(models) if i != index]
    if new_name != name or new_provider != old_provider:
        dup_key = f"{new_name.casefold()}::{new_provider.casefold()}"
        if dup_key in [model_registry_store.duplicate_key(m) for m in others]:
            raise HTTPException(status_code=409, detail=f"Model '{new_name}' already exists on provider '{new_provider}'")
        references = model_references.scan_model_references(name)
        if references and not update_references and not rename_only:
            raise HTTPException(status_code=409, detail={"message": "references exist", "references": references})
    clean, errors = model_registry_store.validate_model(
        body,
        existing={model_registry_store.duplicate_key(m) for m in others},
        allowed_nodes=model_registry_store.cluster_nodes(),
    )
    if errors:
        raise HTTPException(status_code=400, detail=errors)
    models[index] = clean
    model_registry_store.save_models(models)
    if new_name != name and update_references:
        model_references.update_model_references(name, new_name)
    return {"model": _model_public(clean)}


def _find_model_index(models: list[dict[str, Any]], name: str, provider: str | None = None) -> int | None:
    if provider:
        idx = next((i for i, m in enumerate(models) if m.get("name") == name and m.get("provider") == provider), None)
        if idx is not None:
            return idx
    return next((i for i, m in enumerate(models) if m.get("name") == name), None)


@api.delete("/models/{name:path}")
def delete_model(name: str, request: Request, provider: str | None = Query(None)) -> dict[str, Any]:
    _require_admin(request)
    models = model_registry_store.get_models()
    if provider:
        remaining = [m for m in models if not (m.get("name") == name and m.get("provider") == provider)]
    else:
        remaining = [m for m in models if m.get("name") != name]
    if len(remaining) == len(models):
        raise HTTPException(status_code=404, detail="model not found")
    model_registry_store.save_models(remaining)
    return {"deleted": name}


@api.post("/models/{name:path}/fetch-context")
def fetch_model_context(
    name: str, request: Request, provider: str | None = Query(None)
) -> dict[str, Any]:
    _require_admin(request)
    from runtime.orchestration import model_context

    models = model_registry_store.get_models()
    entry = next(
        (m for m in models if m.get("name") == name and (provider is None or m.get("provider") == provider)),
        None,
    )
    if entry is None:
        raise HTTPException(status_code=404, detail="model not found")
    probe = {k: v for k, v in entry.items() if k != "context_length"}
    result = model_context.refresh_auto_context([probe], force=True)
    key = f"{name}::{entry.get('provider')}" if provider else name
    value = result.get(key) if provider else result.get(name)
    if value is None:
        value = result.get(name)
    if value is None:
        raise HTTPException(status_code=422, detail="could not determine context length")
    return {"context_length": value}


@api.post("/models/reload")
def reload_model_registry(request: Request) -> dict[str, Any]:
    _require_admin(request)
    model_registry_store.reload_models()
    return {"reloaded": True, "count": len(model_registry_store.get_models())}


@api.get("/notifications")
def notifications_get(request: Request) -> dict[str, Any]:
    """Return notification channel config (secrets masked) + watchdog settings."""
    _require_admin(request)
    from runtime.alerting.alert_manager import get_alert_manager

    def _hint(secret: Any) -> str:
        s = str(secret or "")
        return f"••••{s[-4:]}" if len(s) >= 8 else ""

    mgr = get_alert_manager()
    channels = mgr.config.get("channels", {})
    if not isinstance(channels, dict):
        channels = {}

    def _ch(name: str) -> dict[str, Any]:
        cfg = channels.get(name, {})
        return cfg if isinstance(cfg, dict) else {}

    tg = _ch("telegram")
    sc = _ch("synology_chat")
    wd = mgr.config.get("watchdog", {})
    if not isinstance(wd, dict):
        wd = {}
    tg_token = str(tg.get("bot_token", "") or "")
    sc_url = str(sc.get("webhook_url", "") or "")
    return {
        "channels": {
            "telegram": {
                "enabled": bool(tg.get("enabled")),
                "chat_id": str(tg.get("chat_id", "")),
                "min_severity": str(tg.get("min_severity", "warning")),
                "has_bot_token": bool(tg_token.strip()),
                "bot_token_hint": _hint(tg_token),
            },
            "synology_chat": {
                "enabled": bool(sc.get("enabled")),
                "min_severity": str(sc.get("min_severity", "warning")),
                "has_webhook_url": bool(sc_url.strip()),
                "webhook_url_hint": _hint(sc_url),
            },
        },
        "watchdog": wd,
    }


@api.put("/notifications")
def notifications_put(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Merge-save notification config. Empty secret fields keep existing values."""
    _require_admin(request)
    from runtime.alerting.alert_manager import get_alert_manager

    mgr = get_alert_manager()
    channels = mgr.config.setdefault("channels", {})
    if not isinstance(channels, dict):
        channels = {}

    incoming = body.get("channels", {})
    if isinstance(incoming, dict):
        for name in ("telegram", "synology_chat"):
            updates = incoming.get(name)
            if not isinstance(updates, dict):
                continue
            merged = dict(channels.get(name)) if isinstance(channels.get(name), dict) else {}
            if "enabled" in updates:
                merged["enabled"] = bool(updates["enabled"])
            if "min_severity" in updates:
                sev = str(updates["min_severity"]).lower()
                if sev in ("info", "warning", "critical"):
                    merged["min_severity"] = sev
            for plain_key in ("chat_id", "webhook_url"):
                if plain_key in updates:
                    merged[plain_key] = str(updates.get(plain_key) or "").strip()
            token = str(updates.get("bot_token") or "").strip()
            if token:
                merged["bot_token"] = token
            channels[name] = merged

    wd_updates = body.get("watchdog")
    if isinstance(wd_updates, dict):
        wd = dict(mgr.config.get("watchdog") or {})
        for key, value in wd_updates.items():
            if isinstance(value, dict) and isinstance(wd.get(key), dict):
                sub = dict(wd[key])
                for skey, sval in value.items():
                    if isinstance(sval, dict) and isinstance(sub.get(skey), dict):
                        sub[skey] = {**sub[skey], **sval}
                    else:
                        sub[skey] = sval
                wd[key] = sub
            elif isinstance(value, dict):
                wd[key] = value
            else:
                wd[key] = value
        mgr.config["watchdog"] = wd

    mgr.save_config()
    return {"ok": True}


@api.post("/notifications/test/{channel}")
def notifications_test(channel: str, request: Request) -> dict[str, Any]:
    """Send a test message through the given channel."""
    _require_admin(request)
    from runtime.alerting.alert_manager import get_alert_manager

    mgr = get_alert_manager()
    ok, message = mgr.send_test(channel)
    if not ok:
        raise HTTPException(status_code=400, detail=message)
    return {"ok": True, "message": message}


def _services_config_path() -> Path:
    return Path(settings.config_path("services.json"))


@api.get("/services")
def services_get(request: Request) -> dict[str, Any]:
    """Desired on/off state for launcher-managed services."""
    _require_admin(request)
    from runtime.launcher.launcher import SERVICE_DEFS

    data: dict[str, Any] = {}
    try:
        path = _services_config_path()
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
    except (OSError, ValueError):
        data = {}
    services = [
        {
            "name": s["name"],
            "port": s.get("port_default"),
            "enabled": bool(data.get(s["name"], {}).get("enabled", True)),
        }
        for s in SERVICE_DEFS
    ]
    return {"services": services}


@api.put("/services/{name}")
def service_put(name: str, request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Set desired enabled/disabled state; the launcher reconciles within seconds."""
    _require_admin(request)
    from runtime.launcher.launcher import SERVICE_DEFS

    valid = {s["name"] for s in SERVICE_DEFS}
    if name not in valid:
        raise HTTPException(status_code=404, detail=f"unknown service: {name}")
    enabled = bool(body.get("enabled", True))
    path = _services_config_path()
    data: dict[str, Any] = {}
    try:
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
    except (OSError, ValueError):
        data = {}
    entry = data.get(name) if isinstance(data.get(name), dict) else {}
    entry["enabled"] = enabled
    data[name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "name": name, "enabled": enabled}


@api.get("/web-search/status")
def web_search_status() -> dict[str, Any]:
    from runtime.tools.web_search import web_search_manager
    providers_info = []
    for p in web_search_manager.providers:
        providers_info.append({
            "name": p.name,
            "configured": bool(getattr(p, "configured", False)),
        })
    return {"providers": providers_info}


_KNOWN_SEARCH_PROVIDERS = {"exa", "tavily", "serper", "duckduckgo"}


@api.get("/web-search/config")
def get_web_search_config() -> dict[str, Any]:
    from runtime.tools.web_search import web_search_manager

    providers = [
        {"name": p.name, "configured": bool(getattr(p, "configured", False))}
        for p in web_search_manager.providers
    ]
    return {"order": [p["name"] for p in providers], "providers": providers}


@api.put("/web-search/config")
def put_web_search_config(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    _require_admin(request)
    order = body.get("order")
    if not isinstance(order, list) or not order:
        raise HTTPException(status_code=400, detail="'order' must be a non-empty list")
    unknown = [str(name) for name in order if str(name) not in _KNOWN_SEARCH_PROVIDERS]
    if unknown:
        raise HTTPException(status_code=400, detail=f"unknown provider(s): {unknown}")
    clean: list[str] = []
    for name in order:
        name = str(name)
        if name not in clean:
            clean.append(name)
    settings.save_web_search_config({"provider_order": clean})
    return {"ok": True, "order": clean}


@api.post("/providers/{provider}/probe")
def provider_probe(provider: str) -> dict[str, Any]:
    """Probe one provider and feed the result back into routing health."""
    result = _probe_provider(provider)
    ok = bool(result.get("ok"))
    if result.get("status") != "no_http_probe":
        routing_engine.set_provider_health(provider, ok)
        latency_ms = result.get("latency_ms")
        if ok and latency_ms is not None:
            routing_engine.set_provider_latency(provider, float(latency_ms))
    return {"ok": ok, "provider": provider, "result": result}

@app.get("/task/{task_id}", response_class=HTMLResponse)
def task_detail_page(request: Request, task_id: str):
    task = _fetch_json(f"/cluster/tasks/{task_id}")
    return templates.TemplateResponse(
        "task_detail.html",
        {
            "request": request,
            "task": task,
        },
    )


@api.get("/task/{task_id}")
def task_detail(task_id: str) -> dict[str, Any]:
    return _fetch_json(f"/cluster/tasks/{task_id}")


@api.get("/requests/recent")
def requests_recent() -> dict[str, Any]:
    metrics = _fetch_json("/cluster/metrics")
    return {"events": metrics.get("recent_events", [])}


@api.get("/metrics/requests")
def metrics_requests() -> dict[str, Any]:
    return request_metrics.get_summary()


@api.get("/metrics/requests/recent")
def metrics_requests_recent(limit: int = 50) -> dict[str, Any]:
    return {"requests": request_metrics.get_recent_requests(limit)}


@api.get("/metrics/providers")
def metrics_providers() -> dict[str, Any]:
    return {"providers": request_metrics.get_provider_metrics()}


@api.get("/traces")
def traces() -> dict[str, Any]:
    try:
        response = get_session().get(f"{settings.traces_url}/v1/traces", timeout=5)
        if response.ok:
            return response.json()
        return {"error": f"traces source returned {response.status_code}", "spans": [], "execution_traces": []}
    except requests.RequestException as exc:
        return {"error": str(exc), "spans": [], "execution_traces": []}


@api.get("/routing/status")
def routing_status() -> dict[str, Any]:
    return routing_engine.get_routing_status()


@api.post("/routing/overrides")
def routing_override_set(request: Request, payload: dict[str, str] = Body(...)) -> dict[str, Any]:
    model = payload.get("model", "")
    provider = payload.get("provider", "")
    if not model or not provider:
        raise HTTPException(status_code=400, detail="model and provider are required")
    routing_engine.set_model_override(model, provider, actor=_dashboard_actor(request))
    return {"ok": True, "model": model, "provider": provider}


@api.delete("/routing/overrides/{model}")
def routing_override_remove(request: Request, model: str) -> dict[str, Any]:
    routing_engine.clear_model_override(model, actor=_dashboard_actor(request))
    return {"ok": True, "model": model}


@api.post("/providers/{provider}/enable")
def provider_enable(request: Request, provider: str) -> dict[str, Any]:
    routing_engine.set_provider_enabled(provider, True, actor=_dashboard_actor(request))
    return {"ok": True, "provider": provider, "enabled": True}


@api.post("/providers/{provider}/disable")
def provider_disable(request: Request, provider: str) -> dict[str, Any]:
    routing_engine.set_provider_enabled(provider, False, actor=_dashboard_actor(request))
    return {"ok": True, "provider": provider, "enabled": False}


@api.post("/routing/local-only/enable")
def routing_local_only_enable(request: Request) -> dict[str, Any]:
    routing_engine.set_local_only_mode(True, actor=_dashboard_actor(request))
    return {"ok": True, "local_only": True}


@api.post("/routing/local-only/disable")
def routing_local_only_disable(request: Request) -> dict[str, Any]:
    routing_engine.set_local_only_mode(False, actor=_dashboard_actor(request))
    return {"ok": True, "local_only": False}

# ── Auth routes ───────────────────────────────────────────────────

@api.post("/auth/login")
def login(body: dict[str, Any] = Body(...), db: SASession = Depends(get_db)) -> dict[str, Any]:
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", ""))
    if not email or not password:
        raise HTTPException(status_code=400, detail="email and password are required")
    from runtime.security.auth.password import verify_password

    user = db.query(User).filter(User.email == email, User.is_active == True).first()
    if user is None or not verify_password(password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    if user.must_change_password:
        return {"force_password_change": True, "user_id": user.id, "email": user.email}

    user.last_login_at = __import__("time").time()
    db.commit()
    token = create_access_token(user.id, user.role)
    return {"token": token, "user": user.to_dict()}


@api.post("/auth/change-password")
def change_password(body: dict[str, Any] = Body(...), db: SASession = Depends(get_db)) -> dict[str, Any]:
    email = str(body.get("email", "")).strip().lower()
    old_password = str(body.get("old_password", ""))
    new_password = str(body.get("new_password", ""))
    if not email or not old_password or not new_password:
        raise HTTPException(status_code=400, detail="email, old_password, and new_password are required")
    if len(new_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")
    from runtime.security.auth.password import verify_password

    user = db.query(User).filter(User.email == email, User.is_active == True).first()
    if user is None or not verify_password(old_password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    user.password_hash = hash_password(new_password)
    user.must_change_password = False
    db.commit()
    token = create_access_token(user.id, user.role)
    return {"token": token, "user": user.to_dict()}


# ── User management routes (admin-only) ───────────────────────────

@api.get("/users")
def list_users(request: Request, db: SASession = Depends(get_db)) -> JSONResponse:
    _require_admin(request)
    from runtime.security.auth.token_tracker import get_user_usage
    users = db.query(User).order_by(User.created_at.desc()).all()
    usage = get_user_usage(db, user_ids=[u.id for u in users])
    items = []
    for u in users:
        item = u.to_dict()
        item["token_usage"] = usage.get(u.id, {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "record_count": 0,
        })
        items.append(item)
    return JSONResponse(
        content=items,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@api.post("/users")
def create_user(request: Request, body: dict[str, Any] = Body(...), db: SASession = Depends(get_db)) -> dict[str, Any]:
    _require_admin(request)
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", ""))
    display_name = str(body.get("display_name", "")).strip() or email.split("@")[0]
    role = str(body.get("role", "user")).strip()
    if not email or not password:
        raise HTTPException(status_code=400, detail="email and password are required")
    if role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="role must be 'admin' or 'user'")
    existing = db.query(User).filter(User.email == email).first()
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    user = User(email=email, password_hash=hash_password(password), display_name=display_name, role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user.to_dict()


@api.patch("/users/{user_id}")
def update_user(request: Request, user_id: int, body: dict[str, Any] = Body(...), db: SASession = Depends(get_db)) -> dict[str, Any]:
    _require_admin(request)
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    if "display_name" in body:
        user.display_name = str(body["display_name"]).strip()
    if "role" in body:
        role = str(body["role"]).strip()
        if role not in ("admin", "user"):
            raise HTTPException(status_code=400, detail="role must be 'admin' or 'user'")
        user.role = role
    if "is_active" in body:
        user.is_active = bool(body["is_active"])
    if "password" in body and body["password"]:
        user.password_hash = hash_password(str(body["password"]))
    db.commit()
    db.refresh(user)
    return user.to_dict()


@api.delete("/users/{user_id}")
def delete_user(request: Request, user_id: int, db: SASession = Depends(get_db)) -> dict[str, Any]:
    _require_admin(request)
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    db.delete(user)
    db.commit()
    return {"ok": True}


# ── API Key management routes (admin) ─────────────────────────────

@api.get("/security/api-keys")
def list_api_keys(request: Request, db: SASession = Depends(get_db)) -> JSONResponse:
    _require_admin(request)
    from runtime.security.auth.api_key import list_api_keys as _list_keys
    from runtime.security.auth.token_tracker import get_api_key_usage, get_unkeyed_usage
    keys = _list_keys(db)
    user_ids = {k["user_id"] for k in keys}
    users = {u.id: u for u in db.query(User).filter(User.id.in_(user_ids)).all()} if user_ids else {}
    usage = get_api_key_usage(db, api_key_ids=[k["id"] for k in keys])
    for k in keys:
        owner = users.get(k["user_id"])
        k["owner_email"] = owner.email if owner else None
        k["owner_display_name"] = owner.display_name if owner else None
        k["token_usage"] = usage.get(
            k["id"],
            {"total_input_tokens": 0, "total_output_tokens": 0, "total_tokens": 0, "record_count": 0},
        )
    unkeyed = get_unkeyed_usage(db, user_ids=list(user_ids) or None)
    return JSONResponse(
        content={"keys": keys, "unkeyed_usage": unkeyed},
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@api.post("/security/api-keys")
def create_api_key(
    request: Request,
    body: dict[str, Any] = Body(...),
    db: SASession = Depends(get_db),
) -> dict[str, Any]:
    _require_admin(request)
    from runtime.security.auth.api_key import create_api_key as _create_key

    name = str(body.get("name", "")).strip()
    user = db.query(User).filter(User.role == "admin").first()
    if user is None:
        raise HTTPException(status_code=500, detail="No admin user found")
    key, raw = _create_key(db, user.id, name=name)
    return {**key.to_dict(), "raw_key": raw}


@api.delete("/security/api-keys/{key_id}")
def revoke_api_key(
    request: Request,
    key_id: int,
    db: SASession = Depends(get_db),
) -> dict[str, Any]:
    _require_admin(request)
    from runtime.security.auth.api_key import revoke_api_key as _revoke_key

    ok = _revoke_key(db, key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"ok": True}


# ── Self-service routes (current user) ──────────────────────────

@api.get("/auth/me")
def get_me(request: Request) -> JSONResponse:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return JSONResponse(content=user.to_dict(), headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@api.post("/auth/me/change-password")
def change_my_password(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    old_password = str(body.get("old_password", ""))
    new_password = str(body.get("new_password", ""))
    if not old_password or not new_password:
        raise HTTPException(status_code=400, detail="old_password and new_password are required")
    if len(new_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")
    from runtime.security.auth.password import verify_password

    if not verify_password(old_password, user.password_hash):
        raise HTTPException(status_code=401, detail="Current password is incorrect")
    db = SessionLocal()
    try:
        u = db.query(User).filter(User.id == user.id).first()
        u.password_hash = hash_password(new_password)
        u.must_change_password = False
        db.commit()
    finally:
        db.close()
    return {"ok": True}


@api.get("/auth/me/api-keys")
def list_my_api_keys(request: Request) -> JSONResponse:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from runtime.security.auth.api_key import list_api_keys as _list_keys
    from runtime.security.auth.token_tracker import get_api_key_usage, get_unkeyed_usage

    db = SessionLocal()
    try:
        keys = _list_keys(db, user_id=user.id)
        usage = get_api_key_usage(db, api_key_ids=[k["id"] for k in keys])
        for k in keys:
            k["token_usage"] = usage.get(
                k["id"],
                {"total_input_tokens": 0, "total_output_tokens": 0, "total_tokens": 0, "record_count": 0},
            )
        unkeyed = get_unkeyed_usage(db, user_ids=[user.id])
        return JSONResponse(
            content={"keys": keys, "unkeyed_usage": unkeyed},
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    finally:
        db.close()


@api.post("/auth/me/api-keys")
def create_my_api_key(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from runtime.security.auth.api_key import create_api_key as _create_key

    name = str(body.get("name", "")).strip()
    db = SessionLocal()
    try:
        key, raw = _create_key(db, user.id, name=name)
        return {**key.to_dict(), "raw_key": raw}
    finally:
        db.close()


@api.delete("/auth/me/api-keys/{key_id}")
def revoke_my_api_key(request: Request, key_id: int) -> dict[str, Any]:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from runtime.security.auth.api_key import revoke_api_key as _revoke_key

    db = SessionLocal()
    try:
        ok = _revoke_key(db, key_id, user_id=user.id)
        if not ok:
            raise HTTPException(status_code=404, detail="API key not found")
        return {"ok": True}
    finally:
        db.close()


# ── Token usage endpoints ────────────────────────────────────────

@api.post("/auth/me/token-usage/record")
def record_my_token_usage(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from runtime.security.auth.token_tracker import record_token_usage
    db = SessionLocal()
    try:
        record = record_token_usage(
            db,
            user_id=user.id,
            input_tokens=int(body.get("input_tokens", 0)),
            output_tokens=int(body.get("output_tokens", 0)),
            provider=str(body.get("provider", "")),
            model=str(body.get("model", "")),
            api_key_id=body.get("api_key_id"),
        )
        return record.to_dict()
    finally:
        db.close()


@api.get("/auth/me/token-usage")
def my_token_usage(
    request: Request,
    from_: float | None = Query(None, alias="from"),
    to: float | None = Query(None),
    limit: int = Query(100, le=1000),
) -> JSONResponse:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from runtime.security.auth.token_tracker import get_token_usage
    db = SessionLocal()
    try:
        records = get_token_usage(db, user_id=user.id, from_ts=from_, to_ts=to, limit=limit)
        return JSONResponse(content=records)
    finally:
        db.close()


@api.get("/auth/me/token-usage/summary")
def my_token_usage_summary(
    request: Request,
    from_: float | None = Query(None, alias="from"),
    to: float | None = Query(None),
) -> JSONResponse:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    from runtime.security.auth.token_tracker import get_token_usage_summary
    db = SessionLocal()
    try:
        summary = get_token_usage_summary(db, user_id=user.id, from_ts=from_, to_ts=to)
        return JSONResponse(content=summary)
    finally:
        db.close()


@api.get("/admin/token-usage")
def admin_token_usage(
    request: Request,
    user_id: int | None = Query(None),
    from_: float | None = Query(None, alias="from"),
    to: float | None = Query(None),
    limit: int = Query(100, le=1000),
) -> JSONResponse:
    _require_admin(request)
    from runtime.security.auth.token_tracker import get_token_usage
    db = SessionLocal()
    try:
        records = get_token_usage(db, user_id=user_id, from_ts=from_, to_ts=to, limit=limit)
        return JSONResponse(content=records)
    finally:
        db.close()


@api.get("/admin/token-usage/summary")
def admin_token_usage_summary(
    request: Request,
    from_: float | None = Query(None, alias="from"),
    to: float | None = Query(None),
) -> JSONResponse:
    _require_admin(request)
    from runtime.security.auth.token_tracker import get_token_usage_summary
    db = SessionLocal()
    try:
        summary = get_token_usage_summary(db, from_ts=from_, to_ts=to)
        return JSONResponse(content=summary)
    finally:
        db.close()


# ── Audio management routes (admin) ─────────────────────────────

@api.get("/audio/status")
def audio_status(request: Request) -> dict[str, Any]:
    try:
        _require_admin(request)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=403, detail="Admin access required")
    from runtime.asr.asr_manager import asr_manager
    from runtime.orchestration.provider_router import _tts_adapter
    tts_info: dict[str, Any] = {"enabled": settings.tts_enabled}
    asr_info: dict[str, Any] = {"enabled": settings.asr_enabled}
    if settings.tts_enabled:
        if _tts_adapter is not None:
            try:
                tts_info.update(_tts_adapter.health_check())
            except Exception:
                pass
        else:
            try:
                vdir = Path(settings.tts_voices_dir)
                if vdir.exists():
                    tts_info["voices_count"] = sum(1 for e in vdir.iterdir() if e.is_dir())
            except Exception:
                pass
        tts_info["model"] = settings.tts_model_name
        tts_info["device"] = settings.tts_device
        tts_info["dtype"] = settings.tts_dtype
    if settings.asr_enabled:
        snapshot = asr_manager.snapshot()
        asr_info["state"] = snapshot["state"]
        asr_info["version"] = snapshot["version"]
        if snapshot["error"]:
            asr_info["error"] = snapshot["error"]
        adapter = asr_manager.get_adapter()
        if adapter is not None:
            try:
                asr_info.update(adapter.health_check())
            except Exception:
                pass
        active = snapshot.get("active") or {}
        asr_info["model"] = active.get("model") or settings.asr_model
        asr_info["device"] = settings.asr_device
        asr_info["device_index"] = settings.asr_device_index
        asr_info["compute_type"] = settings.asr_compute_type
    return {"tts": tts_info, "asr": asr_info}


def _router_api_key() -> str:
    env_key = os.environ.get("AIIH_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if env_key:
        return env_key.strip().split(",")[0].strip()
    if hasattr(settings, "api_key") and settings.api_key:
        return str(settings.api_key)
    return ""


def _notify_routers_custom_providers_reload() -> list[str]:
    notified: list[str] = []
    for base_url in (settings.router_url, settings.anthropic_router_url):
        try:
            response = get_session().post(
                f"{base_url}/api/providers/reload",
                headers={"x-api-key": _router_api_key()},
                timeout=3,
            )
            if response.ok:
                notified.append(base_url)
            else:
                LOGGER.warning("custom providers reload notify failed on %s: status %s", base_url, response.status_code)
        except requests.RequestException:
            LOGGER.debug("custom providers reload notify unavailable: %s", base_url, exc_info=True)
    return notified


async def _asr_config_proxy(method: str, body: bytes | None = None):
    headers = {"x-api-key": _router_api_key()}
    if body is not None:
        headers["content-type"] = "application/json"
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            if method == "GET":
                resp = await client.get(f"{ROUTER_BASE_URL}/api/asr/config", headers=headers)
            else:
                resp = await client.post(f"{ROUTER_BASE_URL}/api/asr/config", content=body or b"", headers=headers)
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=f"ASR config proxy error: {exc}")
    try:
        payload = resp.json()
    except ValueError:
        payload = {"message": resp.text[:200]}
    return JSONResponse(status_code=resp.status_code, content=payload)


@api.get("/asr/config")
async def asr_config_get(request: Request):
    _require_admin(request)
    return await _asr_config_proxy("GET")


@api.post("/asr/config")
async def asr_config_post(request: Request):
    _require_admin(request)
    body = await request.body()
    return await _asr_config_proxy("POST", body=body)


@api.get("/audio/voices")
def audio_list_voices(request: Request) -> list[dict[str, Any]]:
    _require_admin(request)
    if not settings.tts_enabled:
        raise HTTPException(status_code=503, detail="TTS not enabled")
    from runtime.orchestration.provider_router import _tts_adapter
    if _tts_adapter is not None:
        return _tts_adapter.list_voices()
    vdir = Path(settings.tts_voices_dir)
    if not vdir.exists():
        return []
    voices: list[dict[str, Any]] = []
    for entry in sorted(vdir.iterdir()):
        meta_path = entry / "meta.json"
        if meta_path.exists():
            voices.append(json.loads(meta_path.read_text()))
    return voices


@api.post("/audio/voices")
async def audio_register_voice(request: Request) -> dict[str, Any]:
    _require_admin(request)
    from runtime.orchestration.provider_router import adapter as _get_adapter
    adapter = _get_adapter("xtts")
    if adapter is None:
        raise HTTPException(status_code=503, detail="TTS adapter unavailable")
    from fastapi import Form, File, UploadFile
    form = await request.form()
    name = str(form.get("name", "")).strip()
    language = str(form.get("language", "")).strip()
    file = form.get("file")
    if not name:
        raise HTTPException(status_code=422, detail="name is required")
    if file is None:
        raise HTTPException(status_code=422, detail="file is required")
    audio_data = await file.read()
    content_type = getattr(file, "content_type", None) or "audio/wav"
    from providers.tts_base import TTSProviderError
    try:
        return adapter.register_voice(name=name, audio_data=audio_data, language=language, content_type=content_type)
    except TTSProviderError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e


@api.patch("/audio/voices/{voice_id}")
def audio_update_voice(request: Request, voice_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    _require_admin(request)
    from runtime.orchestration.provider_router import adapter as _get_adapter
    adapter = _get_adapter("xtts")
    if adapter is None:
        raise HTTPException(status_code=503, detail="TTS adapter unavailable")
    from providers.tts_base import TTSProviderError
    try:
        return adapter.update_voice(voice_id, name=body.get("name"), language=body.get("language"))
    except TTSProviderError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e


@api.delete("/audio/voices/{voice_id}")
def audio_delete_voice(request: Request, voice_id: str) -> dict[str, Any]:
    _require_admin(request)
    from runtime.orchestration.provider_router import adapter as _get_adapter
    adapter = _get_adapter("xtts")
    if adapter is None:
        raise HTTPException(status_code=503, detail="TTS adapter unavailable")
    deleted = adapter.delete_voice(voice_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Voice {voice_id} not found")
    return {"ok": True}


@app.get("/api/audio/voices/{voice_id}/preview")
def audio_voice_preview(voice_id: str):
    ref_path = Path(settings.tts_voices_dir) / voice_id / "reference.wav"
    if not ref_path.exists():
        raise HTTPException(status_code=404, detail="Reference audio not found")
    return FileResponse(str(ref_path), media_type="audio/wav")


app.include_router(api)

if __name__ == "__main__":
    import uvicorn
    kwargs = {"ws_ping_interval": 20, "ws_ping_timeout": 120}
    cert = os.getenv("AIIH_SSL_CERTFILE", "").strip()
    key = os.getenv("AIIH_SSL_KEYFILE", "").strip()
    if cert and key:
        kwargs["ssl_certfile"] = cert
        kwargs["ssl_keyfile"] = key
    uvicorn.run(app, host="0.0.0.0", port=9001, **kwargs)
