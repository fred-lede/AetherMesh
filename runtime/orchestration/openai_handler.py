from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterable

import requests
from fastapi import HTTPException

from datetime import UTC, datetime

from config.settings import settings

logger = logging.getLogger("openai_handler")
from metrics.request_metrics import RequestRecord, request_metrics
from providers.base import ProviderError
from providers.http_client import get_session
from runtime.errors.failure_report import FAILURE_TYPE
from runtime.orchestration.capabilities import required_openai_capabilities
from runtime.orchestration.provider_router import (
    _cloud_pool,
    adapter,
    canonical_provider_name,
    capabilities_for_model,
    default_model_fallback,
    find_registry_model,
    is_custom_provider,
    local_ollama_fallback,
    provider_for_model,
)
from runtime.orchestration import model_registry_store
from runtime.orchestration.routing_engine import routing_engine
from runtime.orchestration.structured_output import apply_structured_output
from runtime.observability.model_fallbacks import (
    REASON_CAPABILITY,
    REASON_FALLBACK_CHAIN,
    REASON_PROVIDER_FALLBACK,
    REASON_WARM_PRIORITY,
    model_fallback_recorder,
)
from runtime.rag.injector import inject_rag_context
from runtime.memory import memory_manager
from runtime.security.auth.token_tracker import record_token_usage
from runtime.security.database import SessionLocal
from runtime.tools.builtin.web_search import (
    extract_search_query,
    latest_user_text,
    run_web_search,
)
from runtime.tools.content_blocks import content_part_to_audio_data, content_part_to_text_and_images, normalize_image_ref, resolve_file_blocks
from runtime.tools.file_cleanup import get_file_cleanup_manager
from runtime.tools.tool_registry import ensure_parameters_schema


def _resolve_file_ids_in_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    file_ids: list[str] = []
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        return payload, file_ids
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        new_content: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                new_content.append(block)
                continue
            if block.get("type") == "file" and "file_id" in block:
                fid = block["file_id"]
                file_ids.append(fid)
                resolved = resolve_file_blocks([fid], "generic")
                new_content.extend(resolved)
            elif block.get("type") == "file_id":
                fid = block["file_id"]
                file_ids.append(fid)
                resolved = resolve_file_blocks([fid], "generic")
                new_content.extend(resolved)
            else:
                new_content.append(block)
        msg["content"] = new_content
    return payload, file_ids


@dataclass
class StreamResult:
    iterator: Iterable[dict[str, Any] | str]
    adapter: Any = None


_UNCONFIGURED_PROVIDER_PATTERNS = (
    "is not configured",
    "not configured",
    "no api key",
    "missing api key",
    "api key not",
    "unknown provider",
    "unsupported provider",
    "no such provider",
)


def _is_unconfigured_provider(exc: BaseException) -> bool:
    """True when the provider could not be built at all (no credential, unknown provider)."""
    text = str(exc).lower()
    return any(pattern in text for pattern in _UNCONFIGURED_PROVIDER_PATTERNS)


def _unconfigured_provider_code(exc: BaseException) -> str:
    text = str(exc).lower()
    if "key" in text:
        return "authentication_error"
    return "provider_error"


class RouterService:
    def __init__(self) -> None:
        self.registry = settings.model_registry()
        self._registry_mtime = model_registry_store.models_mtime()

    def _ensure_registry(self) -> None:
        current = model_registry_store.models_mtime()
        if current != getattr(self, "_registry_mtime", None):
            self.registry = settings.model_registry()
            self._registry_mtime = current

    def list_models(self) -> dict[str, Any]:
        self._ensure_registry()
        registry_models = model_registry_store.get_models()
        # If the same name appears with different providers, disambiguate by prefixing provider/
        name_to_providers: dict[str, set[str]] = {}
        for model in registry_models:
            name_to_providers.setdefault(str(model.get("name", "")), set()).add(str(model.get("provider", "")))
        models = []
        for model in registry_models:
            name = model["name"]
            provider = model.get("provider", "ollama")
            if len(name_to_providers.get(name, {provider})) > 1:
                model_id = f"{provider}/{name}"
            else:
                model_id = name
            models.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": provider,
                    "metadata": {
                        "name": name,
                        "provider": provider,
                        "worker_ports": model.get("worker_ports", []),
                        "worker_bindings": model.get("worker_bindings", []),
                        "capabilities": model.get("capabilities", []),
                        "context_length": model.get("context_length"),
                        "context_window": model.get("context_length"),
                        "max_output_tokens": model.get("max_output_tokens"),
                        "max_completion_tokens": model.get("max_output_tokens"),
                    },
                }
            )
        alias_prefix = settings.model_alias_prefix()
        for alias, target in settings.model_alias_entries().items():
            model_id = f"{alias_prefix}/{alias}" if alias_prefix else alias
            models.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "alias",
                    "metadata": {
                        "target": target,
                        "capabilities": self._capabilities_for_model(target),
                    },
                }
            )
        return {"object": "list", "data": models}

    def _inject_web_search(self, payload: dict[str, Any]) -> None:
        if not settings.web_tools_auto_search:
            return
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return
        tools = payload.get("tools")
        if isinstance(tools, list):
            for t in tools:
                fn = t.get("function", {}) if isinstance(t, dict) else {}
                if fn.get("name") in ("web_search", "web_fetch"):
                    return
        query = extract_search_query(latest_user_text(payload))
        if not query:
            return
        try:
            results = run_web_search(query, settings.web_search_max_results, settings.web_tool_timeout_s)
            if not results:
                return
            now = datetime.now(UTC).strftime("%Y-%m-%d")
            lines = [
                f"Today's date: {now}",
                f"Web search results for: {query}",
                "",
            ]
            for i, r in enumerate(results, 1):
                lines.append(f"{i}. {r['title']}\n   URL: {r['url']}")
            lines.extend([
                "",
                "Answer the user's question based on the web search results above.",
                "Include the source URL when you reference information from a result.",
            ])
            context = "\n".join(lines)
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "system":
                    msg["content"] = context + "\n\n" + str(msg.get("content", ""))
                    return
            messages.insert(0, {"role": "system", "content": context})
        except Exception as exc:
            logger.warning("Auto web search failed: %s", exc)

    def handle_chat(self, payload: dict[str, Any], user_id: int | None = None, api_key_id: int | None = None) -> dict[str, Any]:
        self._ensure_registry()
        self._inject_web_search(payload)
        inject_rag_context(payload)
        prepared_payload = self._apply_generation_defaults(payload)
        prepared_payload, file_ids = _resolve_file_ids_in_payload(prepared_payload)
        request_id = f"req_{uuid.uuid4().hex[:24]}"
        if file_ids:
            cleanup_mgr = get_file_cleanup_manager()
            cleanup_mgr.set_current_request(request_id)
            for fid in file_ids:
                cleanup_mgr.track_current(fid)
        if self._is_async_requested(prepared_payload):
            return self._enqueue_async_task("/v1/chat/completions", prepared_payload)
        if settings.debug_responses:
            raw_tools = payload.get("tools", [])
            if isinstance(raw_tools, list):
                for t in raw_tools:
                    logger.info("handle_chat RAW tool from OpenCode: type=%s keys=%s",
                        t.get("type", "?") if isinstance(t, dict) else "?",
                        list(t.keys()) if isinstance(t, dict) else "?",
                    )
        provider, worker = self._resolve_provider_and_worker(prepared_payload, allow_queue=True)
        effective_payload = self._normalize_payload_for_provider(prepared_payload, provider, worker)
        if settings.debug_responses:
            tools = effective_payload.get("tools", [])
            if isinstance(tools, list):
                for t in tools:
                    fn = t.get("function", {}) if isinstance(t, dict) else {}
                    logger.info("handle_chat tool def: name=%s strict=%s params_keys=%s",
                        fn.get("name", "?"),
                        fn.get("strict"),
                        list(fn.get("parameters", {}).keys()) if isinstance(fn.get("parameters"), dict) else "?",
                    )
        started = time.perf_counter()
        error = False
        error_code = ""
        try:
            adapter = self._adapter(provider, worker)
            response = adapter.chat(effective_payload)
            response = apply_structured_output(effective_payload, response, adapter)
            if settings.debug_responses:
                choices = response.get("choices", [])
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message", {})
                    tcs = msg.get("tool_calls", [])
                    logger.info("handle_chat response: model=%s tools=%d finish=%s",
                        response.get("model", "?"),
                        len(tcs) if isinstance(tcs, list) else 0,
                        choices[0].get("finish_reason", ""),
                    )
                    if isinstance(tcs, list):
                        for tc in tcs:
                            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                            logger.info("handle_chat tool_call: id=%s name=%s args=%s",
                                tc.get("id", "?"),
                                fn.get("name", "?"),
                                fn.get("arguments", "?"),
                            )
            usage = response.get("usage") or {}
            self._record_metrics(
                model=effective_payload.get("model", ""),
                provider=provider,
                endpoint="/v1/chat/completions",
                streaming=False,
                duration_ms=(time.perf_counter() - started) * 1000,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                user_id=user_id,
                api_key_id=api_key_id,
                success=True,
            )
            return response
        except ProviderError as exc:
            error = True
            error_code = getattr(exc, "code", "") or self._classify_error_text(str(exc))
            # Inter-provider failover: try each configured provider_fallbacks entry
            # before falling through to local ollama.
            fb_providers = settings.provider_fallbacks_for(
                str(payload.get("model", "")),
            ) if provider in ("openai", "gemini", "nvidia_nim", "ollama_cloud") or is_custom_provider(provider) else []
            for fb_provider in fb_providers:
                if not self._should_fallback_provider_error(exc):
                    break
                fb_pool = _cloud_pool(fb_provider)
                if fb_pool is None:
                    logger.debug("provider_fallback %s has no credential pool; skipping", fb_provider)
                    continue
                fb_payload = dict(effective_payload)
                try:
                    fb_response = fb_pool.chat(fb_payload)
                    fb_usage = fb_response.get("usage") or {}
                    self._record_metrics(
                        model=fb_payload.get("model", ""),
                        provider=fb_provider,
                        endpoint="/v1/chat/completions",
                        streaming=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=fb_usage.get("prompt_tokens", 0),
                        output_tokens=fb_usage.get("completion_tokens", 0),
                        success=True,
                    )
                    model_fallback_recorder.record(
                        requested_model=str(payload.get("model", "")),
                        served_model=str(fb_payload.get("model", "")),
                        reason=REASON_PROVIDER_FALLBACK,
                        provider=fb_provider,
                        worker=str(getattr(fb_pool, "provider_name", fb_provider)),
                        detail=f"primary {provider} failed: {error_code}",
                    )
                    return fb_response
                except ProviderError as fb_exc:
                    logger.warning(
                        "provider_fallback %s failed: %s; trying next",
                        fb_provider, fb_exc,
                    )
            fallback = self._local_ollama_fallback(prepared_payload) if provider != "ollama" else None
            if fallback is not None and self._should_fallback_provider_error(exc):
                self._finalize_request(
                    endpoint="/v1/chat/completions",
                    payload=effective_payload,
                    provider=provider,
                    worker=worker,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=True,
                    error_code=error_code,
                )
                fallback_payload, fallback_worker = fallback
                self._record_default_model_fallback(prepared_payload, fallback_payload, provider, error_code, fallback_worker)
                provider = str((fallback_worker or {}).get("provider") or "ollama")
                worker = fallback_worker
                effective_payload = fallback_payload
                error = False
                error_code = ""
                try:
                    adapter_instance = self._adapter(provider, worker)
                    fallback_response = adapter_instance.chat(effective_payload)
                    fallback_usage = fallback_response.get("usage") or {}
                    self._record_metrics(
                        model=effective_payload.get("model", ""),
                        provider=provider,
                        endpoint="/v1/chat/completions",
                        streaming=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=fallback_usage.get("prompt_tokens", 0),
                        output_tokens=fallback_usage.get("completion_tokens", 0),
                        success=True,
                    )
                    return fallback_response
                except ProviderError as fallback_exc:
                    error = True
                    error_code = getattr(fallback_exc, "code", "") or self._classify_error_text(str(fallback_exc))
                    self._record_metrics(
                        model=effective_payload.get("model", ""),
                        provider=provider,
                        endpoint="/v1/chat/completions",
                        streaming=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        success=False,
                        error=str(fallback_exc)[:200],
                    )
                    raise self._provider_http_error(fallback_exc, code=error_code) from fallback_exc
            self._record_metrics(
                model=effective_payload.get("model", ""),
                provider=provider,
                endpoint="/v1/chat/completions",
                streaming=False,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=False,
                error=str(exc)[:200],
            )
            raise self._provider_http_error(exc, code=error_code) from exc
        except requests.Timeout as exc:
            error = True
            error_code = "provider_timeout"
            fallback = self._local_ollama_fallback(prepared_payload) if provider != "ollama" else None
            if fallback is not None:
                self._finalize_request(
                    endpoint="/v1/chat/completions",
                    payload=effective_payload,
                    provider=provider,
                    worker=worker,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=True,
                    error_code=error_code,
                )
                fallback_payload, fallback_worker = fallback
                self._record_default_model_fallback(prepared_payload, fallback_payload, provider, error_code, fallback_worker)
                provider = str((fallback_worker or {}).get("provider") or "ollama")
                worker = fallback_worker
                effective_payload = fallback_payload
                error = False
                error_code = ""
                try:
                    adapter_instance = self._adapter(provider, worker)
                    fallback_response = adapter_instance.chat(effective_payload)
                    fallback_usage = fallback_response.get("usage") or {}
                    self._record_metrics(
                        model=effective_payload.get("model", ""),
                        provider=provider,
                        endpoint="/v1/chat/completions",
                        streaming=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=fallback_usage.get("prompt_tokens", 0),
                        output_tokens=fallback_usage.get("completion_tokens", 0),
                        success=True,
                    )
                    return fallback_response
                except ProviderError as fallback_exc:
                    error = True
                    error_code = getattr(fallback_exc, "code", "") or self._classify_error_text(str(fallback_exc))
                    self._record_metrics(
                        model=effective_payload.get("model", ""),
                        provider=provider,
                        endpoint="/v1/chat/completions",
                        streaming=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        success=False,
                        error=str(fallback_exc)[:200],
                    )
                    raise self._provider_http_error(fallback_exc, code=error_code) from fallback_exc
            self._record_metrics(
                model=effective_payload.get("model", ""),
                provider=provider,
                endpoint="/v1/chat/completions",
                streaming=False,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=False,
                error=str(exc)[:200],
            )
            raise self._as_http_error(status_code=504, code=error_code, message=str(exc)) from exc
        except requests.RequestException as exc:
            error = True
            error_code = "provider_unreachable"
            self._record_metrics(
                model=effective_payload.get("model", ""),
                provider=provider,
                endpoint="/v1/chat/completions",
                streaming=False,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=False,
                error=str(exc)[:200],
            )
            raise self._as_http_error(status_code=502, code=error_code, message=str(exc)) from exc
        finally:
            self._finalize_request(
                endpoint="/v1/chat/completions",
                payload=effective_payload,
                provider=provider,
                worker=worker,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=error,
                error_code=error_code,
            )
            if file_ids:
                get_file_cleanup_manager().cleanup_request(request_id)

    def handle_streaming_chat(self, payload: dict[str, Any], user_id: int | None = None, api_key_id: int | None = None) -> StreamResult:
        self._ensure_registry()
        self._inject_web_search(payload)
        prepared_payload = self._apply_generation_defaults(payload)
        prepared_payload, file_ids = _resolve_file_ids_in_payload(prepared_payload)
        request_id = f"req_{uuid.uuid4().hex[:24]}"
        if file_ids:
            cleanup_mgr = get_file_cleanup_manager()
            cleanup_mgr.set_current_request(request_id)
            for fid in file_ids:
                cleanup_mgr.track_current(fid)
        provider, worker = self._resolve_provider_and_worker(prepared_payload, allow_queue=True)
        effective_payload = self._normalize_payload_for_provider(prepared_payload, provider, worker)
        adapter: Any = None
        construction_error: ProviderError | None = None
        try:
            adapter = self._adapter(provider, worker)
        except ProviderError as exc:
            construction_error = exc
        if adapter is not None and provider == "ollama" and not adapter.is_available():
            fallback = self._alternate_ollama_fallback(
                effective_payload,
                excluded_base_url=str((worker or {}).get("base_url", "")),
            )
            if fallback is not None:
                effective_payload, worker = fallback
                adapter = self._adapter("ollama", worker)
                self._trace_responses(
                    "chat.stream.circuit_fallback",
                    provider="ollama",
                    worker=worker,
                    effective_payload=effective_payload,
                )
        started = time.perf_counter()
        state = {"provider": provider, "worker": worker, "payload": effective_payload}

        def wrapped() -> Iterable[dict[str, Any] | str]:
            error = False
            error_code = ""
            last_chunk = None
            try:
                if adapter is None:
                    raise construction_error
                for item in adapter.stream(effective_payload):
                    if isinstance(item, dict):
                        last_chunk = item
                    yield item
            except ProviderError as exc:
                error = True
                error_code = getattr(exc, "code", "") or self._classify_error_text(str(exc))
                # Inter-provider failover (streaming): try each configured
                # provider_fallbacks entry before falling through to local ollama.
                fb_providers = settings.provider_fallbacks_for(
                    str(payload.get("model", "")),
                ) if provider in ("openai", "gemini", "nvidia_nim", "ollama_cloud") or is_custom_provider(provider) else []
                fb_yielded = False
                for fb_provider in fb_providers:
                    if not self._should_fallback_provider_error(exc):
                        break
                    fb_pool = _cloud_pool(fb_provider)
                    if fb_pool is None:
                        logger.debug("provider_fallback %s has no credential pool; skipping", fb_provider)
                        continue
                    fb_payload = dict(effective_payload)
                    try:
                        model_fallback_recorder.record(
                            requested_model=str(payload.get("model", "")),
                            served_model=str(fb_payload.get("model", "")),
                            reason=REASON_PROVIDER_FALLBACK,
                            provider=fb_provider,
                            worker=str(getattr(fb_pool, "provider_name", fb_provider)),
                            detail=f"primary {provider} failed (streaming): {error_code}",
                        )
                        yield from fb_pool.stream(fb_payload)
                        fb_yielded = True
                        error = False
                        error_code = ""
                        break
                    except ProviderError as fb_exc:
                        logger.warning(
                            "provider_fallback %s failed (streaming): %s; trying next",
                            fb_provider, fb_exc,
                        )
                if not fb_yielded:
                    fallback = self._local_ollama_fallback(prepared_payload) if provider != "ollama" else None
                else:
                    fallback = None
                if fallback is not None and self._should_fallback_provider_error(exc):
                    self._finalize_request(
                        endpoint="/v1/chat/completions",
                        payload=effective_payload,
                        provider=provider,
                        worker=worker,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        error=True,
                        error_code=error_code,
                    )
                    fallback_payload, fallback_worker = fallback
                    self._record_default_model_fallback(prepared_payload, fallback_payload, provider, error_code, fallback_worker)
                    state["provider"] = str((fallback_worker or {}).get("provider") or "ollama")
                    state["worker"] = fallback_worker
                    state["payload"] = fallback_payload
                    error = False
                    error_code = ""
                    try:
                        yield from self._adapter(state["provider"], fallback_worker).stream(fallback_payload)
                    except ProviderError as fallback_exc:
                        error = True
                        self._record_metrics(
                            model=state["payload"].get("model", ""),
                            provider=str(state["provider"]),
                            endpoint="/v1/chat/completions",
                            streaming=True,
                            duration_ms=(time.perf_counter() - started) * 1000,
                            success=False,
                            error=str(fallback_exc)[:200],
                        )
                        if last_chunk is None:
                            yield {
                                "error": {
                                    "message": str(fallback_exc),
                                    "type": "provider_error",
                                    "code": getattr(fallback_exc, "code", "") or self._classify_error_text(str(fallback_exc)),
                                }
                            }
                        yield "[DONE]"
                        return
                error_type = "rate_limit_error" if getattr(exc, "status_code", None) == 429 else "provider_error"
                payload_err = {"message": str(exc), "type": error_type, "code": error_code}
                retry_after = getattr(exc, "retry_after", None)
                if retry_after:
                    payload_err["retry_after"] = retry_after
                self._record_metrics(
                    model=state["payload"].get("model", ""),
                    provider=str(state["provider"]),
                    endpoint="/v1/chat/completions",
                    streaming=True,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    success=False,
                    error=str(exc)[:200],
                )
                yield {"error": payload_err}
                yield "[DONE]"
            except requests.Timeout as exc:
                error = True
                error_code = "provider_timeout"
                fallback = self._local_ollama_fallback(prepared_payload) if provider != "ollama" else None
                if fallback is not None:
                    self._finalize_request(
                        endpoint="/v1/chat/completions",
                        payload=effective_payload,
                        provider=provider,
                        worker=worker,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        error=True,
                        error_code=error_code,
                    )
                    fallback_payload, fallback_worker = fallback
                    self._record_default_model_fallback(prepared_payload, fallback_payload, provider, error_code, fallback_worker)
                    state["provider"] = str((fallback_worker or {}).get("provider") or "ollama")
                    state["worker"] = fallback_worker
                    state["payload"] = fallback_payload
                    error = False
                    error_code = ""
                    try:
                        yield from self._adapter(state["provider"], fallback_worker).stream(fallback_payload)
                    except ProviderError as fallback_exc:
                        error = True
                        self._record_metrics(
                            model=state["payload"].get("model", ""),
                            provider=str(state["provider"]),
                            endpoint="/v1/chat/completions",
                            streaming=True,
                            duration_ms=(time.perf_counter() - started) * 1000,
                            success=False,
                            error=str(fallback_exc)[:200],
                        )
                        if last_chunk is None:
                            yield {
                                "error": {
                                    "message": str(fallback_exc),
                                    "type": "provider_error",
                                    "code": getattr(fallback_exc, "code", "") or self._classify_error_text(str(fallback_exc)),
                                }
                            }
                        yield "[DONE]"
                        return
                self._record_metrics(
                    model=state["payload"].get("model", ""),
                    provider=str(state["provider"]),
                    endpoint="/v1/chat/completions",
                    streaming=True,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    success=False,
                    error=str(exc)[:200],
                )
                yield {"error": {"message": str(exc), "type": "provider_timeout", "code": error_code}}
                yield "[DONE]"
            except requests.RequestException as exc:
                error = True
                error_code = "provider_unreachable"
                self._record_metrics(
                    model=state["payload"].get("model", ""),
                    provider=str(state["provider"]),
                    endpoint="/v1/chat/completions",
                    streaming=True,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    success=False,
                    error=str(exc)[:200],
                )
                yield {"error": {"message": str(exc), "type": "provider_unreachable", "code": error_code}}
                yield "[DONE]"
            finally:
                self._finalize_request(
                    endpoint="/v1/chat/completions",
                    payload=state["payload"],
                    provider=str(state["provider"]),
                    worker=state["worker"],
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=error,
                    error_code=error_code,
                )
                if file_ids:
                    get_file_cleanup_manager().cleanup_request(request_id)
                if not error:
                    pt = 0
                    ct = 0
                    if isinstance(last_chunk, dict):
                        usage = last_chunk.get("usage") or {}
                        pt = usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0)
                        ct = usage.get("completion_tokens", 0) or usage.get("output_tokens", 0)
                    self._record_metrics(
                        model=state["payload"].get("model", ""),
                        provider=str(state["provider"]),
                        endpoint="/v1/chat/completions",
                        streaming=True,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=pt,
                        output_tokens=ct,
                        user_id=user_id,
                        api_key_id=api_key_id,
                        success=True,
                    )

        return StreamResult(iterator=wrapped(), adapter=adapter)


    def handle_responses(self, payload: dict[str, Any], user_id: int | None = None, api_key_id: int | None = None) -> dict[str, Any]:
        self._ensure_registry()
        from runtime.responses.response_models import ResponseObject, ResponseStatus
        from runtime.responses.input_converter import responses_input_to_messages
        from runtime.responses.output_converter import chat_completion_to_response, error_response
        from runtime.responses.response_runtime import response_runtime

        inject_rag_context(payload)
        prepared_payload = self._apply_generation_defaults(payload)
        if self._is_async_requested(prepared_payload):
            return self._enqueue_async_task("/v1/responses", prepared_payload)

        response_id = f"resp_{uuid.uuid4().hex[:24]}"
        model = str(payload.get("model", ""))
        instructions = str(payload.get("instructions", ""))
        previous_response_id = str(payload.get("previous_response_id", ""))
        metadata = payload.get("metadata", {})
        store = bool(payload.get("store", True))
        input_value = payload.get("input", "")
        stream = payload.get("stream", False)

        messages = responses_input_to_messages(
            input_value,
            instructions=instructions,
            truncation=str(payload.get("truncation") or "auto"),
        )
        messages = self._extend_with_previous_response(messages, previous_response_id)
        self._trace_responses(
            "input_converted",
            response_id=response_id,
            payload=payload,
            messages=messages,
        )

        chat_payload = dict(payload)
        chat_payload["messages"] = messages
        chat_payload.pop("input", None)
        chat_payload.pop("instructions", None)
        chat_payload.pop("previous_response_id", None)
        chat_payload.pop("store", None)
        chat_payload.pop("stream", None)
        chat_payload.pop("truncation", None)

        provider, worker = self._resolve_provider_and_worker(chat_payload, allow_queue=True)
        self._trace_responses(
            "route_selected",
            response_id=response_id,
            provider=provider,
            worker=worker,
            effective_payload=chat_payload,
        )

        original_payload = self._responses_native_payload(payload)
        original_payload.pop("stream", None)
        effective_payload = self._normalize_payload_for_provider(chat_payload, provider, worker)
        started = time.perf_counter()
        error = False
        error_code = ""
        try:
            adapter_instance = self._adapter(provider, worker)
            if provider == "openai":
                if "tools" in original_payload:
                    original_payload["tools"] = self._ensure_openai_tools(original_payload["tools"])
                    original_payload["tools"] = self._filter_openai_tools(original_payload["tools"])
                if "tool_choice" in original_payload:
                    original_payload["tool_choice"] = self._normalize_tool_choice(
                        original_payload.get("tool_choice"), original_payload.get("tools")
                    )
                    if original_payload["tool_choice"] is None:
                        original_payload.pop("tool_choice")
                result = adapter_instance.responses(original_payload)
                if store:
                    from runtime.responses.response_models import ResponseObject
                    from runtime.responses.response_models import ResponseUsage
                    resp = ResponseObject(
                        id=result.get("id", response_id),
                        model=result.get("model", model),
                        status=ResponseStatus(result.get("status", "completed")),
                        instructions=instructions,
                        previous_response_id=previous_response_id,
                        metadata=metadata,
                    )
                    usage_data = result.get("usage", {})
                    resp.usage = ResponseUsage(
                        input_tokens=usage_data.get("input_tokens", 0),
                        output_tokens=usage_data.get("output_tokens", 0),
                        total_tokens=usage_data.get("total_tokens", 0),
                    )
                    output_items = result.get("output", [])
                    from runtime.responses.response_models import OutputItem
                    for oi in output_items:
                        item = OutputItem(
                            id=oi.get("id", f"item_{uuid.uuid4().hex[:16]}"),
                            role=oi.get("role", "assistant"),
                        )
                        item.type = oi.get("type", "message")
                        content_parts = oi.get("content", [])
                        from runtime.responses.response_models import ContentPart, ContentPartType
                        for cp in content_parts:
                            part = ContentPart(
                                type=ContentPartType.OUTPUT_TEXT,
                                text=cp.get("text", cp.get("refusal", "")),
                            )
                            item.content.append(part)
                        if oi.get("type") == "tool_call":
                            item.tool_call_id = oi.get("tool_call_id", "")
                            item.tool_name = oi.get("tool_name", "")
                            item.arguments = oi.get("arguments", "")
                        resp.output.append(item)
                    response_runtime.register(resp)
                usage_data = result.get("usage", {})
                self._record_metrics(
                    model=model,
                    provider=provider,
                    endpoint="/v1/responses",
                    streaming=False,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    input_tokens=usage_data.get("input_tokens", 0),
                    output_tokens=usage_data.get("output_tokens", 0),
                    user_id=user_id,
                    api_key_id=api_key_id,
                    success=True,
                )
                return result
            else:
                tools = self._ensure_openai_tools(payload.get("tools") or [])
                if provider == "openai" or is_custom_provider(provider):
                    tools = self._filter_openai_tools(tools)
                max_turns = int(payload.get("max_turns", self._resolve_max_turns()))
                parallel_tool_calls = payload.get("parallel_tool_calls", True)

                if tools and provider != "openai":
                    from runtime.responses.tool_loop import responses_tool_loop
                    loop = responses_tool_loop
                    if max_turns != loop._max_turns or parallel_tool_calls != loop._parallel_tool_calls:
                        loop = responses_tool_loop.__class__(
                            max_turns=max_turns,
                            parallel_tool_calls=parallel_tool_calls,
                        )
                    response_object, _ = loop.run_with_client_tools(
                        adapter=adapter_instance,
                        chat_payload=effective_payload,
                        tools=tools,
                        instructions=instructions,
                        response_id=response_id,
                        model=model,
                        previous_response_id=previous_response_id,
                        metadata=metadata,
                        input_value=input_value,
                    )
                    usage = self._usage_dict(getattr(response_object, "usage", None))
                    self._record_metrics(
                        model=model,
                        provider=provider,
                        endpoint="/v1/responses",
                        streaming=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=usage.get("input_tokens", usage.get("prompt_tokens", 0)),
                        output_tokens=usage.get("output_tokens", usage.get("completion_tokens", 0)),
                        user_id=user_id,
                        api_key_id=api_key_id,
                        success=True,
                    )
                    if store:
                        response_runtime.register(response_object)
                    return response_object.to_dict()
                else:
                    completion = adapter_instance.chat(effective_payload)
                    self._trace_responses(
                        "provider_completion",
                        response_id=response_id,
                        provider=provider,
                        completion=completion,
                    )
                    usage = completion.get("usage") or {}
                    self._record_metrics(
                        model=effective_payload.get("model", ""),
                        provider=provider,
                        endpoint="/v1/responses",
                        streaming=False,
                        duration_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=usage.get("prompt_tokens", 0),
                        output_tokens=usage.get("completion_tokens", 0),
                        user_id=user_id,
                        api_key_id=api_key_id,
                        success=True,
                    )
                    response = chat_completion_to_response(
                        completion=completion,
                        model=model,
                        response_id=response_id,
                        instructions=instructions,
                        previous_response_id=previous_response_id,
                        metadata=metadata,
                    )
                    if store:
                        response_runtime.register(response)
                    self._trace_responses(
                        "response_converted",
                        response_id=response_id,
                        response=response,
                    )
                    return response.to_dict()
        except ProviderError as exc:
            error = True
            error_code = getattr(exc, "code", "") or self._classify_error_text(str(exc))
            fallback = self._local_ollama_fallback(prepared_payload) if provider != "ollama" else None
            if fallback is not None and self._should_fallback_provider_error(exc):
                self._finalize_request(
                    endpoint="/v1/responses",
                    payload=effective_payload,
                    provider=provider,
                    worker=worker,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=True,
                    error_code=error_code,
                )
                fallback_payload, fallback_worker = fallback
                self._record_default_model_fallback(prepared_payload, fallback_payload, provider, error_code, fallback_worker)
                provider = str((fallback_worker or {}).get("provider") or "ollama")
                worker = fallback_worker
                effective_payload = fallback_payload
                model = str(fallback_payload.get("model") or model)
                error = False
                error_code = ""
                try:
                    adapter_instance = self._adapter(provider, worker)
                    completion = adapter_instance.chat(effective_payload)
                    response = chat_completion_to_response(
                        completion=completion,
                        model=model,
                        response_id=response_id,
                    )
                    if store:
                        response_runtime.register(response)
                    return response.to_dict()
                except ProviderError as fallback_exc:
                    error = True
                    error_code = getattr(fallback_exc, "code", "") or self._classify_error_text(str(fallback_exc))
                    err_resp = error_response(model, str(fallback_exc), error_code, response_id)
                    if store:
                        response_runtime.register(err_resp)
                    return err_resp.to_dict()
            err_resp = error_response(model, str(exc), error_code, response_id)
            if store:
                response_runtime.register(err_resp)
            self._record_metrics(
                model=model,
                provider=provider,
                endpoint="/v1/responses",
                streaming=False,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=False,
                error=str(exc)[:200],
            )
            raise self._provider_http_error(exc, code=error_code) from exc
        except requests.Timeout as exc:
            error = True
            error_code = "provider_timeout"
            fallback = self._local_ollama_fallback(prepared_payload) if provider != "ollama" else None
            if fallback is not None:
                self._finalize_request(
                    endpoint="/v1/responses",
                    payload=effective_payload,
                    provider=provider,
                    worker=worker,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=True,
                    error_code=error_code,
                )
                fallback_payload, fallback_worker = fallback
                self._record_default_model_fallback(prepared_payload, fallback_payload, provider, error_code, fallback_worker)
                provider = str((fallback_worker or {}).get("provider") or "ollama")
                worker = fallback_worker
                effective_payload = fallback_payload
                model = str(fallback_payload.get("model") or model)
                error = False
                error_code = ""
                try:
                    adapter_instance = self._adapter(provider, worker)
                    completion = adapter_instance.chat(effective_payload)
                    response = chat_completion_to_response(completion=completion, model=model, response_id=response_id)
                    if store:
                        response_runtime.register(response)
                    return response.to_dict()
                except ProviderError as fallback_exc:
                    error = True
                    error_code = getattr(fallback_exc, "code", "") or self._classify_error_text(str(fallback_exc))
                    err_resp = error_response(model, str(fallback_exc), error_code, response_id)
                    if store:
                        response_runtime.register(err_resp)
                    return err_resp.to_dict()
            self._record_metrics(
                model=model,
                provider=provider,
                endpoint="/v1/responses",
                streaming=False,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=False,
                error=str(exc)[:200],
            )
            raise self._as_http_error(status_code=504, code=error_code, message=str(exc)) from exc
        except requests.RequestException as exc:
            error = True
            error_code = "provider_unreachable"
            self._record_metrics(
                model=model,
                provider=provider,
                endpoint="/v1/responses",
                streaming=False,
                duration_ms=(time.perf_counter() - started) * 1000,
                success=False,
                error=str(exc)[:200],
            )
            raise self._as_http_error(status_code=502, code=error_code, message=str(exc)) from exc
        finally:
            self._finalize_request(
                endpoint="/v1/responses",
                payload=effective_payload,
                provider=provider,
                worker=worker,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=error,
                error_code=error_code,
            )

    def handle_streaming_responses(
        self,
        payload: dict[str, Any],
        user_id: int | None = None,
        api_key_id: int | None = None,
        stream_adapter_ref: list[Any] | None = None,
    ) -> Iterable[str]:
        self._ensure_registry()
        from runtime.responses.input_converter import responses_input_to_messages
        from runtime.responses.output_converter import response_created_at, response_usage
        from runtime.responses.response_stream import wrap_streaming_chunks, response_stream_encoder
        from runtime.responses.response_runtime import response_runtime

        response_id = f"resp_{uuid.uuid4().hex[:24]}"
        model = str(payload.get("model", ""))
        instructions = str(payload.get("instructions", ""))
        previous_response_id = str(payload.get("previous_response_id", ""))
        metadata = payload.get("metadata", {})
        input_value = payload.get("input", "")
        messages = responses_input_to_messages(
            input_value,
            instructions=instructions,
            truncation=str(payload.get("truncation") or "auto"),
        )
        messages = self._extend_with_previous_response(messages, previous_response_id)
        self._trace_responses(
            "stream.input_converted",
            response_id=response_id,
            payload=payload,
            messages=messages,
        )

        chat_payload = dict(payload)
        chat_payload["messages"] = messages
        chat_payload.pop("input", None)
        chat_payload.pop("instructions", None)
        chat_payload.pop("previous_response_id", None)
        chat_payload.pop("store", None)
        chat_payload.pop("stream", None)
        chat_payload.pop("truncation", None)
        chat_payload = self._apply_generation_defaults(chat_payload)

        provider, worker = self._resolve_provider_and_worker(chat_payload, allow_queue=True)
        effective_payload = self._normalize_payload_for_provider(chat_payload, provider, worker)
        started = time.perf_counter()
        self._trace_responses(
            "stream.request_raw",
            response_id=response_id,
            provider=provider,
            worker=worker,
            effective_payload=chat_payload,
        )
        self._trace_responses(
            "stream.route_selected",
            response_id=response_id,
            provider=provider,
            worker=worker,
            effective_payload=effective_payload,
        )
        outer_state: dict[str, Any] = {"provider": provider, "worker": worker, "payload": effective_payload}
        last_chunk_ref: list[dict[str, Any] | None] = [None]
        streamed_text: list[str] = []
        streamed_tool_calls: dict[int, dict[str, Any]] = {}
        streamed_finish: list[str] = []
        store_streamed = payload.get("store", True) is not False

        def _set_stream_adapter(adapter: Any) -> None:
            if stream_adapter_ref is not None:
                stream_adapter_ref[:] = [adapter]

        def _with_tracking(raw_chunks) -> Iterable[dict[str, Any] | str]:
            nonlocal last_chunk_ref
            for chunk in raw_chunks:
                if isinstance(chunk, dict):
                    last_chunk_ref[0] = chunk
                    for choice in chunk.get("choices") or []:
                        if not isinstance(choice, dict):
                            continue
                        if choice.get("finish_reason"):
                            streamed_finish.append(str(choice["finish_reason"]))
                        delta = choice.get("delta") or {}
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            streamed_text.append(piece)
                        for call in delta.get("tool_calls") or []:
                            if not isinstance(call, dict):
                                continue
                            slot = streamed_tool_calls.setdefault(int(call.get("index", 0)), {"id": "", "name": "", "arguments": ""})
                            if call.get("id"):
                                slot["id"] = str(call["id"])
                            function = call.get("function") or {}
                            if function.get("name"):
                                slot["name"] = str(function["name"])
                            if function.get("arguments"):
                                slot["arguments"] += str(function["arguments"])
                yield chunk

        def _finalize(error: bool, error_code: str = "") -> None:
            err_msg = error_code or ("provider_error" if error else "")
            self._finalize_request(
                endpoint="/v1/responses",
                payload=outer_state["payload"],
                provider=str(outer_state["provider"]),
                worker=outer_state["worker"],
                latency_ms=(time.perf_counter() - started) * 1000,
                error=error,
                error_code=err_msg,
            )

        def error_yield(exc: Exception, code: str = "server_error") -> Iterable[str]:
            self._trace_responses(
                "stream.failed",
                response_id=response_id,
                provider=outer_state["provider"],
                worker=outer_state["worker"],
                effective_payload=outer_state["payload"],
                error=str(exc),
            )
            yield response_stream_encoder.encode({
                "type": "response.failed",
                "data": {
                    "type": "response.failed",
                    "response": {
                        "id": response_id,
                        "object": "response",
                        "created_at": response_created_at(),
                        "model": model,
                        "status": "failed",
                        "usage": response_usage(outer_state.get("usage")),
                        "error": {"message": str(exc), "type": "server_error", "code": code},
                    },
                },
            })
            yield response_stream_encoder.encode_done()

        def stream_yield() -> Iterable[str]:
            stream_error = False
            stream_error_code = ""
            try:
                if outer_state["provider"] == "openai":
                    openai_payload = dict(outer_state["payload"])
                    openai_payload["stream"] = True
                    try:
                        adapter_instance = self._adapter(outer_state["provider"], outer_state["worker"])
                        _set_stream_adapter(adapter_instance)
                        raw_chunks = adapter_instance.stream(openai_payload)
                        yield from wrap_streaming_chunks(_with_tracking(raw_chunks), response_id, outer_state["payload"].get("model", model))
                        return
                    except ProviderError as exc:
                        fallback = self._local_ollama_fallback(chat_payload)
                        if fallback is None or not self._should_fallback_provider_error(exc):
                            stream_error = True
                            yield from error_yield(exc, self._classify_error_text(str(exc)))
                            return
                        effective_payload, worker = fallback
                        self._record_default_model_fallback(chat_payload, effective_payload, str(outer_state.get("provider", "")), getattr(exc, "code", "") or self._classify_error_text(str(exc)), worker)
                        outer_state["provider"] = str((worker or {}).get("provider") or "ollama")
                        outer_state["worker"] = worker
                        outer_state["payload"] = effective_payload
                        self._trace_responses(
                            "stream.openai_fallback",
                            response_id=response_id,
                            provider=outer_state["provider"],
                            worker=outer_state["worker"],
                            effective_payload=outer_state["payload"],
                            error=str(exc),
                        )

                tools = self._ensure_openai_tools(payload.get("tools") or [])
                adapter_instance = self._adapter(outer_state["provider"], outer_state["worker"])
                _set_stream_adapter(adapter_instance)
                if (
                    outer_state["provider"] == "ollama"
                    and not adapter_instance.is_available()
                ):
                    fallback = self._alternate_ollama_fallback(
                        outer_state["payload"],
                        excluded_base_url=str((outer_state["worker"] or {}).get("base_url", "")),
                    )
                    if fallback is not None:
                        self._finalize_request(
                            endpoint="/v1/responses",
                            payload=outer_state["payload"],
                            provider=str(outer_state["provider"]),
                            worker=outer_state["worker"],
                            latency_ms=(time.perf_counter() - started) * 1000,
                            error=True,
                            error_code="circuit_open",
                        )
                        effective_payload, worker = fallback
                        outer_state["worker"] = worker
                        outer_state["payload"] = effective_payload
                        self._adapter("ollama", worker)
                        _set_stream_adapter(adapter_instance)
                        self._trace_responses(
                            "stream.circuit_fallback",
                            response_id=response_id,
                            provider="ollama",
                            worker=worker,
                            effective_payload=effective_payload,
                        )
                if tools:
                    # Client-owned tools (such as Codex's filesystem/shell tools)
                    # must be returned to the client, not executed by AetherMesh.
                    raw_chunks = adapter_instance.stream(outer_state["payload"])
                    yield from wrap_streaming_chunks(_with_tracking(raw_chunks), response_id, outer_state["payload"].get("model", model))
                    return

                raw_chunks = adapter_instance.stream(outer_state["payload"])
                yield from wrap_streaming_chunks(_with_tracking(raw_chunks), response_id, outer_state["payload"].get("model", model))
            except Exception as exc:
                if _is_unconfigured_provider(exc):
                    fallback = self._local_ollama_fallback(chat_payload)
                    if fallback is not None:
                        effective_payload, worker = fallback
                        self._record_default_model_fallback(
                            chat_payload,
                            effective_payload,
                            str(outer_state.get("provider", "")),
                            _unconfigured_provider_code(exc),
                            worker,
                        )
                        outer_state["provider"] = str((worker or {}).get("provider") or "ollama")
                        outer_state["worker"] = worker
                        outer_state["payload"] = effective_payload
                        self._trace_responses(
                            "stream.default_model_fallback",
                            response_id=response_id,
                            provider=outer_state["provider"],
                            worker=worker,
                            effective_payload=effective_payload,
                            error=str(exc),
                        )
                        try:
                            fallback_adapter = self._adapter(outer_state["provider"], worker)
                            _set_stream_adapter(fallback_adapter)
                            raw_chunks = fallback_adapter.stream(effective_payload)
                            yield from wrap_streaming_chunks(_with_tracking(raw_chunks), response_id, effective_payload.get("model", model))
                        except Exception as fallback_exc:
                            stream_error = True
                            stream_error_code = self._classify_error_text(str(fallback_exc))
                            yield from error_yield(fallback_exc, self._classify_error_text(str(fallback_exc)))
                        return
                stream_error = True
                stream_error_code = self._classify_error_text(str(exc))
                yield from error_yield(exc)
            finally:
                _finalize(stream_error)
                if store_streamed and not stream_error:
                    self._register_streamed_response(
                        response_id=response_id,
                        model=model,
                        instructions=instructions,
                        previous_response_id=previous_response_id,
                        text="".join(streamed_text),
                        tool_calls=streamed_tool_calls,
                        finish_reason=streamed_finish[-1] if streamed_finish else "",
                        last_chunk=last_chunk_ref[0],
                    )
                pt = 0
                ct = 0
                last_chunk = last_chunk_ref[0]
                if isinstance(last_chunk, dict):
                    usage = last_chunk.get("usage") or {}
                    pt = usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0)
                    ct = usage.get("completion_tokens", 0) or usage.get("output_tokens", 0)
                self._record_metrics(
                    model=outer_state["payload"].get("model", model),
                    provider=str(outer_state["provider"]),
                    endpoint="/v1/responses",
                    streaming=True,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    input_tokens=pt,
                    output_tokens=ct,
                    user_id=user_id,
                    api_key_id=api_key_id,
                    success=not stream_error,
                    error=stream_error_code if stream_error else None,
                )

        return stream_yield()


    def _register_streamed_response(
        self,
        *,
        response_id: str,
        model: str,
        instructions: str,
        previous_response_id: str,
        text: str,
        tool_calls: dict[int, dict[str, Any]],
        finish_reason: str,
        last_chunk: dict[str, Any] | None,
    ) -> None:
        """Make a streamed response retrievable, as ``store: true`` promises."""
        from runtime.responses.response_runtime import response_runtime

        message: dict[str, Any] = {"role": "assistant", "content": text}
        if tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.get("id") or f"call_{response_id}_{index}",
                    "type": "function",
                    "function": {"name": call.get("name", ""), "arguments": call.get("arguments") or "{}"},
                }
                for index, call in sorted(tool_calls.items())
            ]
        completion = {
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or "stop"}],
            "usage": (last_chunk or {}).get("usage") or {},
        }
        try:
            response_runtime.from_completion(
                completion,
                model=model,
                response_id=response_id,
                instructions=instructions,
                previous_response_id=previous_response_id,
            )
        except Exception:
            logger.warning("could not store streamed response %s", response_id, exc_info=True)

    def get_response(self, response_id: str) -> dict[str, Any]:
        from runtime.responses.response_runtime import response_runtime
        resp = response_runtime.get(response_id)
        if not resp:
            raise self._as_http_error(status_code=404, code="not_found", message=f"Response {response_id} not found")
        return resp.to_dict()

    def delete_response(self, response_id: str) -> dict[str, Any]:
        from runtime.responses.response_runtime import response_runtime
        if response_runtime.delete(response_id):
            return {"id": response_id, "object": "response", "deleted": True}
        raise self._as_http_error(status_code=404, code="not_found", message=f"Response {response_id} not found")

    def update_response(self, response_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        from runtime.responses.response_runtime import response_runtime
        resp = response_runtime.get(response_id)
        if not resp:
            raise self._as_http_error(status_code=404, code="not_found", message=f"Response {response_id} not found")
        if "metadata" in payload:
            resp.metadata.update(payload["metadata"])
        if "instructions" in payload:
            resp.instructions = str(payload["instructions"])
        return resp.to_dict()

    def handle_embeddings(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._is_async_requested(payload):
            return self._enqueue_async_task("/v1/embeddings", payload)
        provider, worker = self._resolve_provider_and_worker(payload, allow_queue=True)
        started = time.perf_counter()
        error = False
        error_code = ""
        try:
            adapter = self._adapter(provider, worker)
            return adapter.embeddings(payload)
        except ProviderError as exc:
            error = True
            error_code = getattr(exc, "code", "") or self._classify_error_text(str(exc))
            raise self._provider_http_error(exc, code=error_code) from exc
        except requests.Timeout as exc:
            error = True
            error_code = "provider_timeout"
            raise self._as_http_error(status_code=504, code=error_code, message=str(exc)) from exc
        except requests.RequestException as exc:
            error = True
            error_code = "provider_unreachable"
            raise self._as_http_error(status_code=502, code=error_code, message=str(exc)) from exc
        finally:
            self._finalize_request(
                endpoint="/v1/embeddings",
                payload=payload,
                provider=provider,
                worker=worker,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=error,
                error_code=error_code,
            )

    def handle_rerank(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._is_async_requested(payload):
            return self._enqueue_async_task("/v1/rerank", payload)
        provider, worker = self._resolve_provider_and_worker(payload, allow_queue=True)
        started = time.perf_counter()
        error = False
        error_code = ""
        try:
            adapter = self._adapter(provider, worker)
            return adapter.rerank(payload)
        except ProviderError as exc:
            error = True
            error_code = getattr(exc, "code", "") or self._classify_error_text(str(exc))
            raise self._provider_http_error(exc, code=error_code) from exc
        except requests.Timeout as exc:
            error = True
            error_code = "provider_timeout"
            raise self._as_http_error(status_code=504, code=error_code, message=str(exc)) from exc
        except requests.RequestException as exc:
            error = True
            error_code = "provider_unreachable"
            raise self._as_http_error(status_code=502, code=error_code, message=str(exc)) from exc
        finally:
            self._finalize_request(
                endpoint="/v1/rerank",
                payload=payload,
                provider=provider,
                worker=worker,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=error,
                error_code=error_code,
            )

    def _as_http_error(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> HTTPException:
        return HTTPException(
            status_code=status_code,
            detail={
                "code": code,
                "type": FAILURE_TYPE.get(code, "server_error"),
                "message": message,
                "details": details or {},
            },
        )

    def _provider_http_error(self, exc: ProviderError, *, code: str) -> HTTPException:
        status_code = int(getattr(exc, "status_code", None) or 502)
        retry_after = getattr(exc, "retry_after", None)
        detail: dict[str, Any] = {"code": code, "message": str(exc)}
        headers = None
        if retry_after:
            detail["retry_after"] = retry_after
            headers = {"Retry-After": str(retry_after)}
        return HTTPException(status_code=status_code, detail=detail, headers=headers)

    def _should_fallback_provider_error(self, exc: ProviderError) -> bool:
        status_code = int(getattr(exc, "status_code", None) or 0)
        code = str(getattr(exc, "code", "") or "") or self._classify_error_text(str(exc))
        if code == "provider_error":
            code = self._classify_error_text(str(exc))
        return status_code in {404, 429, 502, 503, 504} or code in {
            "model_not_found",
            "provider_rate_limited",
            "provider_overloaded",
            "provider_timeout",
            "provider_unconfigured",
        }

    def _classify_error_text(self, text: str) -> str:
        lowered = str(text or "").lower()
        if "404" in lowered or "not found" in lowered:
            return "model_not_found"
        if "502" in lowered or "bad gateway" in lowered:
            return "provider_overloaded"
        if "timed out" in lowered or "timeout" in lowered or "context deadline exceeded" in lowered:
            return "provider_timeout"
        if "model runner has unexpectedly stopped" in lowered:
            return "runner_stopped"
        if "connection refused" in lowered or "max retries exceeded" in lowered or "name or service not known" in lowered:
            return "provider_unreachable"
        if "api_key is not configured" in lowered or "api key is not configured" in lowered:
            return "provider_unconfigured"
        if "no worker available" in lowered or "no worker was assigned" in lowered:
            return "worker_unavailable"
        return "provider_error"

    def _local_ollama_fallback(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        probe = self._chat_shape_probe(payload)
        required = self._required_capabilities(probe)
        candidates = (
            default_model_fallback(required, self.registry),
            self._configured_ollama_fallback(required),
            self._first_ollama_fallback(required),
        )
        fallback = None
        unusable: list[str] = []
        for candidate in candidates:
            if candidate is None:
                continue
            model_name, worker = candidate
            provider = str((worker or {}).get("provider") or "ollama")
            if not self._adapter_buildable(provider, worker):
                unusable.append(f"{provider}/{model_name}")
                continue
            fallback = candidate
            break
        if fallback is None:
            return None
        if unusable:
            logger.warning("Fallback candidates without a usable adapter skipped: %s", ", ".join(unusable))

        model_name, worker = fallback
        provider = str((worker or {}).get("provider") or "ollama")
        fallback_payload = dict(probe)
        fallback_payload.pop("provider", None)
        if probe is not payload:
            fallback_payload.pop("input", None)
        fallback_payload["model"] = model_name
        return self._normalize_payload_for_provider(fallback_payload, provider, worker), worker

    def _alternate_ollama_fallback(
        self,
        payload: dict[str, Any],
        *,
        excluded_base_url: str,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        probe = self._chat_shape_probe(payload)
        required = self._required_capabilities(probe)
        excluded = excluded_base_url.rstrip("/")
        requested_model = str(payload.get("model", ""))
        if not requested_model:
            return None
        for model in self.registry.get("models", []):
            if str(model.get("provider", "ollama")).lower() != "ollama":
                continue
            if str(model.get("name", "")) != requested_model:
                continue
            if not required.issubset(set(model.get("capabilities", []))):
                continue
            for binding in model.get("worker_bindings", []):
                base_url = settings.worker_base_url(binding)
                if not base_url or base_url.rstrip("/") == excluded:
                    continue
                fallback_payload = dict(probe)
                fallback_payload.pop("provider", None)
                if probe is not payload:
                    fallback_payload.pop("input", None)
                fallback_payload["model"] = str(model.get("name", ""))
                worker = {"base_url": base_url}
                return self._normalize_payload_for_provider(fallback_payload, "ollama", worker), worker
        return None

    def _configured_ollama_fallback(self, required: set[str]) -> tuple[str, dict[str, Any]] | None:
        model_name = settings.ollama_fallback_model()
        if not model_name:
            return None
        return self._ollama_model_for_fallback(model_name, required)

    def _first_ollama_fallback(self, required: set[str]) -> tuple[str, dict[str, Any]] | None:
        return local_ollama_fallback(required, self.registry)

    def _ollama_model_for_fallback(self, model_name: str, required: set[str]) -> tuple[str, dict[str, Any]] | None:
        explicit_base_url = settings.ollama_fallback_base_url()
        for model in self.registry.get("models", []):
            if str(model.get("provider", "ollama")).lower() != "ollama":
                continue
            if model.get("name") != model_name:
                continue
            capabilities = set(model.get("capabilities", []))
            if required and not required.issubset(capabilities):
                return None
            if explicit_base_url:
                return model_name, {"base_url": explicit_base_url}
            if not model.get("worker_bindings"):
                return None
            return self._ollama_model_tuple(model)
        return None

    def _record_default_model_fallback(
        self,
        requested_payload: dict[str, Any],
        served_payload: dict[str, Any],
        primary_provider: str,
        error_code: str,
        worker: dict[str, Any] | None = None,
    ) -> None:
        requested = str((requested_payload or {}).get("model", "") or "")
        served = str((served_payload or {}).get("model", "") or "")
        if not requested or not served or requested == served:
            return
        self._record_model_fallback(
            requested_model=requested,
            served_model=served,
            reason=REASON_PROVIDER_FALLBACK,
            provider=str((worker or {}).get("provider") or "ollama"),
            worker=worker,
            detail=(
                f"primary provider {primary_provider or '-'} failed ({error_code or 'unknown'}); "
                "serving the configured default model"
            ),
        )

    @staticmethod
    def _record_model_fallback(
        *,
        requested_model: str,
        served_model: str,
        reason: str,
        provider: str = "",
        worker: dict[str, Any] | None = None,
        detail: str = "",
    ) -> None:
        model_fallback_recorder.record(
            requested_model=requested_model,
            served_model=served_model,
            reason=reason,
            provider=provider,
            worker=str((worker or {}).get("worker_id") or (worker or {}).get("base_url") or ""),
            detail=detail,
        )

    def _prioritize_warm_models(self, models: list[str]) -> list[str]:
        warm = []
        cold = []
        for m in models:
            if self._is_warm(m):
                warm.append(m)
            else:
                cold.append(m)
        return warm + cold

    @staticmethod
    def _is_warm(model: str) -> bool:
        try:
            from runtime.gpu.warm_pool import warm_pool
            for entry in warm_pool.warm_models():
                if entry.model_name == model:
                    return True
        except ImportError:
            pass
        return False

    def _ollama_model_tuple(self, model: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        binding = model.get("worker_bindings", [])[0]
        base_url = settings.worker_base_url(binding)
        if not base_url:
            return None
        return str(model.get("name")), {"base_url": base_url}

    def _chat_shape_probe(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "input" not in payload or "messages" in payload:
            return payload
        from runtime.responses.input_converter import responses_input_to_messages

        return {**payload, "messages": responses_input_to_messages(payload.get("input") or [])}

    def _required_capabilities(self, payload: dict[str, Any]) -> set[str]:
        return required_openai_capabilities(payload)

    C_FALLBACK_MAP = {
        "gemma4:31b": ["gemma3:12b", "qwen3.5:9b", "gemma4:e4b", "gemma4:e4b-mlx"],
        "qwen3.5:27b": ["gemma3:12b", "qwen3.5:9b", "gemma4:e4b", "gemma4:e4b-mlx"],
        "qwen3.6:27b": ["gemma4:e4b", "gemma4:e4b-mlx", "qwen3.5:9b", "qwen3.5:0.8b"],
        "qwen3.6:35b": ["gemma4:e4b", "gemma4:e4b-mlx", "qwen3.5:9b", "qwen3.5:0.8b"],
        "gemma4:26b": ["gemma3:12b", "qwen3.5:9b", "gemma4:e4b", "gemma4:e4b-mlx"],
        "gemma3:27b": ["gemma3:12b", "qwen3.5:9b", "gemma4:e4b", "gemma4:e4b-mlx"],
        "nemotron-cascade-2:30b": ["gemma3:12b", "qwen3.5:9b", "gemma4:e4b", "gemma4:e4b-mlx"],
        "glm-4.7-flash:q4_K_M": ["gemma3:12b", "qwen3.5:9b", "gemma4:e4b", "gemma4:e4b-mlx"],
        "qwen3-vl:8b": ["gemma3:12b", "translategemma:12b", "qwen3.5:9b"],
        "gemma4:e4b": ["gemma4:e4b-mlx", "qwen3.5:9b"],
        "gemma4:e2b": ["gemma4:e2b-mlx", "qwen3.5:0.8b"],
    }

    def _resolve_provider_and_worker(
        self,
        payload: dict[str, Any],
        *,
        allow_queue: bool,
    ) -> tuple[str, dict[str, Any] | None]:
        requested_model = payload.get("model")
        if not requested_model:
            raise self._as_http_error(status_code=400, code="bad_request", message="The request must include a model.")
        original_model_raw = str(requested_model)
        hint_provider: str | None = None
        real_model = original_model_raw
        # Support provider/name disambiguation (e.g. M4-Strata/iq3_xxs)
        if "/" in original_model_raw and not original_model_raw.startswith(("http://", "https://")):
            parts = original_model_raw.split("/", 1)
            hp = canonical_provider_name(parts[0])
            rn = parts[1]
            if is_custom_provider(hp) or hp in ("openai", "gemini", "nvidia_nim", "ollama_cloud", "rerank", "xtts", "asr", "image_gen"):
                hint_provider = hp
                real_model = rn
        original_model = settings.resolve_model_alias(real_model)
        if original_model != real_model:
            payload["model"] = original_model
            real_model = original_model
        else:
            if payload.get("model") != original_model:
                payload["model"] = original_model
        required = self._required_capabilities(payload)
        registry_model = self._find_registry_model(original_model)
        if (
            registry_model is None
            and hint_provider is None
            and not str(payload.get("provider") or "").strip()
        ):
            # An unlisted model would otherwise be dispatched to the default provider,
            # which then stalls trying to load a model that does not exist there.
            raise self._as_http_error(
                status_code=404,
                code="model_not_found",
                message=f"The model `{original_model}` does not exist or you do not have access to it.",
            )
        if registry_model is not None and not self._model_supports_required(registry_model, required):
            fallback = (
                default_model_fallback(required, self.registry)
                or self._configured_ollama_fallback(required)
                or self._first_ollama_fallback(required)
            )
            if fallback is None:
                missing = ", ".join(sorted(required))
                raise self._as_http_error(
                    status_code=400,
                    code="unsupported_capabilities",
                    message=f"Model {original_model} does not support required capabilities: {missing}",
                )
            substituted = original_model
            original_model, fallback_worker = fallback
            payload["model"] = original_model
            self._record_model_fallback(
                requested_model=substituted,
                served_model=original_model,
                reason=REASON_CAPABILITY,
                provider=str((fallback_worker or {}).get("provider") or "ollama"),
                worker=fallback_worker,
                detail=f"required capabilities: {', '.join(sorted(required))}",
            )
            return str((fallback_worker or {}).get("provider") or "ollama"), fallback_worker

        try_models = [original_model]
        fallbacks = self.C_FALLBACK_MAP.get(original_model, [])
        try_models.extend(fallbacks)
        try_models = self._prioritize_warm_models(try_models)
        warm_reordered = bool(try_models) and try_models[0] != original_model

        deadline = time.monotonic() + settings.queue_timeout_s if allow_queue else 0
        retry_count = 0

        while True:
            last_error_resp = None

            for current_model in try_models:
                provider = canonical_provider_name(
                    payload.get("provider")
                    or (hint_provider if hint_provider and (current_model == original_model) else None)
                    or provider_for_model(f"{hint_provider}/{current_model}" if hint_provider and current_model == original_model else current_model, self.registry)
                )
                if provider in ("openai", "gemini", "nvidia_nim", "ollama_cloud", "rerank") or is_custom_provider(provider):
                    if current_model == original_model:
                        payload["model"] = current_model
                        return provider, None
                    continue

                try:
                    response = get_session().post(
                        f"{settings.control_plane_url}/cluster/dispatch",
                        json={
                            "model": current_model,
                            "provider": provider,
                            "allow_queue": False,
                            "task_payload": payload,
                        },
                        timeout=10,
                    )

                    if response.status_code == 200:
                        dispatch = response.json()
                        if dispatch.get("status") == "assigned":
                            payload["model"] = current_model
                            worker = dict(dispatch["worker"])
                            if dispatch.get("assignment_id"):
                                worker["assignment_id"] = dispatch["assignment_id"]
                            if current_model != original_model:
                                self._record_model_fallback(
                                    requested_model=original_model,
                                    served_model=current_model,
                                    reason=REASON_WARM_PRIORITY if warm_reordered else REASON_FALLBACK_CHAIN,
                                    provider=provider,
                                    worker=worker,
                                    detail=f"tried {len(try_models)} candidate model(s): {', '.join(try_models)}",
                                )
                            return provider, worker
                        else:
                            last_error_resp = response
                    elif response.status_code in {429, 503}:
                        last_error_resp = response
                    else:
                        raise self._as_http_error(status_code=502, code="control_plane_error", message=response.text)

                except requests.RequestException as exc:
                    last_error_resp = exc
                    if current_model == original_model:
                        pass

            if allow_queue and time.monotonic() < deadline:
                backoff = min(30, 2 ** retry_count)
                retry_count += 1
                time.sleep(backoff)
                continue

            if isinstance(last_error_resp, requests.Response):
                status = last_error_resp.status_code
                if status == 429:
                    detail = last_error_resp.json().get("detail", {})
                    retry_after = 3
                    if isinstance(detail, dict):
                        message = str(detail.get("message", "All matching workers are at queue capacity."))
                        retry_after = int(detail.get("retry_after", retry_after) or retry_after)
                    else:
                        message = str(detail or "All matching workers are at queue capacity.")
                    raise HTTPException(
                        status_code=429,
                        detail={"code": "worker_queue_full", "message": message, "retry_after": retry_after},
                        headers={"Retry-After": str(retry_after)},
                    )
                if status == 503:
                    message = last_error_resp.json().get("detail", "No worker available.")
                    if isinstance(message, dict):
                        message = str(message.get("message", "No worker available."))
                    if allow_queue:
                        message = f"{message} (queued {settings.queue_timeout_s}s, timed out)"
                    raise self._as_http_error(status_code=503, code="worker_unavailable", message=str(message))
                raise self._as_http_error(status_code=502, code="control_plane_error", message=last_error_resp.text)

            elif isinstance(last_error_resp, Exception):
                raise self._as_http_error(status_code=503, code="provider_unreachable", message=str(last_error_resp))

            raise self._as_http_error(status_code=503, code="worker_unavailable", message="No suitable worker found in fallback chain.")

    def _adapter(self, provider: str, worker: dict[str, Any] | None):
        return adapter(provider, worker)

    def _adapter_buildable(self, provider: str, worker: dict[str, Any] | None) -> bool:
        try:
            self._adapter(str(provider or "ollama"), worker)
        except Exception as exc:
            logger.warning("Fallback adapter for provider %s cannot be built: %s", provider, exc)
            return False
        return True

    def _capabilities_for_model(self, model: str) -> list[str]:
        return capabilities_for_model(model, self.registry)

    def _find_registry_model(self, model: str) -> dict[str, Any] | None:
        return find_registry_model(model, self.registry)

    def _model_supports_required(self, model: dict[str, Any], required: set[str]) -> bool:
        capabilities = set(model.get("capabilities", []))
        return required.issubset(capabilities)

    def model_supports_chat(self, model: str) -> bool | None:
        """Whether a registry model can answer a chat request.

        ``None`` when the model is not in the registry at all: routing decides those, and
        they may still resolve through a provider that is not listed locally. A registered
        model that cannot chat is a different matter — it is a category error by the caller
        (an ASR model asked to translate), not a capacity problem to paper over.
        """
        entry = self._find_registry_model(str(model or ""))
        if entry is None:
            return None
        return "chat" in set(entry.get("capabilities", []))

    def _apply_generation_defaults(self, payload: dict[str, Any]) -> dict[str, Any]:
        model = str(payload.get("model", ""))
        if (
            payload.get("max_output_tokens") is not None
            and payload.get("max_tokens") is None
            and payload.get("max_completion_tokens") is None
        ):
            try:
                payload["max_tokens"] = int(payload["max_output_tokens"])
            except (TypeError, ValueError):
                pass
        if payload.get("max_tokens") is not None or payload.get("max_completion_tokens") is not None:
            return payload
        if settings.default_max_tokens <= 0 or not self._model_is_thinking(model):
            return payload
        payload["max_tokens"] = int(settings.default_max_tokens)
        return payload

    def _model_is_thinking(self, model: str) -> bool:
        for entry in self.registry.get("models", []):
            if entry.get("name") == model:
                return "thinking" in (entry.get("capabilities") or [])
        return False

    def _extend_with_previous_response(
        self, messages: list[dict[str, Any]], previous_response_id: str
    ) -> list[dict[str, Any]]:
        """Prepend the stored output of ``previous_response_id`` to the messages."""
        if not previous_response_id:
            return messages
        from runtime.responses.input_converter import response_output_to_messages
        from runtime.responses.response_runtime import response_runtime

        stored = response_runtime.get(previous_response_id)
        if stored is None:
            logger.warning(
                "previous_response_id %s is not in the response store; continuing without history",
                previous_response_id,
            )
            return messages
        history = response_output_to_messages(stored.to_dict().get("output") or [])
        if not history:
            return messages
        return [*history, *messages]

    @staticmethod
    def _responses_native_payload(payload: dict[str, Any]) -> dict[str, Any]:
        """Chat-style token keys are not valid on a native /responses call."""
        native = dict(payload)
        injected = native.pop("max_completion_tokens", None)
        fallback = native.pop("max_tokens", None)
        if native.get("max_output_tokens") is None:
            cap = injected or fallback
            if cap is not None:
                native["max_output_tokens"] = cap
        return native

    @staticmethod
    def _ensure_openai_tools(tools: Any) -> Any:
        if not isinstance(tools, list):
            return tools
        normalized: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                normalized.append(tool)
                continue
            tool_type = tool.get("type", "function")
            if tool_type == "function" and "function" not in tool and "name" in tool:
                fn_def = {k: v for k, v in tool.items() if k != "type"}
                fn_def["parameters"] = ensure_parameters_schema(fn_def.get("parameters"))
                normalized.append({"type": "function", "function": fn_def})
            elif tool_type in ("plugin", "integration"):
                if isinstance(tool.get("tools"), list):
                    for sub_tool in tool["tools"]:
                        if isinstance(sub_tool, dict) and sub_tool.get("type") == "function" and isinstance(sub_tool.get("function"), dict):
                            normalized.append(sub_tool)
                elif tool.get("name"):
                    normalized.append({
                        "type": "function",
                        "function": {
                            "name": f"plugin_{tool['name']}",
                            "description": f"Plugin: {tool.get('description', '')}",
                            "parameters": ensure_parameters_schema(tool.get("input_schema")),
                        },
                    })
            elif tool_type == "namespace" and isinstance(tool.get("tools"), list):
                namespace_name = str(tool.get("name", ""))
                for sub_tool in tool["tools"]:
                    if not isinstance(sub_tool, dict) or sub_tool.get("type") != "function":
                        continue
                    if isinstance(sub_tool.get("function"), dict):
                        fn_def = dict(sub_tool["function"])
                    else:
                        fn_def = {
                            "name": str(sub_tool.get("name", "")),
                            "description": str(sub_tool.get("description", "")),
                            "parameters": ensure_parameters_schema(sub_tool.get("inputSchema")),
                        }
                        if sub_tool.get("strict") is not None:
                            fn_def["strict"] = sub_tool["strict"]
                    if namespace_name and fn_def.get("name"):
                        fn_def["name"] = f"{namespace_name}.{fn_def['name']}"
                    fn_def["parameters"] = ensure_parameters_schema(fn_def.get("parameters"))
                    normalized.append({"type": "function", "function": fn_def})
            elif tool_type == "function" and isinstance(tool.get("function"), dict):
                fn_def = dict(tool["function"])
                fn_def["parameters"] = ensure_parameters_schema(fn_def.get("parameters"))
                normalized.append({"type": "function", "function": fn_def})
            else:
                normalized.append(tool)
        for tool in normalized:
            if isinstance(tool, dict) and tool.get("type") == "function":
                fn = tool.get("function")
                if isinstance(fn, dict):
                    fn["parameters"] = ensure_parameters_schema(fn.get("parameters"))
        return normalized

    @staticmethod
    def _filter_openai_tools(tools: Any) -> Any:
        if not isinstance(tools, list):
            return tools
        return [tool for tool in tools if isinstance(tool, dict) and tool.get("type") == "function"]

    @staticmethod
    def _normalize_tool_choice(tool_choice: Any, tools: Any) -> Any:
        if not isinstance(tools, list) or not tools:
            return None
        if isinstance(tool_choice, str):
            return tool_choice if tool_choice in ("auto", "none", "required") else None
        if not isinstance(tool_choice, dict):
            return None
        ttype = tool_choice.get("type")
        if ttype in ("none", "required"):
            return ttype
        if ttype in ("auto", None):
            return None
        if ttype == "function":
            fn = tool_choice.get("function")
            name = ""
            if isinstance(fn, dict):
                name = fn.get("name", "")
            if not name and isinstance(tool_choice.get("name"), str):
                name = tool_choice["name"]
            if not name:
                return None
            tool_names: list[str] = []
            for tool in tools:
                if not isinstance(tool, dict) or tool.get("type") != "function":
                    continue
                tfn = tool.get("function")
                if isinstance(tfn, dict) and isinstance(tfn.get("name"), str):
                    tool_names.append(tfn["name"])
            if name not in tool_names:
                return None
            return {"type": "function", "function": {"name": name}}
        return None

    def _normalize_payload_for_provider(
        self,
        payload: dict[str, Any],
        provider: str,
        worker: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized = dict(payload)
        for ollama_control in ("think", "keep_alive"):
            if ollama_control in normalized and provider != "ollama":
                # These are ollama controls; other endpoints reject unknown fields.
                normalized.pop(ollama_control)
        if "tools" in normalized:
            normalized["tools"] = self._ensure_openai_tools(normalized["tools"])
        if provider == "openai" or is_custom_provider(provider):
            filtered_tools = self._filter_openai_tools(normalized.get("tools"))
            if isinstance(filtered_tools, list):
                normalized["tools"] = filtered_tools
            else:
                # Strict upstreams reject an explicit null tools field.
                normalized.pop("tools", None)
        if "tool_choice" in normalized:
            normalized["tool_choice"] = self._normalize_tool_choice(
                normalized.get("tool_choice"), normalized.get("tools")
            )
            if normalized["tool_choice"] is None:
                normalized.pop("tool_choice")
        if provider == "ollama":
            messages = self._extract_messages_from_payload(normalized)
            if messages is not None:
                normalized["messages"] = [self._normalize_ollama_message(message) for message in messages]
            model_config = self._find_registry_model(str(normalized.get("model", "")))
            model_options = self._ollama_options_for_worker(model_config, worker)
            if isinstance(model_options, dict):
                options = dict(normalized.get("options", {}))
                configured_num_ctx = model_options.get("num_ctx")
                if configured_num_ctx is not None:
                    try:
                        configured_num_ctx = int(configured_num_ctx)
                        requested_num_ctx = options.get("num_ctx")
                        options["num_ctx"] = (
                            min(int(requested_num_ctx), configured_num_ctx)
                            if requested_num_ctx else configured_num_ctx
                        )
                    except (TypeError, ValueError):
                        pass
                if options:
                    normalized["options"] = options
        return normalized

    @staticmethod
    def _ollama_options_for_worker(
        model_config: dict[str, Any] | None,
        worker: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not isinstance(model_config, dict):
            return {}
        options = dict(model_config.get("ollama_options", {}))
        worker_base_url = str((worker or {}).get("base_url", "")).rstrip("/")
        if not worker_base_url:
            return options
        for binding in model_config.get("worker_bindings", []):
            if not isinstance(binding, dict):
                continue
            binding_base_url = settings.worker_base_url(binding)
            if binding_base_url and binding_base_url.rstrip("/") == worker_base_url:
                binding_options = binding.get("ollama_options", {})
                if isinstance(binding_options, dict):
                    options.update(binding_options)
                break
        return options

    def _extract_messages_from_payload(self, payload: dict[str, Any]) -> list[dict[str, Any]] | None:
        messages = payload.get("messages")
        if isinstance(messages, list):
            return [item for item in messages if isinstance(item, dict)]

        if "input" not in payload:
            return None

        return self._responses_input_to_messages(payload.get("input"))

    def _responses_input_to_messages(self, input_value: Any) -> list[dict[str, Any]] | None:
        if isinstance(input_value, str):
            return [{"role": "user", "content": input_value}]

        if isinstance(input_value, dict):
            role = str(input_value.get("role", "user"))
            if "content" in input_value:
                return [{"role": role, "content": input_value.get("content")}]
            if "text" in input_value:
                return [{"role": role, "content": str(input_value.get("text", ""))}]
            return None

        if not isinstance(input_value, list):
            return None

        messages: list[dict[str, Any]] = []
        for item in input_value:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue

            role = str(item.get("role", "user"))
            if "content" in item:
                messages.append({"role": role, "content": item.get("content")})
                continue
            if "text" in item:
                messages.append({"role": role, "content": str(item.get("text", ""))})
                continue
        return messages or None

    def _normalize_ollama_message(self, message: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(message)
        self._normalize_inbound_tool_calls_for_ollama(normalized)
        content = normalized.get("content")
        if not isinstance(content, list):
            return normalized

        text_parts: list[str] = []
        images: list[str] = list(normalized.get("images", [])) if isinstance(normalized.get("images"), list) else []
        audio_data: list[tuple[str, str]] = []

        for part in content:
            text, extracted_images = self._extract_content_part(part)
            if text:
                text_parts.append(text)
            if extracted_images:
                images.extend(extracted_images)
            extracted_audio = self._extract_audio_part(part)
            if extracted_audio:
                audio_data.append(extracted_audio)

        normalized["content"] = "\n".join(text_parts)
        if images:
            normalized["images"] = images
        if audio_data:
            normalized["audio"] = [{"data": d, "format": f} for d, f in audio_data]
        return normalized

    def _normalize_inbound_tool_calls_for_ollama(self, message: dict[str, Any]) -> None:
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            return

        normalized_calls: list[dict[str, Any]] = []
        for item in tool_calls:
            if not isinstance(item, dict):
                continue
            function = item.get("function")
            if not isinstance(function, dict):
                continue

            call = dict(item)
            fn = dict(function)
            arguments = fn.get("arguments")
            if isinstance(arguments, str):
                parsed = self._try_parse_json(arguments)
                if isinstance(parsed, (dict, list)):
                    fn["arguments"] = parsed
                elif parsed is None:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug("_normalize_inbound_tool_calls: JSON parse failed, arguments=%r", arguments[:500])
                    fn["arguments"] = {}
                else:
                    fn["arguments"] = {"value": parsed}
            elif arguments is None:
                fn["arguments"] = {}

            call["function"] = fn
            normalized_calls.append(call)

        message["tool_calls"] = normalized_calls

    def _try_parse_json(self, value: str) -> Any | None:
        raw = value.strip()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return None

    def _extract_content_part(self, part: Any) -> tuple[str, list[str]]:
        return content_part_to_text_and_images(part)

    def _extract_audio_part(self, part: Any) -> tuple[str, str] | None:
        data, fmt = content_part_to_audio_data(part)
        if data and fmt:
            return data, fmt
        return None

    def _normalize_image_ref(self, value: str) -> str:
        return normalize_image_ref(value)

    def _is_async_requested(self, payload: dict[str, Any]) -> bool:
        for key in ("async", "background", "queue"):
            value = payload.get(key)
            if isinstance(value, bool) and value:
                return True
            if isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on"}:
                return True
        return False

    def _enqueue_async_task(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        requested_model = payload.get("model")
        if not requested_model:
            raise self._as_http_error(status_code=400, code="bad_request", message="The request must include a model.")
        model = settings.resolve_model_alias(str(requested_model))

        provider = canonical_provider_name(payload.get("provider") or provider_for_model(model, self.registry))
        task_payload = dict(payload)
        if isinstance(task_payload.get("tools"), list):
            task_payload["tools"] = self._ensure_openai_tools(task_payload["tools"])
        task_payload["model"] = model
        task_payload["endpoint"] = endpoint
        task_payload["provider"] = provider
        task_payload.pop("async", None)
        task_payload.pop("background", None)
        task_payload.pop("queue", None)
        task_payload.pop("stream", None)

        try:
            response = get_session().post(
                f"{settings.control_plane_url}/cluster/tasks",
                json={"payload": task_payload},
                timeout=10,
            )
        except requests.RequestException as exc:
            raise self._as_http_error(status_code=503, code="control_plane_unavailable", message=f"Control plane unavailable: {exc}") from exc

        if not response.ok:
            raise self._as_http_error(status_code=502, code="control_plane_error", message=response.text)

        task = response.json().get("task", {})
        task_id = str(task.get("task_id") or "")
        return {
            "id": f"task_{task_id or uuid.uuid4().hex}",
            "object": "task",
            "status": "queued",
            "task_id": task_id,
            "model": model,
            "created": int(task.get("created_at", time.time())),
            "poll_url": f"{settings.control_plane_url}/cluster/tasks/{task_id}" if task_id else "",
        }

    def _resolve_max_turns(self) -> int:
        return settings.responses_max_turns

    def _record_token_usage(self, user_id: int | None, api_key_id: int | None,
                             input_tokens: int, output_tokens: int,
                             provider: str, model: str) -> None:
        if user_id is None:
            return
        try:
            db = SessionLocal()
            try:
                record_token_usage(db, user_id=user_id, api_key_id=api_key_id,
                                   input_tokens=input_tokens, output_tokens=output_tokens,
                                   provider=provider, model=model)
            finally:
                db.close()
        except Exception:
            logger.exception("Failed to record token usage")

    def _record_response_usage(
        self,
        user_id: int | None,
        api_key_id: int | None,
        response: Any,
        provider: str,
        model: str,
    ) -> None:
        if user_id is None:
            return
        usage = getattr(response, "usage", None)
        if not usage:
            return
        usage = self._usage_dict(usage)
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))
        self._record_token_usage(user_id, api_key_id,
                                 input_tokens, output_tokens, provider, model)

    @staticmethod
    def _usage_dict(usage: Any) -> dict[str, Any]:
        if isinstance(usage, dict):
            return usage
        to_dict = getattr(usage, "to_dict", None)
        if callable(to_dict):
            value = to_dict()
            if isinstance(value, dict):
                return value
        return {}

    def _record_metrics(
        self,
        *,
        model: str,
        provider: str,
        endpoint: str,
        streaming: bool,
        request_id: str = "",
        duration_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        user_id: int | None = None,
        api_key_id: int | None = None,
        success: bool = True,
        error: str | None = None,
    ) -> None:
        request_metrics.record_request(RequestRecord(
            request_id=request_id or f"req_{uuid.uuid4().hex[:16]}",
            model=model,
            provider=provider,
            endpoint=endpoint,
            streaming=streaming,
            latency_ms=duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=not success,
            error_message=error or "",
        ))
        memory_manager.episodic.record(
            model=model,
            provider=provider,
            duration_ms=duration_ms,
            success=success,
            token_count={"prompt_tokens": input_tokens, "completion_tokens": output_tokens},
            error=error[:200] if error else None,
        )
        if user_id is not None and success:
            self._record_token_usage(
                user_id, api_key_id,
                input_tokens=input_tokens, output_tokens=output_tokens,
                provider=provider, model=model,
            )

    def _trace_responses(self, stage: str, **data: Any) -> None:
        if not settings.debug_responses:
            return
        safe: dict[str, Any] = {"stage": stage}
        for key, value in data.items():
            if key in {"payload", "effective_payload"}:
                safe[key] = self._summarize_payload(value)
            elif key == "messages":
                safe[key] = self._summarize_messages(value)
            elif key == "worker":
                safe[key] = self._summarize_worker(value)
            elif key == "completion":
                safe[key] = self._summarize_completion(value)
            elif key == "response":
                safe[key] = self._summarize_response(value)
            else:
                safe[key] = value
        try:
            logger.warning("responses.trace %s", json.dumps(safe, ensure_ascii=False, default=str))
        except Exception:
            logger.warning("responses.trace %s", safe)

    def _summarize_payload(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {"type": type(payload).__name__}
        input_value = payload.get("input")
        messages = payload.get("messages")
        return {
            "model": payload.get("model", ""),
            "provider": payload.get("provider", ""),
            "stream": bool(payload.get("stream", False)),
            "input_type": type(input_value).__name__ if "input" in payload else "",
            "input_len": self._value_len(input_value) if "input" in payload else 0,
            "messages": self._summarize_messages(messages),
            "tools_count": len(payload.get("tools") or []) if isinstance(payload.get("tools"), list) else 0,
            "tools": self._summarize_tools(payload.get("tools")),
        }

    def _summarize_tools(self, tools: Any) -> list[dict[str, Any]]:
        if not isinstance(tools, list):
            return []
        summary: list[dict[str, Any]] = []
        for index, tool in enumerate(tools):
            if not isinstance(tool, dict):
                summary.append({"index": index, "type": type(tool).__name__})
                continue
            fn = tool.get("function")
            if isinstance(fn, dict):
                summary.append({
                    "index": index,
                    "type": tool.get("type", ""),
                    "name": fn.get("name", ""),
                    "has_parameters": isinstance(fn.get("parameters"), dict),
                    "parameters_type": (fn.get("parameters") or {}).get("type", "") if isinstance(fn.get("parameters"), dict) else "",
                })
            else:
                summary.append({
                    "index": index,
                    "type": tool.get("type", ""),
                    "name": tool.get("name", ""),
                    "has_parameters": isinstance(tool.get("parameters"), dict),
                    "parameters_type": (tool.get("parameters") or {}).get("type", "") if isinstance(tool.get("parameters"), dict) else "",
                })
        return summary

    def _summarize_messages(self, messages: Any) -> list[dict[str, Any]]:
        if not isinstance(messages, list):
            return []
        summary: list[dict[str, Any]] = []
        for item in messages[:6]:
            if not isinstance(item, dict):
                summary.append({"type": type(item).__name__})
                continue
            content = item.get("content", "")
            summary.append({
                "role": item.get("role", ""),
                "content_type": type(content).__name__,
                "content_len": self._value_len(content),
                "tool_calls": len(item.get("tool_calls") or []) if isinstance(item.get("tool_calls"), list) else 0,
            })
        if len(messages) > 6:
            summary.append({"remaining": len(messages) - 6})
        return summary

    def _summarize_worker(self, worker: Any) -> dict[str, Any]:
        if not isinstance(worker, dict):
            return {}
        return {
            "worker_id": worker.get("worker_id", ""),
            "base_url": worker.get("base_url", ""),
            "assignment_id": worker.get("assignment_id", ""),
        }

    def _summarize_completion(self, completion: Any) -> dict[str, Any]:
        if not isinstance(completion, dict):
            return {"type": type(completion).__name__}
        choices = completion.get("choices")
        message: dict[str, Any] = {}
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            raw_message = choices[0].get("message")
            message = raw_message if isinstance(raw_message, dict) else {}
        content = message.get("content", "")
        return {
            "model": completion.get("model", ""),
            "choices": len(choices) if isinstance(choices, list) else 0,
            "content_len": self._value_len(content),
            "tool_calls": len(message.get("tool_calls") or []) if isinstance(message.get("tool_calls"), list) else 0,
            "finish_reason": choices[0].get("finish_reason", "") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else "",
        }

    def _summarize_response(self, response: Any) -> dict[str, Any]:
        if hasattr(response, "to_dict"):
            response = response.to_dict()
        if not isinstance(response, dict):
            return {"type": type(response).__name__}
        return {
            "id": response.get("id", ""),
            "model": response.get("model", ""),
            "status": response.get("status", ""),
            "output_count": len(response.get("output") or []) if isinstance(response.get("output"), list) else 0,
            "output_text_len": self._value_len(response.get("output_text", "")),
        }

    def _value_len(self, value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, str):
            return len(value)
        if isinstance(value, list):
            total = 0
            for item in value:
                if isinstance(item, dict):
                    total += self._value_len(item.get("text", item.get("content", "")))
                else:
                    total += self._value_len(item)
            return total
        if isinstance(value, dict):
            return self._value_len(value.get("text", value.get("content", "")))
        return len(str(value))

    def _finalize_request(
        self,
        *,
        endpoint: str,
        payload: dict[str, Any],
        provider: str,
        worker: dict[str, Any] | None,
        latency_ms: float,
        error: bool,
        error_code: str = "",
    ) -> None:
        routing_engine.set_provider_latency(provider, latency_ms)
        if error:
            routing_engine.set_provider_failure(provider, code=error_code, message=error_code)
        else:
            routing_engine.set_provider_health(provider, True)

        if worker is not None:
            try:
                worker_id = worker.get("worker_id")
                if worker_id:
                    release_payload = {"worker_id": worker_id, "success": not error}
                    assignment_id = worker.get("assignment_id")
                    if assignment_id:
                        release_payload["assignment_id"] = assignment_id
                    gpu = worker.get("gpu_utilization")
                    if gpu is not None:
                        release_payload["gpu_utilization"] = float(gpu)
                    temp = worker.get("temperature")
                    if temp is not None:
                        release_payload["temperature"] = float(temp)
                    get_session().post(
                        f"{settings.control_plane_url}/cluster/release",
                        json=release_payload,
                        timeout=5,
                    )
            except requests.RequestException:
                pass
        try:
            get_session().post(
                f"{settings.control_plane_url}/cluster/telemetry",
                json={
                    "endpoint": endpoint,
                    "latency_ms": latency_ms,
                    "model": payload.get("model", ""),
                    "provider": provider,
                    "worker_id": worker.get("worker_id", "") if worker is not None else "",
                    "error": error,
                    "error_code": error_code,
                },
                timeout=5,
            )
        except requests.RequestException:
            pass
