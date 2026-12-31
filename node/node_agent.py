from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from typing import Any

import requests
from fastapi import FastAPI

from cluster.gpu_discovery import discover_gpus
from config.settings import settings


app = FastAPI(title="AetherMesh Node Agent", version="4.0.0")


def _probe_asr_worker() -> dict[str, Any]:
    port = 9450
    try:
        port = int(os.getenv("AIIH_ASR_PORT", "9450"))
        response = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
        if response.ok:
            data = response.json()
            return {"port": port, "healthy": True, "engine": data.get("engine"), "model": data.get("model"), "loaded": bool(data.get("model_loaded", False))}
    except (requests.RequestException, ValueError):
        pass
    return {"port": port, "healthy": False, "engine": None, "model": None, "loaded": False}


class NodeAgent:
    def __init__(self) -> None:
        self.node_id = settings.local_node_id()
        self._status: dict[str, Any] = {"last_register": None, "last_heartbeat": None, "last_error": None}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cache_lock = threading.RLock()
        self._detail_refresh_s = max(5, int(os.getenv("AIIH_DETAIL_REFRESH", "30")))
        self._cached_workers: list[int] = []
        self._cached_worker_runtime: dict[str, Any] = {}
        self._cached_gpus: list[dict[str, Any]] = []
        self._last_detail_refresh = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.run_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def local_ip(self) -> str:
        configured = settings.local_node_ip()
        if configured:
            return configured

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("8.8.8.8", 80))
                ip = sock.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except OSError:
            pass

        try:
            hostname = socket.gethostname()
            for _, _, _, _, sockaddr in socket.getaddrinfo(hostname, None, socket.AF_INET):
                ip = sockaddr[0]
                if ip and not ip.startswith("127."):
                    return ip
        except OSError:
            pass

        return "127.0.0.1"

    def discover_workers(self) -> list[int]:
        ports = []
        for port in settings.local_worker_ports:
            try:
                response = requests.get(f"http://127.0.0.1:{port}/api/tags", timeout=2)
                if response.ok:
                    ports.append(port)
            except requests.RequestException:
                continue
        return ports

    _GPU_RUNTIME_OBSERVED: dict[tuple[int, str], int] = {}

    @classmethod
    def _gpu_resident_total_mb(cls) -> int:
        """Total resident memory across this node's CUDA devices (nvidia-smi).

        Ollama's /api/ps ``size_vram`` is the allocation llama.cpp requested,
        not the resident footprint (the CUDA runtime reserves compute
        headroom). nvidia-smi's per-device ``memory.used`` reflects the real
        reservation. Returns 0 when nvidia-smi is unavailable.
        """
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                return 0
            total = 0
            for line in result.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    total += max(0, int(line.split(",")[0].strip()))
                except ValueError:
                    continue
            return total
        except (OSError, subprocess.SubprocessError):
            return 0

    @classmethod
    def _gpu_runtime_delta_mb(cls, port: int, model: str, reported_mb: int) -> int:
        """Gap between nvidia-smi resident memory and Ollama-reported memory.

        The gap is the per-worker share of the device's compute headroom. We
        cache it so it is stable across heartbeats; without a prior nvidia-smi
        observation there is nothing to compare against.
        """
        observed = cls._gpu_resident_total_mb()
        if observed <= 0:
            return cls._GPU_RUNTIME_OBSERVED.get((port, model), 0)
        cls._GPU_RUNTIME_OBSERVED[(port, model)] = max(0, observed - reported_mb)
        return cls._GPU_RUNTIME_OBSERVED[(port, model)]

    def discover_worker_runtime(self, ports: list[int]) -> dict[str, Any]:
        runtime: dict[str, Any] = {}
        for port in ports:
            entry: dict[str, Any] = {
                "port": port,
                "ps_count": 0,
                "ps_models": [],
                "ps_model_vram_mb": {},
                "ps_model_delta_mb": {},
                "processors": [],
                "available_models": [],
                "error": None,
            }
            try:
                response = requests.get(f"http://127.0.0.1:{port}/api/ps", timeout=2)
                if response.ok:
                    payload = response.json()
                    models = payload.get("models", []) if isinstance(payload, dict) else []
                    ps_models: list[str] = []
                    ps_model_vram_mb: dict[str, int] = {}
                    ps_model_delta_mb: dict[str, int] = {}
                    processors: list[str] = []
                    for item in models:
                        if not isinstance(item, dict):
                            continue
                        name = str(item.get("name") or item.get("model") or "").strip()
                        if name:
                            ps_models.append(name)
                            reported_mb = 0
                            try:
                                size_vram = int(item.get("size_vram", 0) or 0)
                                if size_vram > 0:
                                    reported_mb = round(size_vram / (1024 * 1024))
                                    ps_model_vram_mb[name] = reported_mb
                            except (TypeError, ValueError):
                                pass
                        processor = str(item.get("processor") or "").strip()
                        if not processor:
                            details = item.get("details")
                            if isinstance(details, dict):
                                processor = str(details.get("processor") or "").strip()

                        if not processor:
                            size_vram = item.get("size_vram")
                            try:
                                if size_vram is not None and float(size_vram) > 0:
                                    processor = "GPU"
                                else:
                                    processor = "CPU"
                            except (TypeError, ValueError):
                                processor = ""

                        if processor:
                            processors.append(processor)

                        # GPU workers are under-reported by Ollama /api/ps
                        # (llama.cpp reports its allocation, not the real
                        # resident footprint). Compare against the last
                        # nvidia-smi observation for this worker and publish
                        # the delta so the control plane can add it to the
                        # learned estimate at admission time.
                        if reported_mb > 0 and processor == "GPU":
                            delta = self._gpu_runtime_delta_mb(port, name, reported_mb)
                            if delta > 0:
                                ps_model_delta_mb[name] = delta
                    entry["ps_count"] = len(models)
                    entry["ps_models"] = sorted(set(ps_models))
                    entry["processors"] = sorted(set(processors))
                    # The delta is only meaningful for GPU workers; a CPU-only
                    # worker must never carry one. When a delta is present we
                    # report learned = observed + delta so the control plane's
                    # per-model max() picks up the real resident footprint
                    # (nvidia-smi) instead of the under-reported size_vram.
                    entry["ps_model_delta_mb"] = (
                        ps_model_delta_mb if "GPU" in entry["processors"] else {}
                    )
                    if "GPU" in entry["processors"] and ps_model_delta_mb:
                        entry["ps_model_vram_mb"] = {
                            name: ps_model_vram_mb.get(name, 0) + ps_model_delta_mb.get(name, 0)
                            for name in ps_model_delta_mb
                        }
                        for name, value in ps_model_vram_mb.items():
                            if name not in entry["ps_model_vram_mb"]:
                                entry["ps_model_vram_mb"][name] = value
                else:
                    entry["error"] = f"/api/ps status={response.status_code}"
            except requests.RequestException as exc:
                entry["error"] = str(exc)

            # /api/tags is what the worker can actually load; /api/ps only shows what is loaded
            # right now. The control plane prunes configured model claims against this list.
            try:
                tags_response = requests.get(f"http://127.0.0.1:{port}/api/tags", timeout=2)
                if tags_response.ok:
                    payload = tags_response.json()
                    models = payload.get("models", []) if isinstance(payload, dict) else []
                    entry["available_models"] = sorted(
                        {
                            str(item.get("name") or item.get("model") or "").strip()
                            for item in models
                            if isinstance(item, dict)
                        }
                        - {""}
                    )
                else:
                    entry["available_models"] = []
            except (requests.RequestException, ValueError):
                entry["available_models"] = []

            runtime[str(port)] = entry
        return runtime

    def _get_heavy_telemetry(self, workers: list[int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        now = time.time()
        with self._cache_lock:
            workers_changed = workers != self._cached_workers
            cache_expired = (now - self._last_detail_refresh) >= self._detail_refresh_s
            should_refresh = workers_changed or cache_expired or not self._cached_worker_runtime

            if should_refresh:
                try:
                    gpus = discover_gpus()
                except OSError:
                    gpus = self._cached_gpus
                runtime = self.discover_worker_runtime(workers)
                self._cached_workers = list(workers)
                self._cached_gpus = list(gpus)
                self._cached_worker_runtime = dict(runtime)
                self._last_detail_refresh = now

            return list(self._cached_gpus), dict(self._cached_worker_runtime)

    def discover_rerank_workers(self, ollama_ports: list[int]) -> list[dict[str, Any]]:
        """Probe the rerank servers this machine is configured to run."""
        entries: list[dict[str, Any]] = []
        for worker in settings.local_rerank_workers():
            try:
                port = int(worker.get("port", 0))
            except (TypeError, ValueError):
                continue
            if not port or port in ollama_ports:
                continue
            entry = self._probe_rerank_worker(port, worker.get("gpu_id", 0))
            if entry:
                entries.append(entry)
        return entries

    def _probe_rerank_worker(self, port: int, gpu_id: Any) -> dict[str, Any] | None:
        try:
            response = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if response.ok:
                return {"port": port, "healthy": True, "engine": "llama-server", "gpu_id": int(gpu_id or 0)}
        except (requests.RequestException, ValueError):
            pass
        return None

    def payload(self) -> dict[str, Any]:
        workers = self.discover_workers()
        gpus, worker_runtime = self._get_heavy_telemetry(workers)

        return {
            "node_id": self.node_id,
            "ip": self.local_ip(),
            "gpus": gpus,
            "workers": workers,
            "metadata": {
                "rpc_port": settings.worker_rpc_port,
                "node_port": settings.node_agent_port,
                "worker_runtime": worker_runtime,
                "detail_refresh_s": self._detail_refresh_s,
                "detail_cached_at": self._last_detail_refresh,
                "asr_worker": _probe_asr_worker(),
                "rerank_workers": self.discover_rerank_workers(workers),
            },
        }

    def register(self) -> dict[str, Any]:
        response = requests.post(f"{settings.control_plane_url}/cluster/register", json=self.payload(), timeout=10)
        response.raise_for_status()
        self._status["last_register"] = time.time()
        self._status["last_error"] = None
        return response.json()

    def heartbeat(self) -> dict[str, Any]:
        response = requests.post(f"{settings.control_plane_url}/cluster/heartbeat", json=self.payload(), timeout=10)
        response.raise_for_status()
        self._status["last_heartbeat"] = time.time()
        self._status["last_error"] = None
        return response.json()

    def run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                if self._status["last_register"] is None:
                    self.register()
                else:
                    self.heartbeat()
            except Exception as exc:
                self._status["last_error"] = str(exc)
            self._stop.wait(settings.heartbeat_interval_s)

    @property
    def status(self) -> dict[str, Any]:
        snapshot = dict(self._status)
        snapshot["node_id"] = self.node_id
        snapshot["payload"] = self.payload()
        return snapshot

    @property
    def health_status(self) -> dict[str, Any]:
        snapshot = dict(self._status)
        snapshot["node_id"] = self.node_id
        return snapshot


agent = NodeAgent()


@app.on_event("startup")
def startup_event() -> None:
    agent.start()


@app.on_event("shutdown")
def shutdown_event() -> None:
    agent.stop()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "node-agent", "node": agent.health_status}


@app.get("/status")
def status() -> dict[str, Any]:
    return agent.status


@app.post("/register-now")
def register_now() -> dict[str, Any]:
    return agent.register()
