"""Live monitor: hardware samples plus per-worker counters, one ring buffer.

The proxy owns the picture. Each worker still reports its own numbers through
/api/local, which keeps the models' rates exact while the host sensors stay in
one place.
"""

from __future__ import annotations

import collections
import os
import socket
import threading
import time

from . import __version__
from .config import Settings
from .hardware import Hardware
from .proxy import backend_info, backend_local
from .stats import Stats


class Monitor:
    def __init__(self, settings: Settings, stats: Stats, hardware: Hardware,
                 embedder=None, reranker=None):
        self.s = settings
        self.stats = stats
        self.hardware = hardware
        self.embedder = embedder
        self.reranker = reranker
        self.started_at = time.time()
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        self.history: collections.deque[dict] = collections.deque(maxlen=settings.history_size)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # --- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self.hardware.start()
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="monitor", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.hardware.stop()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.refresh()
            except Exception:  # pragma: no cover - the dashboard must never die
                pass
            self._stop.wait(self.s.monitor_interval)

    # --- data --------------------------------------------------------------
    def models(self) -> list[str]:
        names = []
        if self.embedder is not None:
            names.append(self.embedder.name)
        if self.reranker is not None:
            names.append(self.reranker.name)
        return names

    def local_payload(self) -> dict:
        loaded = {}
        if self.embedder is not None:
            loaded["embed"] = self.embedder.info()
        if self.reranker is not None:
            loaded["rerank"] = self.reranker.info()
        return {
            "role": self.s.mode,
            "version": __version__,
            "hostname": self.hostname,
            "pid": self.pid,
            "models": self.models(),
            "loaded": loaded,
            "stats": self.stats.snapshot(),
        }

    @staticmethod
    def _health_only(role: str, health: dict) -> dict:
        """A worker older than this project only answers /healthz: show its model
        names and leave the counters out instead of pretending it is offline."""
        block = health.get("embed" if role == "embed" else "rerank") or {}
        loaded = {}
        if block:
            loaded[role] = {
                "name": block.get("model"),
                "dtype": block.get("dtype") or block.get("embed_dtype")
                         or health.get("embed_dtype")
                         or ("int8" if block.get("int8") else None),
                "int8": block.get("int8"),
                "int8_layers": block.get("int8_layers"),
                "max_tokens": block.get("max_tokens"),
            }
        return {"role": health.get("mode"), "loaded": loaded, "stats": None,
                "health_only": True}

    def _backends(self) -> list[dict]:
        if self.s.mode == "proxy":
            entries = []
            for role, url in (("embed", self.s.embed_url), ("rerank", self.s.rerank_url)):
                payload = backend_local(url, self.s.backend_key)
                if payload is None:
                    health = backend_info(url, timeout=2.0)
                    payload = self._health_only(role, health) if health else None
                entries.append({
                    "role": role,
                    "url": url,
                    "ok": payload is not None,
                    "detail": payload,
                })
                # workers report their own pid: label their VRAM rows on the GPU panel
                pid = (payload or {}).get("pid")
                if isinstance(pid, int):
                    self.hardware.roles[pid] = role
            return entries
        # all / embed / rerank: this process is the backend
        roles = []
        if self.embedder is not None:
            roles.append(("embed", self.embedder.info()))
        if self.reranker is not None:
            roles.append(("rerank", self.reranker.info()))
        return [{"role": role, "url": "local", "ok": True,
                 "detail": {"role": self.s.mode, "loaded": {role: info},
                            "stats": self.stats.snapshot()}}
                for role, info in roles]

    @staticmethod
    def _rate_of(backend: dict, key: str) -> float:
        detail = backend.get("detail") or {}
        stats = detail.get("stats") or {}
        rates = stats.get("rates") or {}
        try:
            return float(rates.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def refresh(self, include_history: bool = True) -> dict:
        hardware = self.hardware.snapshot()
        local_stats = self.stats.snapshot()
        backends = self._backends()

        if self.s.mode == "proxy":
            embeddings_per_s = max((self._rate_of(b, "embeddings_per_s")
                                    for b in backends if b["role"] == "embed"), default=0.0)
            rerank_per_s = max((self._rate_of(b, "rerank_docs_per_s")
                                for b in backends if b["role"] == "rerank"), default=0.0)
            # a worker that only answers /healthz cannot report its own rate:
            # fall back to what the proxy itself just measured
            if not embeddings_per_s:
                embeddings_per_s = local_stats["rates"]["embeddings_per_s"]
            if not rerank_per_s:
                rerank_per_s = local_stats["rates"]["rerank_docs_per_s"]
            requests_per_s = local_stats["rates"]["requests_per_s"]
            latency_pool = [b["detail"]["stats"]["latency"] for b in backends
                            if b.get("detail") and b["detail"].get("stats")]
            latencies = [entry for entry in latency_pool if entry.get("samples")]
            if latencies:
                avg = round(sum((entry.get("avg_ms") or 0) * entry["samples"] for entry in latencies)
                            / sum(entry["samples"] for entry in latencies), 2)
                p95 = max((entry.get("p95_ms") or 0) for entry in latencies) or None
                latency = {"avg_ms": avg, "p50_ms": None, "p95_ms": p95,
                           "samples": sum(entry["samples"] for entry in latencies)}
            else:
                latency = local_stats["latency"]
            totals = local_stats["totals"]
            recent = local_stats["recent"]
        else:
            embeddings_per_s = local_stats["rates"]["embeddings_per_s"]
            rerank_per_s = local_stats["rates"]["rerank_docs_per_s"]
            requests_per_s = local_stats["rates"]["requests_per_s"]
            latency = local_stats["latency"]
            totals = local_stats["totals"]
            recent = local_stats["recent"]

        gpu = hardware["gpus"][0] if hardware["gpus"] else {}
        served = self.models()
        if not served:
            for backend in backends:
                for info in ((backend.get("detail") or {}).get("loaded") or {}).values():
                    name = (info or {}).get("name")
                    if name and name not in served:
                        served.append(name)
        sample = {
            "t": time.time(),
            "gpu_util": gpu.get("util"),
            "vram_used_mib": hardware["vram"]["used_mib"],
            "gpu_temp": gpu.get("temp_c"),
            "power_w": gpu.get("power_w"),
            "cpu": hardware["cpu"]["percent"],
            "ram_percent": hardware["memory"].get("percent"),
            "emb_per_s": embeddings_per_s,
            "rerank_per_s": rerank_per_s,
            "req_per_s": requests_per_s,
        }
        with self._lock:
            self.history.append(sample)

        snapshot = {
            "service": {
                "name": "hs-ai-gateway",
                "version": __version__,
                "hostname": self.hostname,
                "pid": self.pid,
                "mode": self.s.mode,
                "uptime_s": round(time.time() - self.started_at, 1),
                "started_at": self.started_at,
                "auth_required": bool(self.s.api_key) and not self.s.monitor_public,
                "models": served,
                "endpoints": self._endpoints(),
            },
            "hardware": hardware,
            "backends": backends,
            "rates": {
                "requests_per_s": requests_per_s,
                "embeddings_per_s": embeddings_per_s,
                "rerank_docs_per_s": rerank_per_s,
            },
            "latency": latency,
            "totals": totals,
            "recent": recent,
            "history_cap": self.s.history_size,
        }
        if include_history:
            snapshot["history"] = list(self.history)
        else:
            # The stream sends one frame per interval. Resending the whole ring
            # each second was 34 KB of a 48 KB frame; send the new point and let
            # the page keep its own ring.
            snapshot["latest"] = sample
        return snapshot

    def _endpoints(self) -> list[str]:
        if self.s.mode == "proxy":
            return ["/v1/embeddings", "/v1/rerank", "/v1/models", "/healthz", "/monitor"]
        paths = ["/v1/models", "/healthz", "/monitor"]
        if self.embedder is not None:
            paths.insert(0, "/v1/embeddings")
        if self.reranker is not None:
            paths.insert(1, "/v1/rerank")
        return paths

    def snapshot(self, include_history: bool = True) -> dict:
        """Always read live.

        The background loop only keeps the history ring; assembling the payload
        is cheap (a dict plus what the sampler already holds), and caching it
        meant a reader could see counters from before its own requests.

        include_history=False is what the SSE stream asks for: the frame then
        carries `latest` (the sample just appended) and `history_cap` instead
        of the ring.
        """
        return self.refresh(include_history=include_history)
