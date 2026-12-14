"""In-process request accounting: rates, latency percentiles, recent calls."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class Record:
    at: float
    endpoint: str
    model: str
    items: int
    tokens: int
    ms: float
    status: int

    def as_dict(self) -> dict:
        return {
            "at": self.at,
            "endpoint": self.endpoint,
            "model": self.model,
            "items": self.items,
            "tokens": self.tokens,
            "ms": round(self.ms, 2),
            "status": self.status,
        }


@dataclass
class Totals:
    requests: int = 0
    items: int = 0
    tokens: int = 0
    errors: int = 0
    since: float = field(default_factory=time.time)


class Stats:
    """Thread-safe counters. Rates use a short sliding window, percentiles the
    last few hundred calls, so numbers stay responsive without unbounded memory."""

    def __init__(self, recent: int = 200, window: float = 10.0):
        self._lock = threading.Lock()
        self._recent = deque(maxlen=recent)
        self._window = window
        self._hits: deque[tuple[float, str, int]] = deque(maxlen=4000)
        self._latencies: deque[float] = deque(maxlen=recent)
        self.totals = Totals()

    def record(self, endpoint: str, model: str, items: int, tokens: int,
               ms: float, status: int) -> None:
        now = time.time()
        with self._lock:
            self._recent.appendleft(Record(now, endpoint, model, items, tokens, ms, status))
            self._hits.append((now, endpoint, items))
            self._latencies.append(ms)
            self.totals.requests += 1
            self.totals.items += max(items, 0)
            self.totals.tokens += max(tokens, 0)
            if status >= 400:
                self.totals.errors += 1

    def _rate(self, now: float, endpoint: str | None = None) -> float:
        horizon = now - self._window
        total = 0
        for at, ep, items in self._hits:
            if at < horizon:
                continue
            if endpoint is None or ep == endpoint:
                total += max(items, 1) if endpoint else 1
        return total / self._window

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, int(round((pct / 100) * (len(ordered) - 1)))))
        return ordered[index]

    def snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            latencies = list(self._latencies)
            recent = [r.as_dict() for r in list(self._recent)[:40]]
            totals = self.totals
            body = {
                "requests": totals.requests,
                "items": totals.items,
                "tokens": totals.tokens,
                "errors": totals.errors,
                "since": totals.since,
                "uptime_s": round(now - totals.since, 1),
            }
            emb_rate = self._rate(now, "/v1/embeddings")
            rerank_rate = self._rate(now, "/v1/rerank")
            req_rate = self._rate(now)
        return {
            "totals": body,
            "rates": {
                "requests_per_s": round(req_rate, 3),
                "items_per_s": round(emb_rate, 2),
                "embeddings_per_s": round(emb_rate, 2),
                "rerank_docs_per_s": round(rerank_rate, 2),
            },
            "latency": {
                "avg_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
                "p50_ms": self._percentile(latencies, 50),
                "p95_ms": self._percentile(latencies, 95),
                "samples": len(latencies),
            },
            "window_s": self._window,
            "recent": recent,
        }
