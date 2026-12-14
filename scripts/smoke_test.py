#!/usr/bin/env python3
"""End-to-end check against a running gateway.

    python scripts/smoke_test.py --url http://127.0.0.1:8000 --key sk-local

Exits 0 only when every check passes, so it works in CI and in a deploy hook.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import requests


class Check:
    def __init__(self) -> None:
        self.failures = 0
        self.passes = 0

    def __call__(self, name: str, ok: bool, detail: str = "") -> bool:
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}" + (f"  {detail}" if detail else ""), flush=True)
        if ok:
            self.passes += 1
        else:
            self.failures += 1
        return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default="")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    base = args.url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if args.key:
        headers["Authorization"] = f"Bearer {args.key}"
    check = Check()

    try:
        started = time.perf_counter()
        health = requests.get(base + "/healthz", timeout=args.timeout).json()
        check("healthz", health.get("status") == "ok",
              f"{time.perf_counter() - started:.2f}s mode={health.get('mode')}")
    except Exception as exc:
        check("healthz", False, f"{type(exc).__name__}: {exc}")
        print("\nthe service is not answering; nothing else can be checked", flush=True)
        return 1

    try:
        models = requests.get(base + "/v1/models", headers=headers, timeout=args.timeout).json()
        ids = [entry["id"] for entry in models.get("data", [])]
        check("models", bool(ids), ", ".join(ids))
    except Exception as exc:
        ids = []
        check("models", False, f"{type(exc).__name__}: {exc}")

    if args.key:
        unauth = requests.get(base + "/v1/models", timeout=args.timeout)
        check("auth enforced", unauth.status_code == 401,
              f"without a key -> HTTP {unauth.status_code}")

    embed_models = [i for i in ids if "rerank" not in i]
    if embed_models:
        model = embed_models[0]
        try:
            started = time.perf_counter()
            body = requests.post(
                base + "/v1/embeddings", headers=headers, timeout=args.timeout,
                data=json.dumps({"model": model, "input": ["hello world", "第二个输入"]}),
            ).json()
            elapsed = time.perf_counter() - started
            data = body.get("data", [])
            dims = len(data[0]["embedding"]) if data else 0
            check("embeddings", len(data) == 2 and dims > 0,
                  f"{len(data)} vectors, dim {dims}, {elapsed * 1000:.0f} ms")
        except Exception as exc:
            check("embeddings", False, f"{type(exc).__name__}: {exc}")

        try:
            body = requests.post(
                base + "/v1/embeddings", headers=headers, timeout=args.timeout,
                data=json.dumps({"model": model, "input": ["hello"], "encoding_format": "base64"}),
            ).json()
            first = body.get("data", [{}])[0].get("embedding", "")
            check("embeddings/base64", isinstance(first, str) and len(first) > 16,
                  f"{len(first)} chars")
        except Exception as exc:
            check("embeddings/base64", False, f"{type(exc).__name__}: {exc}")

    rerank_models = [i for i in ids if "rerank" in i]
    if rerank_models:
        try:
            started = time.perf_counter()
            body = requests.post(
                base + "/v1/rerank", headers=headers, timeout=args.timeout,
                data=json.dumps({
                    "model": rerank_models[0],
                    "query": "部署嵌入服务",
                    "documents": ["今天天气不错", "这台机器部署了嵌入与重排服务", "显卡是 GTX 1080"],
                }),
            ).json()
            elapsed = time.perf_counter() - started
            results = body.get("results", [])
            best = results[0] if results else {}
            score = best.get("relevance_score")
            score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "—"
            check("rerank", bool(results) and best.get("index") == 1,
                  f"top={best.get('index')} score={score_text} {elapsed * 1000:.0f} ms")
        except Exception as exc:
            check("rerank", False, f"{type(exc).__name__}: {exc}")

    try:
        monitor = requests.get(base + "/api/monitor", headers=headers, timeout=args.timeout).json()
        hardware = monitor.get("hardware", {})
        check("monitor", "service" in monitor,
              f"gpus={len(hardware.get('gpus', []))} "
              f"history={len(monitor.get('history', []))}")
    except Exception as exc:
        check("monitor", False, f"{type(exc).__name__}: {exc}")

    print(f"\n{check.passes} passed, {check.failures} failed", flush=True)
    return 0 if check.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
