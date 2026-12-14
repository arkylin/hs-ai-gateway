"""Forwarding helpers for HS_MODE=proxy: one public port, two workers behind it."""

from __future__ import annotations

import requests
from fastapi.responses import JSONResponse


def error(status: int, message: str, err_type: str = "invalid_request_error",
          code: str | None = None, param: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type, "param": param, "code": code}},
    )


def forward(base: str, path: str, payload: dict, api_key: str = "",
            request=None) -> JSONResponse:
    """Hand the request to the worker that owns the model, keep its status and body.

    The worker receives *its own* key: a public proxy can require a different key
    from its clients than the workers accept, and forwarding the caller's token
    would turn every proxied request into a 401 behind the scenes.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = requests.post(base + path, json=payload, headers=headers, timeout=900)
    except requests.RequestException as exc:
        return error(502, f"backend {base} unreachable: {exc}", "api_error", "backend_unreachable")
    try:
        body = response.json()
    except ValueError:
        return error(502, f"backend {base} returned non-JSON: {response.text[:200]}",
                     "api_error", "backend_bad_response")
    if request is not None and response.status_code < 400 and isinstance(body, dict):
        # the proxy cannot measure the work itself, so it reads the worker's answer
        usage = body.get("usage") or {}
        items = 0
        if isinstance(body.get("data"), list):
            items = len(body["data"])
        elif isinstance(body.get("results"), list):
            items = len(body["results"])
        request.state.model = payload.get("model") or body.get("model") or ""
        request.state.items = items
        request.state.tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
    return JSONResponse(status_code=response.status_code, content=body)


def backend_info(url: str, timeout: float = 5.0) -> dict | None:
    try:
        return requests.get(url + "/healthz", timeout=timeout).json()
    except Exception:
        return None


def backend_local(url: str, api_key: str, timeout: float = 2.0) -> dict | None:
    """Live counters from a worker's own /api/local."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        response = requests.get(url + "/api/local", headers=headers, timeout=timeout)
        if response.status_code != 200:
            return None
        return response.json()
    except Exception:
        return None
