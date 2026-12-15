"""The HTTP surface: OpenAI-compatible embeddings and rerank, plus the monitor.

Three roles share one file (HS_MODE):

    all     both models in this process (small machines, CPU, development)
    embed   this process owns the embedding model
    rerank  this process owns the rerank model
    proxy   no models, only auth and forwarding to the two workers above
    monitor hardware only, no models at all
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from . import __version__, runtime
from .config import Settings
from .hardware import Hardware
from .inputs import InputParser
from .monitor import Monitor
from .proxy import backend_info, error, forward
from .schemas import (AccessRequest, ActivateRequest, ConfigRequest, DownloadRequest,
                      EmbeddingRequest, KeyCreateRequest, KeyPatchRequest, RerankRequest)
from .stats import Stats

STATIC = Path(__file__).parent / "static"
ALWAYS_OPEN = {"/healthz", "/livez", "/docs", "/openapi.json", "/redoc", "/favicon.ico", "/"}
# The pages themselves load without a key so the browser can show the key prompt.
# Their data endpoints stay behind the key unless HS_MONITOR_PUBLIC is set.
MONITOR_OPEN = {"/monitor", "/monitor/", "/monitor/app.css", "/monitor/app.js",
                "/models", "/models/", "/models/app.js", "/models/models.js"}
# Bare-path conveniences for clients that leave "/v1" out of their base URL.
# "/models" is deliberately absent: it is the model management page now, and
# rewriting it would hand browsers a JSON list instead of the page.
ALIASES = {
    "/embeddings": "/v1/embeddings",
    "/rerank": "/v1/rerank",
    "/chat/completions": "/v1/chat/completions",
}
COUNTED = {"/v1/embeddings": "/v1/embeddings", "/embeddings": "/v1/embeddings",
           "/v1/rerank": "/v1/rerank", "/rerank": "/v1/rerank"}


class Runtime_:
    """Everything one process needs, built once."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.stats = Stats()
        self.device = None
        self.embedder = None
        self.reranker = None
        self.supervisor = None
        self.downloader = None
        self.parser = InputParser(settings)
        self.started_at = time.time()
        # keys and address rules live in one JSON file; the first start seeds it
        # from HS_API_KEY so an upgrade never locks existing clients out
        from .keys import KeyStore  # noqa: PLC0415

        self.keys = KeyStore()
        self.keys.bootstrap(settings.api_key)

        mode = settings.mode
        if mode in ("embed", "all"):
            from .embedder import Embedder  # noqa: PLC0415
            self.embedder = Embedder(settings)
            self.device = self.embedder.device
        if mode in ("rerank", "all"):
            from .reranker import Reranker  # noqa: PLC0415
            self.reranker = Reranker(settings)
            self.device = self.device or self.reranker.device
        if mode in ("embed", "rerank", "all") and self.device is None:
            self.device = runtime.resolve_device(settings.device)

        # The controller owns the workers and the downloads. It is what a plain
        # `python -m hsgateway` gives you: no systemd, no shell script, and the
        # models can be swapped from the browser.
        if mode == "proxy" and settings.supervisor:
            from .downloads import Downloader  # noqa: PLC0415
            from .supervisor import Supervisor  # noqa: PLC0415

            self.supervisor = Supervisor(settings)
            self.downloader = Downloader(settings.models_dir)
            self.supervisor.start_all()

        self.hardware = Hardware(interval=settings.monitor_interval,
                                roles={os.getpid(): mode})
        self.monitor = Monitor(settings, self.stats, self.hardware,
                               embedder=self.embedder, reranker=self.reranker)
        if settings.monitor:
            self.monitor.start()

    def model_names(self) -> list[str]:
        names = []
        if self.embedder is not None:
            names.append(self.embedder.name)
        if self.reranker is not None:
            names.append(self.reranker.name)
        return names

    def model_entry(self, name: str) -> dict | None:
        created = 1764547200
        if self.embedder is not None and name == self.embedder.name:
            return {
                "id": self.embedder.name, "object": "model", "created": created,
                "owned_by": "hs-ai", "kind": "embedding",
                "dimensions": self.embedder.dims, "modalities": self.embedder.modalities,
                "prompt_names": self.embedder.prompt_names,
            }
        if self.reranker is not None and name == self.reranker.name:
            return {
                "id": self.reranker.name, "object": "model", "created": created,
                "owned_by": "hs-ai", "kind": "rerank", "modalities": ["text"],
                "max_tokens": self.settings.rerank_max_tokens,
                "aliases": list(self.reranker.aliases),
            }
        return None


def create_app(settings: Settings) -> tuple[FastAPI, Runtime_]:
    # a worker leaves on its own when the controller dies (see HS_PARENT_PID)
    runtime.watch_parent()
    rt = Runtime_(settings)
    app = FastAPI(title="hs-ai-gateway", version=__version__)

    # --- errors -----------------------------------------------------------
    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code = "model_not_found" if exc.status_code == 404 else None
        return error(exc.status_code, str(exc.detail), code=code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error(400, str(exc.errors()), code="invalid_request")

    # --- accounting -------------------------------------------------------
    @app.middleware("http")
    async def _account(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        path = COUNTED.get(request.url.path)
        if path is not None:
            state = request.state
            rt.stats.record(
                endpoint=path,
                model=getattr(state, "model", "") or "",
                items=int(getattr(state, "items", 0) or 0),
                tokens=int(getattr(state, "tokens", 0) or 0),
                ms=(time.perf_counter() - started) * 1000,
                status=response.status_code,
            )
        return response

    # --- health -----------------------------------------------------------
    @app.get("/livez")
    def livez() -> dict:
        return {"status": "ok", "version": __version__, "mode": settings.mode}

    @app.get("/healthz")
    def healthz() -> dict:
        if settings.mode == "proxy":
            embed = backend_info(settings.embed_url)
            rerank = backend_info(settings.rerank_url)
            return {
                "status": "ok" if embed and rerank else "degraded",
                "mode": "proxy",
                "backends": {
                    "embed": {"url": settings.embed_url, "ok": embed is not None, "detail": embed},
                    "rerank": {"url": settings.rerank_url, "ok": rerank is not None, "detail": rerank},
                },
            }
        body: dict[str, Any] = {"status": "ok", "mode": settings.mode,
                               "version": __version__, "device": rt.device}
        if rt.embedder is not None:
            info = rt.embedder.info()
            body["modalities"] = info["modalities"]
            body["embed_dtype"] = info["dtype"]
            body["embed"] = {"model": info["name"], "dimensions": info["dims"],
                             "prompt_names": len(info["prompt_names"])}
        if rt.reranker is not None:
            info = rt.reranker.info()
            body["rerank"] = {"model": info["name"], "max_tokens": info["max_tokens"],
                              "int8": info["int8"], "int8_layers": info["int8_layers"],
                              "aliases": info["aliases"], "batch": info["batch"]}
        body["models"] = rt.model_names()
        return body

    # --- models -----------------------------------------------------------
    @app.get("/v1/models")
    def list_models() -> dict:
        if settings.mode == "proxy":
            data: list[dict] = []
            import requests  # noqa: PLC0415
            for url in (settings.embed_url, settings.rerank_url):
                headers = ({"Authorization": f"Bearer {settings.backend_key}"}
                           if settings.backend_key else {})
                try:
                    data.extend(requests.get(url + "/v1/models", headers=headers, timeout=5).json()["data"])
                except Exception:
                    continue
            return {"object": "list", "data": data}
        entries = [entry for entry in (rt.model_entry(name) for name in rt.model_names()) if entry]
        return {"object": "list", "data": entries}

    @app.get("/v1/models/{model_id}")
    def get_model(model_id: str) -> dict:
        for entry in list_models()["data"]:
            if entry["id"] == model_id:
                return entry
        raise HTTPException(404, f"model {model_id!r} not found")

    # --- embeddings -------------------------------------------------------
    @app.post("/v1/embeddings")
    def embeddings(req: EmbeddingRequest, request: Request):
        if settings.mode == "proxy":
            return forward(settings.embed_url, "/v1/embeddings",
                           req.model_dump(exclude_none=True), settings.backend_key, request)
        embedder = rt.embedder
        if embedder is None:
            raise HTTPException(503, "this process does not serve embeddings "
                                     f"(HS_MODE={settings.mode})")
        if req.model not in (embedder.name,):
            raise HTTPException(404, f"model {req.model!r} is not an embedding model; "
                                     f"available: ['{embedder.name}']")
        if req.encoding_format not in ("float", "base64"):
            raise HTTPException(400, "encoding_format must be 'float' or 'base64'")
        native = embedder.dims
        if req.dimensions is not None and not 0 < req.dimensions <= native:
            raise HTTPException(400, f"dimensions must be between 1 and {native} "
                                     f"for {req.model}")
        if req.prompt_name is not None and req.prompt_name not in embedder.prompt_names:
            raise HTTPException(400, f"unknown prompt_name {req.prompt_name!r}; "
                                     f"available: {embedder.prompt_names}")

        inputs = rt.parser.build(req)
        started = time.perf_counter()
        matrix = embedder.encode(inputs, req.prompt_name)
        elapsed = time.perf_counter() - started
        if elapsed >= settings.slow_log_seconds:
            print(f"[slow] /v1/embeddings items={len(inputs)} took={elapsed:.2f}s",
                  file=sys.stderr, flush=True)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        if matrix.shape[0] != len(inputs):
            raise HTTPException(500, f"internal: expected {len(inputs)} vectors, "
                                     f"got {matrix.shape[0]}")
        if req.dimensions is not None and req.dimensions != native:
            matrix = matrix[:, : req.dimensions]
            matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

        if req.encoding_format == "base64":
            payload = [base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode("ascii")
                       for v in matrix]
        else:
            payload = [vector.tolist() for vector in matrix]
        tokens = embedder.count_tokens([text for text in inputs if isinstance(text, str)])
        request.state.model = req.model
        request.state.items = len(inputs)
        request.state.tokens = tokens
        return {
            "object": "list",
            "data": [{"object": "embedding", "index": i, "embedding": value}
                     for i, value in enumerate(payload)],
            "model": req.model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    # --- rerank -----------------------------------------------------------
    def _resolve_reranker(name: str):
        reranker = rt.reranker
        if reranker is None:
            raise HTTPException(503, "this process does not serve rerank "
                                     f"(HS_MODE={settings.mode})")
        if name != reranker.name and name not in reranker.aliases:
            raise HTTPException(404, f"model {name!r} is not a rerank model; "
                                     f"available: ['{reranker.name}'] + aliases "
                                     f"{sorted(reranker.aliases)}")
        return reranker

    @app.post("/v1/rerank")
    def rerank(req: RerankRequest, request: Request):
        if settings.mode == "proxy":
            return forward(settings.rerank_url, "/v1/rerank",
                           req.model_dump(exclude_none=True), settings.backend_key, request)
        reranker = _resolve_reranker(req.model)
        result = reranker.score(req.query, req.documents)
        texts = result.get("texts") or []
        if not texts:
            raise HTTPException(400, "documents must not be empty")
        scores = result["scores"]
        elapsed = result["elapsed"]
        lengths = result["lengths"]
        if elapsed >= settings.slow_log_seconds:
            print(f"[slow] /v1/rerank items={len(texts)} took={elapsed:.2f}s "
                  f"batches={result['batches']}", file=sys.stderr, flush=True)

        order = sorted(range(len(texts)), key=lambda i: -scores[i])
        if req.top_n:
            order = order[: req.top_n]
        tokens = _count_tokens(req.query, texts, rt.embedder, reranker)
        request.state.model = req.model
        request.state.items = len(texts)
        request.state.tokens = tokens
        return {
            "model": req.model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            "results": [
                {"index": i, "relevance_score": float(scores[i]),
                 "document": {"text": texts[i]}}
                for i in order
            ],
        }

    def _count_tokens(query: str, texts: list[str], embedder, reranker) -> int:
        if embedder is not None:
            return embedder.count_tokens([query, *texts])
        try:
            encoded = reranker.model.tokenizer([query, *texts], add_special_tokens=True)
            return int(sum(len(ids) for ids in encoded["input_ids"]))
        except Exception:
            return sum(len(t.split()) for t in [query, *texts])

    # --- explicit non-goals ----------------------------------------------
    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    def chat_not_supported() -> JSONResponse:
        return error(400, "this gateway serves embedding and rerank models only; "
                          "there is no chat/completions endpoint.",
                     code="endpoint_not_supported")

    # --- monitor ----------------------------------------------------------
    def _static(name: str, media: str) -> Response:
        path = STATIC / name
        if not path.is_file():
            raise HTTPException(404, f"missing static asset {name}")
        return Response(path.read_text(encoding="utf-8"), media_type=media)

    @app.get("/monitor", response_class=HTMLResponse)
    @app.get("/monitor/", response_class=HTMLResponse)
    def monitor_page() -> Response:
        return _static("index.html", "text/html; charset=utf-8")

    @app.get("/monitor/app.css")
    def monitor_css() -> Response:
        return _static("app.css", "text/css; charset=utf-8")

    @app.get("/monitor/app.js")
    def monitor_js() -> Response:
        return _static("app.js", "application/javascript; charset=utf-8")

    @app.get("/api/local")
    def api_local() -> dict:
        return rt.monitor.local_payload()

    def _monitor_payload(include_history: bool) -> dict:
        payload = rt.monitor.snapshot(include_history=include_history)
        if rt.supervisor is not None:
            # The controller knows each worker's real state (starting / ready /
            # failed); the proxy only sees whether it answers. Ship both so the
            # page can say "starting" instead of a bare "offline".
            payload["workers"] = [
                {k: v for k, v in worker.items() if k != "log"}
                for worker in rt.supervisor.snapshot()["workers"]
            ]
        return payload

    @app.get("/api/monitor")
    def api_monitor() -> dict:
        return _monitor_payload(include_history=True)

    @app.get("/api/monitor/stream")
    async def api_monitor_stream(request: Request) -> StreamingResponse:
        async def events():
            while True:
                if await request.is_disconnected():
                    break
                # one point per frame, not the whole HS_HISTORY_SIZE ring: the
                # page keeps its own history and appends what arrives
                payload = _monitor_payload(include_history=False)
                yield "data: " + json.dumps(payload, default=str) + "\n\n"
                await asyncio.sleep(max(0.25, settings.monitor_interval))
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # --- models page and administration -----------------------------------
    def _require_controller():
        if rt.supervisor is None:
            raise HTTPException(
                409,
                "this process is not the controller, so it cannot manage models. "
                "Start it with 'python -m hsgateway' (proxy + supervisor) instead of "
                "--no-supervisor.",
            )
        return rt.supervisor

    @app.get("/models", response_class=HTMLResponse)
    @app.get("/models/", response_class=HTMLResponse)
    def models_page() -> Response:
        return _static("models.html", "text/html; charset=utf-8")

    @app.get("/models/models.js")
    def models_js() -> Response:
        return _static("models.js", "application/javascript; charset=utf-8")

    def _residents() -> dict:
        return {
            "embed": {"model": settings.embed_model, "name": settings.embed_name},
            "rerank": {"model": settings.rerank_model, "name": settings.rerank_name},
        }

    @app.get("/api/admin/state")
    def admin_state() -> dict:
        from . import config_store, registry  # noqa: PLC0415

        supervisor = rt.supervisor
        return {
            "service": {
                "name": "hs-ai-gateway",
                "version": __version__,
                "hostname": socket.gethostname(),
                "mode": settings.mode,
                "uptime_s": round(time.time() - rt.started_at, 1),
                "auth_required": rt.keys.require_key(),
            },
            "controller": supervisor is not None,
            "workers": supervisor.snapshot()["workers"] if supervisor else [],
            "jobs": rt.downloader.list() if rt.downloader else [],
            "residents": _residents(),
            "models": registry.scan(settings.models_dir),
            "catalog": registry.catalog_for(),
            "models_dir": str(Path(settings.models_dir).expanduser().resolve()),
            "config_file": str(config_store.config_path()),
            "device": rt.device or settings.device,
        }

    @app.post("/api/admin/download")
    def admin_download(req: DownloadRequest) -> dict:
        _require_controller()
        if rt.downloader is None:
            raise HTTPException(409, "downloads are unavailable in this process")
        try:
            job = rt.downloader.submit(req.repo_id, req.kind)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return job.snapshot()

    @app.post("/api/admin/download/{job_id}/cancel")
    def admin_download_cancel(job_id: str) -> dict:
        _require_controller()
        if rt.downloader is None or not rt.downloader.cancel(job_id):
            raise HTTPException(404, "no such running job")
        return {"canceled": job_id}

    @app.post("/api/admin/activate")
    def admin_activate(req: ActivateRequest) -> dict:
        supervisor = _require_controller()
        try:
            return supervisor.activate(req.role, req.model, req.name)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/admin/worker/{role}/restart")
    def admin_restart(role: str) -> dict:
        supervisor = _require_controller()
        if role not in ("embed", "rerank"):
            raise HTTPException(400, "role must be embed or rerank")
        return {"restarted": supervisor.restart(role), "role": role}

    @app.post("/api/admin/worker/{role}/stop")
    def admin_stop(role: str) -> dict:
        supervisor = _require_controller()
        if role not in ("embed", "rerank"):
            raise HTTPException(400, "role must be embed or rerank")
        supervisor.stop(role)
        return {"stopped": role}

    @app.post("/api/admin/rescan")
    def admin_rescan() -> dict:
        from . import registry  # noqa: PLC0415
        from .downloads import prune_empty  # noqa: PLC0415

        prune_empty(settings.models_dir)
        return {"models": registry.scan(settings.models_dir)}

    @app.get("/api/admin/config")
    def admin_config_get() -> dict:
        from . import config_store  # noqa: PLC0415

        return {
            "path": str(config_store.config_path()),
            "file": config_store.read(),
            "effective": {
                "HS_MODELS_DIR": str(Path(settings.models_dir).expanduser().resolve()),
                "HS_PORT": settings.port,
                "HS_HOST": settings.host,
                "HS_DEVICE": settings.device,
                "HS_API_KEY": "set" if rt.keys.require_key() else "",
                "HS_ALLOW_IPS": ", ".join(rt.keys.allow_ips()) or "any",
                "HS_EMBED_MODEL": settings.embed_model,
                "HS_EMBED_NAME": settings.embed_name,
                "HS_RERANK_MODEL": settings.rerank_model,
                "HS_RERANK_NAME": settings.rerank_name,
                "HS_RERANK_INT8": settings.rerank_int8,
                "HS_MONITOR_PUBLIC": settings.monitor_public,
            },
        }

    @app.put("/api/admin/config")
    def admin_config_put(req: ConfigRequest) -> dict:
        from . import config_store  # noqa: PLC0415

        saved = config_store.write(req.values)
        restart_needed = [key for key in req.values
                          if key in ("HS_PORT", "HS_HOST", "HS_MODELS_DIR")]
        return {"path": str(config_store.config_path()), "values": saved,
                "restart_required": bool(restart_needed)}

    # -- access control: API keys and allow-lists ---------------------------

    @app.get("/api/admin/access")
    def admin_access_get() -> dict:
        return rt.keys.state()

    @app.put("/api/admin/access")
    def admin_access_put(req: AccessRequest) -> dict:
        if rt.keys.allow_ips_from_env():
            raise HTTPException(409, "HS_ALLOW_IPS 由环境变量固定，网页改不了；"
                                     "改 env 后重启，或删掉该变量再用这里管理")
        try:
            rules = rt.keys.set_allow_ips(req.allow_ips)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"allow_ips": rules, "allow_ips_from_env": False}

    @app.post("/api/admin/keys")
    def admin_key_create(req: KeyCreateRequest) -> dict:
        try:
            fresh = rt.keys.create(req.name, req.allowed_ips, req.key)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        body = fresh.public()
        body["key"] = fresh.key      # the only time the secret is returned
        return body

    @app.patch("/api/admin/keys/{key_id}")
    def admin_key_update(key_id: str, req: KeyPatchRequest) -> dict:
        try:
            return rt.keys.update(key_id, name=req.name, enabled=req.enabled,
                                  allowed_ips=req.allowed_ips).public()
        except KeyError as exc:
            raise HTTPException(404, "no such key") from exc
        except PermissionError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/admin/keys/{key_id}")
    def admin_key_delete(key_id: str) -> dict:
        try:
            removed = rt.keys.delete(key_id)
        except PermissionError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not removed:
            raise HTTPException(404, "no such key")
        return {"deleted": key_id}

    @app.get("/")
    def root() -> dict:
        return {
            "service": "hs-ai-gateway", "version": __version__, "mode": settings.mode,
            "monitor": "/monitor", "models_page": "/models",
            "health": "/healthz", "models": "/v1/models", "docs": "/docs",
        }

    app.state.runtime = rt
    return app, rt


def _client_ip(scope: dict, trust_proxy: bool = False) -> str:
    """The address the rules are checked against.

    Behind a reverse proxy every request appears to come from 127.0.0.1, so the
    forwarded headers are only trusted when HS_TRUST_PROXY says so - otherwise a
    caller could claim any address it liked.
    """
    if trust_proxy:
        headers = dict(scope.get("headers") or [])
        for name in (b"x-forwarded-for", b"x-real-ip"):
            raw = headers.get(name, b"").decode("latin-1").strip()
            if raw:
                return raw.split(",")[0].strip()
    client = scope.get("client") or ("", 0)
    return client[0] or ""


def _key_of(scope: dict) -> str | None:
    headers = dict(scope.get("headers") or [])
    auth = headers.get(b"authorization", b"").decode()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    api_key = headers.get(b"x-api-key", b"").decode().strip()
    if api_key:
        return api_key
    query = scope.get("query_string", b"").decode()
    for pair in query.split("&"):
        name, _, value = pair.partition("=")
        if name == "key":
            from urllib.parse import unquote_plus  # noqa: PLC0415
            return unquote_plus(value)
    return None


def build_asgi(settings: Settings):
    """Wrap the app with path aliases, API keys and address rules."""
    app, rt = create_app(settings)
    keystore = rt.keys
    trust_proxy = settings.trust_proxy

    async def handle(scope, receive, send):
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path in ALIASES:
            scope = dict(scope)
            scope["path"] = ALIASES[path]
            scope["raw_path"] = scope["path"].encode()
            path = scope["path"]

        open_now = path in ALWAYS_OPEN or path in MONITOR_OPEN
        if settings.monitor_public and (path.startswith("/api/monitor") or path == "/api/local"):
            open_now = True
        # The pages and their assets stay reachable so the browser can show the
        # key prompt and an "address not allowed" notice; only data is guarded.
        if not open_now:
            allowed, code, detail = keystore.authenticate(_key_of(scope),
                                                          _client_ip(scope, trust_proxy))
            if not allowed:
                status = 401 if code == "invalid_api_key" else 403
                body = json.dumps({"error": {"message": detail,
                                             "type": "invalid_request_error",
                                             "param": None, "code": code}}).encode()
                await send({"type": "http.response.start", "status": status,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await app(scope, receive, send)

    handle.state = app.state  # type: ignore[attr-defined]
    return handle, rt
