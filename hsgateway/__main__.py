"""Command line entry point.

    python -m hsgateway                     # controller: workers + proxy + pages
    python -m hsgateway serve --no-supervisor --mode all      # one process, both models
    python -m hsgateway worker --role embed --port 18101 --model ./models/minilm
    python -m hsgateway download --embed BAAI/bge-m3
    python -m hsgateway info

The controller is the default on purpose: it is the shape that needs no systemd,
no shell script and no service manager, so the same command works on Windows,
macOS and Linux.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .config import MODES, load_settings


def _banner(settings, rt) -> None:
    line = "=" * 70
    print(line, flush=True)
    print(f" HS AI Gateway {__version__}  mode={settings.mode}  pid={os.getpid()}", flush=True)
    print(line, flush=True)
    if rt is not None:
        for role, obj in (("embed", rt.embedder), ("rerank", rt.reranker)):
            if obj is None:
                continue
            info = obj.info()
            print(f" {role:<7} {info['name']}  {info['dtype']}  {info.get('device')}  "
                  f"{info.get('path')}", flush=True)
        if rt.embedder is None and rt.reranker is None:
            print(" models   none in this process (controller / proxy / monitor)", flush=True)
        if rt.supervisor is not None:
            print(" workers  starting in the background, watch them on the page", flush=True)
    scheme_host = settings.host if settings.host not in ("0.0.0.0", "::") else "localhost"
    print(f" api     http://{scheme_host}:{settings.port}/v1", flush=True)
    print(f" monitor http://{scheme_host}:{settings.port}/monitor", flush=True)
    print(f" models  http://{scheme_host}:{settings.port}/models", flush=True)
    print(f" auth    {'bearer key required' if settings.api_key else 'OPEN (no HS_API_KEY set)'}",
          flush=True)
    print(line, flush=True)


def _run_asgi(settings, asgi) -> int:
    import uvicorn  # noqa: PLC0415

    uvicorn.run(asgi, host=settings.host, port=settings.port,
                log_level=settings.log_level or "info", access_log=False)
    return 0


def cmd_serve(args) -> int:
    if args.mode:
        os.environ["HS_MODE"] = args.mode
    elif args.no_supervisor:
        # "no supervisor" only makes sense when this process serves the models:
        # a proxy without workers would forward to nothing
        os.environ.setdefault("HS_MODE", "all")
    if args.host:
        os.environ["HS_HOST"] = args.host
    if args.port:
        os.environ["HS_PORT"] = str(args.port)
    if args.api_key is not None:
        os.environ["HS_API_KEY"] = args.api_key
    if args.device:
        os.environ["HS_DEVICE"] = args.device
    if args.models_dir:
        os.environ["HS_MODELS_DIR"] = args.models_dir
    if args.monitor_public:
        os.environ["HS_MONITOR_PUBLIC"] = "1"
    if args.no_supervisor:
        os.environ["HS_SUPERVISOR"] = "0"

    settings = load_settings()
    from .app import build_asgi  # noqa: PLC0415

    asgi, rt = build_asgi(settings)
    _banner(settings, rt)
    try:
        return _run_asgi(settings, asgi)
    finally:
        if rt.supervisor is not None:
            rt.supervisor.stop_all()


def cmd_worker(args) -> int:
    """One model in one process. The controller spawns this; you rarely do."""
    role = args.role
    os.environ["HS_MODE"] = role
    os.environ["HS_HOST"] = args.host or "127.0.0.1"
    os.environ["HS_PORT"] = str(args.port)
    os.environ["HS_MODEL_SPEC"] = args.model
    os.environ["HS_MODEL_NAME"] = args.name or Path(args.model).name
    os.environ.setdefault("HS_MONITOR", "0")
    os.environ.setdefault("HS_API_KEY", "")
    os.environ["HS_SUPERVISOR"] = "0"
    if args.device:
        os.environ["HS_DEVICE"] = args.device

    settings = load_settings(role)
    from .app import build_asgi  # noqa: PLC0415

    asgi, rt = build_asgi(settings)
    print(f"[worker] {role} {settings.embed_name if role == 'embed' else settings.rerank_name} "
          f"on http://{settings.host}:{settings.port} pid={os.getpid()}", flush=True)
    return _run_asgi(settings, asgi)


def cmd_download(args) -> int:
    settings = load_settings("monitor", config=not args.no_config)
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
    except ImportError:
        print("huggingface_hub is missing: pip install huggingface_hub", file=sys.stderr)
        return 1

    wanted = [("embed", args.embed or settings.embed_model),
              ("rerank", args.rerank or settings.rerank_model)]
    if args.only:
        wanted = [pair for pair in wanted if pair[0] == args.only]
    code = 0
    for role, value in wanted:
        # resolve through the models directory too: the defaults are bare
        # directory names, not paths, and must not look like repo ids
        resolved = Path(settings.resolve_model(value)).expanduser()
        if resolved.is_dir():
            print(f"[skip] {role}: {resolved} already exists locally", flush=True)
            continue
        target = Path(settings.models_dir).expanduser() / Path(value).name
        target.mkdir(parents=True, exist_ok=True)
        print(f"[get ] {role}: {value} -> {target}", flush=True)
        try:
            snapshot_download(repo_id=value, local_dir=str(target))
        except Exception as exc:
            print(f"[fail] {role}: {type(exc).__name__}: {exc}", file=sys.stderr)
            code = 1
    return code


def cmd_init(args) -> int:
    """Create the directories and a config file, then say what to do next."""
    from . import config_store, registry  # noqa: PLC0415

    settings = load_settings("monitor", config=False)
    models_dir = Path(args.models_dir).expanduser() if args.models_dir else settings.models_dir
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"cannot create the model directory {models_dir}: {exc}\n"
              "pick a writable path with --models-dir", file=sys.stderr)
        return 1
    values = {"HS_MODELS_DIR": str(models_dir.resolve())}
    if args.api_key is not None:
        values["HS_API_KEY"] = args.api_key
    if args.port:
        try:
            values["HS_PORT"] = int(args.port)
        except (TypeError, ValueError):
            print(f"--port {args.port!r} is not a number", file=sys.stderr)
            return 1
    try:
        saved = config_store.write(values)
    except OSError as exc:
        print(f"cannot write the config file {config_store.config_path()}: {exc}\n"
              "set HS_CONFIG to a writable path and try again", file=sys.stderr)
        return 1
    print(f"config   {config_store.config_path()}")
    print(f"models   {models_dir.resolve()}")
    existing = registry.scan(models_dir)
    if existing:
        print(f"found    {len(existing)} model(s) already on disk")
    else:
        print("found    none yet - open /models and pick one to download")
    print("\nstart the gateway with:\n\n    python -m hsgateway\n")
    if saved.get("HS_API_KEY") is None:
        print("(no API key set: the service is open. Set HS_API_KEY in the config "
              "or pass --api-key to close it.)")
    return 0


def cmd_info(args) -> int:
    settings = load_settings(args.mode or "monitor", config=not args.no_config)
    from .hardware import Hardware  # noqa: PLC0415
    from . import registry  # noqa: PLC0415

    hardware = Hardware(interval=1.0)
    hardware.sample()
    body = {
        "version": __version__,
        "settings": {
            "mode": settings.mode,
            "host": settings.host,
            "port": settings.port,
            "device": settings.device,
            "models_dir": str(settings.models_dir),
            "embed_model": settings.embed_model,
            "embed_name": settings.embed_name,
            "embed_dtype": settings.embed_dtype,
            "rerank_model": settings.rerank_model,
            "rerank_name": settings.rerank_name,
            "rerank_dtype": settings.rerank_dtype,
            "rerank_int8": settings.rerank_int8,
            "api_key": "set" if settings.api_key else "empty",
            "monitor": settings.monitor,
            "monitor_public": settings.monitor_public,
            "supervisor": settings.supervisor,
            "base_port": settings.base_port,
        },
        "models": registry.scan(settings.models_dir),
        "hardware": hardware.snapshot(),
    }
    print(json.dumps(body, indent=2, ensure_ascii=False, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hs-ai-gateway",
        description="OpenAI-compatible embedding + rerank gateway with downloads "
                    "and a live monitor, managed from the browser.",
    )
    parser.add_argument("--version", action="version", version=f"hs-ai-gateway {__version__}")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="run the gateway (controller by default)")
    serve.add_argument("--mode", choices=list(MODES), help="all | embed | rerank | proxy | monitor")
    serve.add_argument("--host", help="bind address (default 0.0.0.0)")
    serve.add_argument("--port", type=int, help="bind port (default 8000)")
    serve.add_argument("--api-key", help="bearer key; pass an empty string to disable auth")
    serve.add_argument("--device", help="auto | cuda | cuda:1 | cpu | mps")
    serve.add_argument("--models-dir", help="directory holding the models")
    serve.add_argument("--monitor-public", action="store_true",
                       help="serve /api/monitor without an API key")
    serve.add_argument("--no-supervisor", action="store_true",
                       help="do not spawn workers; load models in this process instead")
    serve.set_defaults(func=cmd_serve)

    worker = sub.add_parser("worker", help="run exactly one model (used by the controller)")
    worker.add_argument("--role", required=True, choices=["embed", "rerank"])
    worker.add_argument("--port", type=int, required=True)
    worker.add_argument("--model", required=True, help="local directory or repo id")
    worker.add_argument("--name", help="public model id clients send")
    worker.add_argument("--host", default="127.0.0.1")
    worker.add_argument("--device", help="auto | cuda | cpu | mps")
    worker.set_defaults(func=cmd_worker)

    download = sub.add_parser("download", help="fetch models from Hugging Face")
    download.add_argument("--embed", help="embedding model repo id")
    download.add_argument("--rerank", help="rerank model repo id")
    download.add_argument("--only", choices=["embed", "rerank"], help="fetch just one of them")
    download.add_argument("--no-config", action="store_true",
                          help="ignore the saved config file")
    download.set_defaults(func=cmd_download)

    init = sub.add_parser("init", help="create the directories and config file")
    init.add_argument("--models-dir", help="where the weights live")
    init.add_argument("--api-key", help="bearer key to store")
    init.add_argument("--port", help="port to store")
    init.set_defaults(func=cmd_init)

    info = sub.add_parser("info", help="print the effective settings, models and hardware")
    info.add_argument("--mode", choices=list(MODES))
    info.add_argument("--no-config", action="store_true", help="ignore the saved config file")
    info.set_defaults(func=cmd_info)

    gui = sub.add_parser("open", help="open the browser on the running gateway")
    gui.add_argument("--port", type=int, help="port of a running gateway")
    gui.set_defaults(func=cmd_open)
    return parser


def cmd_open(args) -> int:
    import webbrowser  # noqa: PLC0415

    settings = load_settings("monitor", config=False)
    port = args.port or settings.port
    url = f"http://localhost:{port}/models"
    print(url, flush=True)
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001 - headless machines have no browser
        return 0
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        # bare invocation runs the service, which is what most people expect
        args = parser.parse_args((argv or []) + ["serve"] if argv is not None else ["serve"])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
