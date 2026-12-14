"""Configuration.

Every knob is an environment variable and every variable is optional, so a
fresh copy of the repository runs on CPU with zero configuration:

    python -m hsgateway serve --mode monitor

Values come from, in order of precedence:

1. real environment variables,
2. an env file (HS_DOTENV, ./.env, or /etc/hs-ai-gateway/env).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

TRUTHY = {"1", "true", "yes", "on", "y", "t"}
MODES = ("all", "embed", "rerank", "proxy", "monitor")


def _load_env_file() -> None:
    """Load a dotenv-style file without pulling in python-dotenv."""
    candidates = []
    explicit = os.environ.get("HS_DOTENV")
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.append(Path.cwd() / ".env")
    candidates.append(Path("/etc/hs-ai-gateway/env"))
    for path in candidates:
        try:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, sep, value = line.partition("=")
            if not sep:
                continue
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            else:
                # strip trailing comments on unquoted values
                hash_at = value.find(" #")
                if hash_at != -1:
                    value = value[:hash_at].rstrip()
            os.environ.setdefault(key, value)


def _str(key: str, default: str) -> str:
    value = os.environ.get(key)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _int(key: str, default: int) -> int:
    try:
        return int(float(os.environ.get(key, "") or default))
    except (TypeError, ValueError):
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, "") or default)
    except (TypeError, ValueError):
        return default


def _bool(key: str, default: bool) -> bool:
    value = os.environ.get(key)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in TRUTHY


def _csv(key: str, default: str) -> tuple[str, ...]:
    raw = _str(key, default)
    return tuple(part.strip() for part in raw.split(",") if part.strip())


@dataclass
class Settings:
    # process / network
    # "proxy" is the controller: it spawns one worker per model, so a fresh
    # checkout runs the same way on Windows, macOS and Linux with no service
    # manager. Use "all" to load both models into a single process instead.
    mode: str = "proxy"
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str = ""
    backend_key: str = ""
    # behind nginx/Caddy the client address arrives in X-Forwarded-For; only
    # trust it when the operator says the proxy is there
    trust_proxy: bool = False
    workers: int = 1
    log_level: str = "info"

    # models
    models_dir: Path = Path("./models")
    # Defaults are the two models this gateway was built around. They are local
    # directory names: put the weights in HS_MODELS_DIR (or point HS_MODELS_DIR at
    # the directory that already holds them). A fresh machine with neither can
    # pick any other model on /models - the page lists what is on disk.
    embed_model: str = "embeddinggemma-2-st"
    embed_name: str = "embeddinggemma-2"
    embed_dtype: str = "auto"
    embed_dims: int = 0
    rerank_model: str = "hs-rerank-1"
    rerank_name: str = "hs-rerank-1"
    rerank_dtype: str = "auto"
    rerank_int8: bool = True
    rerank_aliases: tuple[str, ...] = ()

    # batching / limits
    encode_batch: int = 32
    text_token_budget: int = 8192
    max_text_tokens: int = 4096
    rerank_batch: int = 128
    rerank_token_budget: int = 8192
    rerank_max_tokens: int = 8192
    rerank_max_chars: int = 0
    slow_log_seconds: float = 1.0
    audio_sample_rate: int = 16000
    video_fps: float = 1.0
    video_max_frames: int = 8

    # runtime
    device: str = "auto"

    # supervisor / controller
    supervisor: bool = True
    base_port: int = 18101
    admin_open: bool = False

    # proxy
    embed_url: str = "http://127.0.0.1:8101"
    rerank_url: str = "http://127.0.0.1:8102"

    # monitor
    monitor: bool = True
    monitor_public: bool = False
    monitor_interval: float = 1.0
    history_size: int = 180

    # derived / cached
    labels: dict = field(default_factory=dict)

    @property
    def open_paths(self) -> set[str]:
        return {"/healthz", "/livez", "/docs", "/openapi.json", "/redoc"}

    def resolve_model(self, value: str) -> str:
        """Turn a bare directory name into a local path when it exists.

        Anything that is not an existing local directory is handed to
        sentence-transformers unchanged, so a Hugging Face repo id works too.
        """
        path = Path(value).expanduser()
        if path.is_dir():
            return str(path)
        candidate = self.models_dir / value
        if candidate.is_dir():
            return str(candidate)
        return value


def load_settings(mode: str | None = None, config: bool = True) -> Settings:
    _load_env_file()
    if config:
        # the web UI persists its choices here; real environment variables win
        from . import config_store  # noqa: PLC0415 - avoids a circular import

        config_store.apply_to_environ()
    chosen = (mode or _str("HS_MODE", "proxy")).lower()
    if chosen not in MODES:
        raise SystemExit(
            f"HS_MODE={chosen!r} is not one of {', '.join(MODES)}"
        )
    s = Settings()
    s.mode = chosen
    s.host = _str("HS_HOST", "0.0.0.0")
    s.port = _int("HS_PORT", 8000)
    s.api_key = _str("HS_API_KEY", "")
    # a proxy in front of workers that already have their own key needs to know it
    s.backend_key = _str("HS_BACKEND_KEY", s.api_key)
    s.trust_proxy = _bool("HS_TRUST_PROXY", False)
    s.workers = max(1, _int("HS_WORKERS", 1))
    s.log_level = _str("HS_LOG_LEVEL", "info")

    s.models_dir = Path(_str("HS_MODELS_DIR", "./models")).expanduser()
    s.embed_model = _str("HS_EMBED_MODEL", "embeddinggemma-2-st")
    s.embed_name = _str("HS_EMBED_NAME", "embeddinggemma-2")
    s.embed_dtype = _str("HS_EMBED_DTYPE", "auto").lower()
    s.embed_dims = _int("HS_EMBED_DIMS", 0)
    s.rerank_model = _str("HS_RERANK_MODEL", "hs-rerank-1")
    s.rerank_name = _str("HS_RERANK_NAME", "hs-rerank-1")
    s.rerank_dtype = _str("HS_RERANK_DTYPE", "auto").lower()
    s.rerank_int8 = _bool("HS_RERANK_INT8", True)
    s.rerank_aliases = _csv(
        "HS_RERANK_ALIASES",
        "reranker,reranker-v2-m3,bge-reranker-base,bge-reranker-v2-m3",
    )

    s.encode_batch = max(1, _int("HS_ENCODE_BATCH", 32))
    s.text_token_budget = max(1, _int("HS_TEXT_TOKEN_BUDGET", 8192))
    s.max_text_tokens = max(1, _int("HS_MAX_TEXT_TOKENS", 4096))
    s.rerank_batch = max(1, _int("HS_RERANK_BATCH", 128))
    s.rerank_token_budget = max(1, _int("HS_RERANK_TOKEN_BUDGET", 8192))
    s.rerank_max_tokens = max(2, _int("HS_RERANK_MAX_TOKENS", 8192))
    s.rerank_max_chars = max(0, _int("HS_RERANK_MAX_CHARS", 0))
    s.slow_log_seconds = _float("HS_SLOW_LOG_SECONDS", 1.0)
    s.audio_sample_rate = _int("HS_AUDIO_SAMPLE_RATE", 16000)
    s.video_fps = _float("HS_VIDEO_FPS", 1.0)
    s.video_max_frames = _int("HS_VIDEO_MAX_FRAMES", 8)

    s.device = _str("HS_DEVICE", "auto").lower()

    # worker processes get their spec on the command line; HS_MODEL_SPEC is the
    # path the controller handed them
    if os.environ.get("HS_MODEL_SPEC"):
        if chosen == "embed":
            s.embed_model = os.environ["HS_MODEL_SPEC"]
            s.embed_name = _str("HS_MODEL_NAME", s.embed_name)
        elif chosen == "rerank":
            s.rerank_model = os.environ["HS_MODEL_SPEC"]
            s.rerank_name = _str("HS_MODEL_NAME", s.rerank_name)

    s.supervisor = _bool("HS_SUPERVISOR", True)
    s.base_port = max(1024, _int("HS_BASE_PORT", 18101))
    s.admin_open = _bool("HS_ADMIN_OPEN", False)

    s.embed_url = _str("HS_EMBED_URL", "http://127.0.0.1:8101").rstrip("/")
    s.rerank_url = _str("HS_RERANK_URL", "http://127.0.0.1:8102").rstrip("/")

    s.monitor = _bool("HS_MONITOR", True)
    s.monitor_public = _bool("HS_MONITOR_PUBLIC", False)
    s.monitor_interval = max(0.25, _float("HS_MONITOR_INTERVAL", 1.0))
    s.history_size = max(30, _int("HS_HISTORY_SIZE", 180))
    return s
