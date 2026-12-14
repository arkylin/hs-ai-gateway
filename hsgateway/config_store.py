"""Persisted settings.

The web UI has to survive a restart, so the choices it writes land in a small
JSON file instead of a shell script:

    ~/.hs-ai-gateway/config.json          (HS_CONFIG overrides the location)

Keys are the same names the environment uses (HS_EMBED_MODEL, HS_PORT, ...), and
a real environment variable always wins over the file, so a container or a
systemd unit can still override anything without editing the file.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

FILE_KEYS = (
    "HS_EMBED_MODEL", "HS_EMBED_NAME", "HS_EMBED_DTYPE",
    "HS_RERANK_MODEL", "HS_RERANK_NAME", "HS_RERANK_DTYPE", "HS_RERANK_INT8",
    "HS_MODELS_DIR", "HS_DEVICE", "HS_PORT", "HS_HOST",
    "HS_API_KEY", "HS_MONITOR", "HS_MONITOR_PUBLIC", "HS_MONITOR_INTERVAL",
    "HS_RERANK_BATCH", "HS_ENCODE_BATCH", "HS_BASE_PORT",
)


def config_path() -> Path:
    explicit = os.environ.get("HS_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".hs-ai-gateway" / "config.json"


def read() -> dict[str, Any]:
    path = config_path()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: value for key, value in data.items() if key in FILE_KEYS}


def apply_to_environ() -> dict[str, Any]:
    """Load the file into the environment without beating real variables."""
    data = read()
    for key, value in data.items():
        if value is None:
            continue
        os.environ.setdefault(key, str(value))
    return data


def write(values: dict[str, Any]) -> dict[str, Any]:
    """Merge and persist. Empty strings are stored as empty on purpose: that is
    how a user clears the API key from the UI."""
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    current = read()
    for key, value in values.items():
        if key not in FILE_KEYS:
            continue
        current[key] = value
    payload = json.dumps(current, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    # atomic replace: a half-written config would break the next start
    handle, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".config-", suffix=".json")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return current
