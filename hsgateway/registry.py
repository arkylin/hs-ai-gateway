"""What models exist on this machine, and which ones are worth suggesting.

A model is "embedding" when sentence-transformers can build a SentenceTransformer
from it, "rerank" when it is a sequence classifier (CrossEncoder). The check is
structural: read config.json, do not try to load 3 GB of weights.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CATALOG: list[dict[str, Any]] = [
    # embeddings
    {"id": "google/embeddinggemma-300m", "kind": "embed", "dims": 768,
     "note": "multilingual, 2k context, matches the reference deployment"},
    {"id": "BAAI/bge-m3", "kind": "embed", "dims": 1024,
     "note": "multilingual, dense + sparse, 8k context"},
    {"id": "intfloat/multilingual-e5-base", "kind": "embed", "dims": 768,
     "note": "solid small multilingual baseline"},
    {"id": "BAAI/bge-small-en-v1.5", "kind": "embed", "dims": 384,
     "note": "English only, tiny, fast on CPU"},
    {"id": "sentence-transformers/all-MiniLM-L6-v2", "kind": "embed", "dims": 384,
     "note": "90 MB; the usual smoke-test model"},
    # rerankers
    {"id": "BAAI/bge-reranker-v2-m3", "kind": "rerank",
     "note": "multilingual cross-encoder, 8k context"},
    {"id": "BAAI/bge-reranker-base", "kind": "rerank",
     "note": "previous generation, 278M"},
    {"id": "Alibaba-NLP/gte-multilingual-reranker-base", "kind": "rerank",
     "note": "compact multilingual reranker"},
    {"id": "cross-encoder/ms-marco-MiniLM-L-6-v2", "kind": "rerank",
     "note": "English, 90 MB; good for a first run"},
]


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return {}


def classify(path: Path) -> str:
    """embed | rerank | unknown, from the model's own config files."""
    config = _read_json(path / "config.json")
    architectures = config.get("architectures") or []
    if isinstance(architectures, list):
        for name in architectures:
            if isinstance(name, str) and "SequenceClassification" in name:
                return "rerank"
    if (path / "modules.json").is_file():
        return "embed"
    st_config = _read_json(path / "config_sentence_transformers.json")
    if st_config.get("model_type") == "CrossEncoder":
        return "rerank"
    if st_config.get("model_type") == "SentenceTransformer":
        return "embed"
    if config.get("architectures"):
        return "embed" if (path / "1_Pooling").is_dir() or (path / "sentence_bert_config.json").is_file() else "unknown"
    return "unknown"


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    return total


def scan(models_dir: Path) -> list[dict[str, Any]]:
    """Every directory under models_dir that looks like a model."""
    found: list[dict[str, Any]] = []
    root = Path(models_dir).expanduser()
    if not root.is_dir():
        return found
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if not (entry / "config.json").is_file():
            # nested layouts such as models/org/name
            nested = [child for child in entry.iterdir() if child.is_dir() and (child / "config.json").is_file()]
            for child in sorted(nested):
                found.append(_describe(child, root))
            continue
        found.append(_describe(entry, root))
    return found


def _describe(path: Path, root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "id": str(path.relative_to(root)).replace(os.sep, "/"),
        "path": str(path),
        "kind": classify(path),
        "bytes": dir_size(path),
    }
    config = _read_json(path / "config.json")
    info["architectures"] = (config.get("architectures") or [])[:2]
    dims = config.get("hidden_size") or config.get("dim") or config.get("d_model")
    if isinstance(dims, int):
        info["hidden_size"] = dims
    return info


def catalog_for(kind: str | None = None) -> list[dict[str, Any]]:
    if kind in ("embed", "rerank"):
        return [item for item in CATALOG if item["kind"] == kind]
    return list(CATALOG)


def resolve(spec: str, models_dir: Path) -> Path | None:
    """A catalog id, a bare directory name, or an absolute path -> directory."""
    candidate = Path(spec).expanduser()
    if candidate.is_dir():
        return candidate
    relative = Path(models_dir).expanduser() / spec
    if relative.is_dir():
        return relative
    return None
