"""Fast checks that need neither torch nor a GPU.

    python -m pytest tests -q
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hsgateway import config_store, registry  # noqa: E402
from hsgateway.config import Settings, load_settings  # noqa: E402
from hsgateway.inputs import InputParser  # noqa: E402
from hsgateway.schemas import EmbeddingRequest, RerankRequest  # noqa: E402
from hsgateway.stats import Stats  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Never read the developer's real ~/.hs-ai-gateway/config.json."""
    config = tmp_path / "config.json"
    monkeypatch.setenv("HS_CONFIG", str(config))
    for key in ("HS_MODE", "HS_PORT", "HS_API_KEY", "HS_BACKEND_KEY", "HS_MODELS_DIR",
                "HS_EMBED_MODEL", "HS_EMBED_NAME", "HS_RERANK_MODEL", "HS_RERANK_NAME",
                "HS_SUPERVISOR", "HS_BASE_PORT", "HS_MONITOR", "HS_MONITOR_PUBLIC"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    return config


def test_defaults_are_portable():
    settings = load_settings()
    assert settings.mode == "proxy"          # controller: workers + downloads
    assert settings.port == 8000
    assert settings.api_key == ""
    assert settings.backend_key == ""        # falls back to the public key
    assert settings.supervisor is True
    assert settings.embed_name == "embeddinggemma-2"
    assert settings.rerank_name == "hs-rerank-1"
    assert settings.monitor is True


def test_backend_key_falls_back_to_public_key(monkeypatch):
    monkeypatch.setenv("HS_API_KEY", "public")
    monkeypatch.delenv("HS_BACKEND_KEY", raising=False)
    assert load_settings().backend_key == "public"

    monkeypatch.setenv("HS_BACKEND_KEY", "worker")
    assert load_settings().backend_key == "worker"


def test_mode_validation(monkeypatch):
    monkeypatch.setenv("HS_MODE", "nonsense")
    with pytest.raises(SystemExit):
        load_settings()


def test_model_resolution_prefers_local_directory(tmp_path):
    (tmp_path / "models" / "local-model").mkdir(parents=True)
    settings = Settings(models_dir=tmp_path / "models")
    assert settings.resolve_model("local-model").endswith("local-model")
    # unknown names stay untouched so Hugging Face ids keep working
    assert settings.resolve_model("BAAI/bge-m3") == "BAAI/bge-m3"


def test_embedding_input_shapes():
    parser = InputParser(Settings())
    assert parser.build(EmbeddingRequest(input="one")) == ["one"]
    assert parser.build(EmbeddingRequest(input=["a", "b"])) == ["a", "b"]
    fused = parser.build(EmbeddingRequest(input=[{"role": "user", "content": "hi"}]))
    assert len(fused) == 1
    with pytest.raises(Exception):
        parser.build(EmbeddingRequest())


def test_stats_rates_and_percentiles():
    stats = Stats(window=10.0)
    for i in range(4):
        stats.record("/v1/embeddings", "m", items=3, tokens=9, ms=10.0 * (i + 1), status=200)
    stats.record("/v1/rerank", "r", items=2, tokens=4, ms=5.0, status=200)
    snapshot = stats.snapshot()
    assert snapshot["totals"]["requests"] == 5
    assert snapshot["totals"]["items"] == 14
    assert snapshot["rates"]["embeddings_per_s"] == pytest.approx(1.2, abs=0.05)
    assert snapshot["latency"]["p95_ms"] == 40.0
    assert len(snapshot["recent"]) == 5


def test_error_status_counted():
    stats = Stats()
    stats.record("/v1/embeddings", "m", 0, 0, 3.0, 400)
    assert stats.snapshot()["totals"]["errors"] == 1


def test_rerank_request_defaults():
    req = RerankRequest(query="q", documents=["a", {"text": "b"}])
    assert req.top_n is None
    assert req.model  # defaults to the configured rerank name


# --- config file -----------------------------------------------------------

def test_config_file_round_trip_and_env_precedence(isolated_config):
    config_store.write({"HS_EMBED_NAME": "from-file", "HS_PORT": 9001})
    assert json.loads(isolated_config.read_text(encoding="utf-8"))["HS_EMBED_NAME"] == "from-file"

    settings = load_settings()
    assert settings.embed_name == "from-file"      # file applies
    assert settings.port == 9001

    os.environ["HS_EMBED_NAME"] = "from-env"       # a real variable wins
    try:
        assert load_settings().embed_name == "from-env"
    finally:
        del os.environ["HS_EMBED_NAME"]


def test_config_file_ignores_unknown_keys(isolated_config):
    config_store.write({"HS_NOT_A_KEY": "x", "HS_RERANK_NAME": "keep-me"})
    stored = json.loads(isolated_config.read_text(encoding="utf-8"))
    assert "HS_NOT_A_KEY" not in stored
    assert stored["HS_RERANK_NAME"] == "keep-me"


# --- registry --------------------------------------------------------------

def _fake_model(path: Path, architectures, modules=False):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"architectures": architectures, "hidden_size": 384}), encoding="utf-8")
    if modules:
        (path / "modules.json").write_text("[]", encoding="utf-8")
    return path


def test_registry_classifies_and_scans(tmp_path):
    root = tmp_path / "models"
    _fake_model(root / "embed-a", ["BertModel"], modules=True)
    _fake_model(root / "rerank-a", ["BertForSequenceClassification"])
    scan = {item["id"]: item for item in registry.scan(root)}

    assert scan["embed-a"]["kind"] == "embed"
    assert scan["rerank-a"]["kind"] == "rerank"
    assert scan["embed-a"]["bytes"] > 0


def test_registry_scan_skips_non_models(tmp_path):
    root = tmp_path / "models"
    (root / "empty-dir").mkdir(parents=True)
    (root / "loose.txt").write_text("x", encoding="utf-8")
    _fake_model(root / "real", ["BertModel"], modules=True)
    assert [item["id"] for item in registry.scan(root)] == ["real"]


def test_registry_resolve_shapes(tmp_path):
    root = tmp_path / "models"
    local = _fake_model(root / "BAAI" / "bge-m3", ["BertModel"], modules=True)
    assert registry.resolve("BAAI/bge-m3", root) == local
    assert registry.resolve(str(local), tmp_path / "elsewhere") == local
    assert registry.resolve("nothing-here", root) is None


def test_catalog_entries_have_kind_and_id():
    for item in registry.catalog_for():
        assert item["kind"] in ("embed", "rerank")
        assert "/" in item["id"]
    assert len(registry.catalog_for("embed")) < len(registry.catalog_for())
