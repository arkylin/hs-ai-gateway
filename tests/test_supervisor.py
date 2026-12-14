"""Controller logic that does not need torch: ports, activation, snapshots."""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hsgateway import config_store, registry  # noqa: E402
from hsgateway.config import load_settings  # noqa: E402
from hsgateway.supervisor import Supervisor, Worker, _free_port  # noqa: E402


def _fake_model(path: Path, architectures, modules=False):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"architectures": architectures, "hidden_size": 384}), encoding="utf-8")
    if modules:
        (path / "modules.json").write_text("[]", encoding="utf-8")


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HS_MODE", "proxy")
    monkeypatch.setenv("HS_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    return load_settings("proxy", config=False)


def test_free_port_is_actually_bindable():
    port = _free_port(18101)
    assert 18101 <= port < 18141
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))       # nothing is holding it


def test_free_port_moves_away_from_a_busy_port(settings):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", settings.base_port))
        sock.listen(1)
        assert _free_port(settings.base_port) != settings.base_port


def test_activate_rejects_a_model_that_is_not_downloaded(settings):
    supervisor = Supervisor(settings)
    with pytest.raises(ValueError, match="not downloaded"):
        supervisor.activate("embed", "definitely/missing")


def test_activate_rejects_the_wrong_kind(settings, tmp_path):
    _fake_model(tmp_path / "models" / "a-reranker", ["BertForSequenceClassification"])
    supervisor = Supervisor(settings)
    with pytest.raises(ValueError, match="rerank"):
        supervisor.activate("embed", "a-reranker")


def test_activate_persists_the_choice(settings, tmp_path, monkeypatch):
    _fake_model(tmp_path / "models" / "local-embed", ["BertModel"], modules=True)
    supervisor = Supervisor(settings)
    supervisor.workers["embed"] = Worker("embed", 18111, "old", "old-name")
    monkeypatch.setattr(supervisor, "restart", lambda role: True)

    result = supervisor.activate("embed", "local-embed", "my-embed")
    assert result["name"] == "my-embed"
    assert result["started"] is True

    stored = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert stored["HS_EMBED_NAME"] == "my-embed"
    assert stored["HS_EMBED_MODEL"].endswith("local-embed")
    assert settings.embed_name == "my-embed"


def test_activate_defaults_the_public_name_to_the_directory(settings, tmp_path, monkeypatch):
    _fake_model(tmp_path / "models" / "BAAI" / "bge-m3", ["BertModel"], modules=True)
    supervisor = Supervisor(settings)
    supervisor.workers["embed"] = Worker("embed", 18111, "old", "old")
    monkeypatch.setattr(supervisor, "restart", lambda role: True)

    result = supervisor.activate("embed", "BAAI/bge-m3")
    assert result["name"] == "bge-m3"


def test_worker_snapshot_shape(settings):
    worker = Worker("rerank", 18102, "/models/x", "x")
    body = worker.snapshot()
    assert body["role"] == "rerank"
    assert body["state"] == "stopped"
    assert body["url"] == "http://127.0.0.1:18102"
    assert body["pid"] is None
    assert body["log"] == []


def test_supervisor_snapshot_lists_roles(settings):
    supervisor = Supervisor(settings)
    supervisor.workers["embed"] = Worker("embed", 18101, "a", "a")
    supervisor.workers["rerank"] = Worker("rerank", 18102, "b", "b")
    body = supervisor.snapshot()
    assert [item["role"] for item in body["workers"]] == ["embed", "rerank"]
    assert body["base_port"] == settings.base_port


def test_resolve_model_prefers_the_models_dir(settings):
    resolved = settings.resolve_model("BAAI/missing-but-local")
    assert resolved == "BAAI/missing-but-local"       # unchanged: it is a repo id
