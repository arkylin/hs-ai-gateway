"""HTTP surface, without a GPU: pages, admin API, download queue."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from hsgateway.app import build_asgi  # noqa: E402
from hsgateway.config import load_settings  # noqa: E402
from hsgateway.downloads import Downloader  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A monitor-mode process: no torch, no workers, no network."""
    monkeypatch.setenv("HS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HS_MODE", "monitor")
    monkeypatch.setenv("HS_SUPERVISOR", "0")
    monkeypatch.setenv("HS_MONITOR", "0")          # no sampling thread in tests
    monkeypatch.setenv("HS_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HS_API_KEY", "")
    monkeypatch.chdir(tmp_path)
    settings = load_settings("monitor", config=False)
    asgi, _runtime = build_asgi(settings)
    with TestClient(asgi) as test_client:
        yield test_client


def test_health_and_root(client):
    health = client.get("/healthz").json()
    assert health["status"] == "ok"
    assert health["mode"] == "monitor"
    root = client.get("/").json()
    assert root["models_page"] == "/models"


def test_pages_are_served(client):
    for path in ("/monitor", "/models"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert "HS AI Gateway" in response.text
    for path in ("/monitor/app.css", "/monitor/app.js", "/models/models.js"):
        assert client.get(path).status_code == 200, path


def test_models_page_names_both_endpoints(client):
    text = client.get("/models").text
    assert "/api/admin/state" in text or "/models/models.js" in text
    assert "/monitor" in text          # the link back to the live view


def test_admin_state_without_controller(client):
    state = client.get("/api/admin/state").json()
    assert state["controller"] is False
    assert state["workers"] == []
    assert isinstance(state["models"], list)
    assert state["residents"]["embed"]["name"]
    assert state["catalog"]


def test_admin_actions_need_the_controller(client):
    for method, path, body in (
        ("post", "/api/admin/download", {"repo_id": "BAAI/bge-m3"}),
        ("post", "/api/admin/activate", {"role": "embed", "model": "x"}),
        ("post", "/api/admin/worker/embed/restart", None),
        ("post", "/api/admin/worker/embed/stop", None),
    ):
        response = getattr(client, method)(path, json=body) if body else getattr(client, method)(path)
        assert response.status_code == 409, path
        assert "controller" in response.json()["error"]["message"]


def test_worker_role_is_validated(client):
    assert client.post("/api/admin/worker/nonsense/restart").status_code in (409, 400)


def test_config_endpoints_round_trip(client, tmp_path):
    response = client.put("/api/admin/config", json={"values": {"HS_EMBED_NAME": "custom"}})
    assert response.status_code == 200
    body = response.json()
    assert body["values"]["HS_EMBED_NAME"] == "custom"
    assert body["restart_required"] is False
    stored = client.get("/api/admin/config").json()
    assert stored["file"]["HS_EMBED_NAME"] == "custom"


def test_config_flags_restart_for_network_keys(client):
    body = client.put("/api/admin/config", json={"values": {"HS_PORT": 8123}}).json()
    assert body["restart_required"] is True


def test_api_key_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HS_MODE", "monitor")
    monkeypatch.setenv("HS_SUPERVISOR", "0")
    monkeypatch.setenv("HS_MONITOR", "0")
    monkeypatch.setenv("HS_API_KEY", "secret-key")
    monkeypatch.chdir(tmp_path)
    settings = load_settings("monitor", config=False)
    asgi, _runtime = build_asgi(settings)
    with TestClient(asgi) as client:
        assert client.get("/api/admin/state").status_code == 401
        assert client.get("/monitor").status_code == 200          # page stays reachable
        assert client.get("/models").status_code == 200
        assert client.get("/api/admin/state",
                          headers={"Authorization": "Bearer secret-key"}).status_code == 200
        assert client.get("/api/admin/state",
                          headers={"X-API-Key": "secret-key"}).status_code == 200


# --- download queue --------------------------------------------------------

def test_downloader_runs_a_job_without_touching_the_network(tmp_path, monkeypatch):
    """The queue, the states and the byte accounting, with the hub stubbed out."""
    import huggingface_hub

    def fake_snapshot_download(repo_id, local_dir, **kwargs):
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text('{"architectures": ["BertModel"]}', encoding="utf-8")
        (target / "modules.json").write_text("[]", encoding="utf-8")
        (target / "weights.bin").write_bytes(b"\0" * 4096)      # gives the progress bar something
        return str(target)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    from hsgateway import downloads
    monkeypatch.setattr(downloads, "repo_info", lambda repo_id: (1024, False))

    downloader = Downloader(tmp_path / "models")
    job = downloader.submit("acme/small-embedder", "embed")

    deadline = time.time() + 10
    while time.time() < deadline:
        entry = downloader.list()[0]
        if entry["state"] in ("done", "failed"):
            break
        time.sleep(0.05)

    entry = downloader.list()[0]
    assert entry["repo_id"] == "acme/small-embedder"
    assert entry["state"] == "done", entry.get("error")
    assert entry["bytes_done"] > 0
    assert entry["percent"] == 100.0
    # the finished model is visible to the registry, i.e. it can be activated
    assert any(item["id"] == "acme/small-embedder"
               for item in __import__("hsgateway.registry", fromlist=["scan"]).scan(tmp_path / "models"))


def test_downloader_rejects_silly_repo_ids(tmp_path):
    downloader = Downloader(tmp_path / "models")
    with pytest.raises(ValueError):
        downloader.submit("../../etc", "auto")
    with pytest.raises(ValueError):
        downloader.submit("   ", "auto")


def test_downloader_dedupes_active_jobs(tmp_path):
    downloader = Downloader(tmp_path / "models")
    first = downloader.submit("BAAI/bge-m3")
    second = downloader.submit("BAAI/bge-m3")
    assert first.id == second.id
