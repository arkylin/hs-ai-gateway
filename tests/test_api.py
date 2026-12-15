"""HTTP surface, without a GPU: pages, admin API, download queue."""

from __future__ import annotations

import json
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


def test_monitor_endpoint_keeps_history(client):
    body = client.get("/api/monitor").json()
    assert body["history_cap"] == 180
    assert body["history"] and "latest" not in body
    assert "workers" not in body               # this process owns no workers


def test_monitor_frames_carry_worker_states(tmp_path, monkeypatch):
    """The controller ships each worker's own state, not just 'answers or not'."""
    from hsgateway.supervisor import Supervisor, Worker

    monkeypatch.setenv("HS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HS_MODE", "monitor")
    monkeypatch.setenv("HS_SUPERVISOR", "0")
    monkeypatch.setenv("HS_MONITOR", "0")
    monkeypatch.setenv("HS_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HS_API_KEY", "")
    monkeypatch.chdir(tmp_path)
    settings = load_settings("monitor", config=False)
    asgi, runtime = build_asgi(settings)

    supervisor = Supervisor(settings)
    worker = Worker("embed", 18101, str(tmp_path / "models" / "x"), "x")
    worker.state = "starting"
    worker.log.append("loading weights")
    supervisor.workers["embed"] = worker
    runtime.supervisor = supervisor

    with TestClient(asgi) as controller:
        body = controller.get("/api/monitor").json()
    assert [item["role"] for item in body["workers"]] == ["embed"]
    assert body["workers"][0]["state"] == "starting"
    assert "log" not in body["workers"][0]     # worker logs stay on /models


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

# --- keys and address rules over HTTP --------------------------------------

@pytest.fixture()
def keyed(tmp_path, monkeypatch):
    """A process with one key, seeded from HS_API_KEY."""
    monkeypatch.setenv("HS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HS_MODE", "monitor")
    monkeypatch.setenv("HS_SUPERVISOR", "0")
    monkeypatch.setenv("HS_MONITOR", "0")
    monkeypatch.setenv("HS_KEYS", str(tmp_path / "keys.json"))
    monkeypatch.setenv("HS_API_KEY", "sk-primary")
    monkeypatch.delenv("HS_ALLOW_IPS", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = load_settings("monitor", config=False)
    asgi, _runtime = build_asgi(settings)
    with TestClient(asgi) as test_client:
        yield test_client


def _auth(key):
    return {"Authorization": "Bearer " + key}


def test_seeded_key_keeps_working(keyed):
    assert keyed.get("/api/admin/state").status_code == 401
    assert keyed.get("/api/admin/state", headers=_auth("sk-primary")).status_code == 200
    assert keyed.get("/api/admin/state", headers={"X-API-Key": "sk-primary"}).status_code == 200


def test_wrong_key_is_401_with_a_code(keyed):
    response = keyed.get("/api/admin/state", headers=_auth("sk-wrong"))
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_pages_stay_reachable_without_a_key(keyed):
    for path in ("/monitor", "/models", "/models/models.js", "/healthz"):
        assert keyed.get(path).status_code == 200, path


def test_create_then_use_then_delete_a_key(keyed):
    created = keyed.post("/api/admin/keys", headers=_auth("sk-primary"),
                         json={"name": "爬虫", "allowed_ips": []}).json()
    assert created["key"].startswith("sk-")
    assert created["name"] == "爬虫" and created["enabled"] is True
    fresh = created["key"]

    assert keyed.get("/api/admin/state", headers=_auth(fresh)).status_code == 200

    listing = keyed.get("/api/admin/access", headers=_auth("sk-primary")).json()
    assert created["id"] in [item["id"] for item in listing["keys"]]
    assert all("key" not in item for item in listing["keys"])

    assert keyed.delete("/api/admin/keys/" + created["id"],
                        headers=_auth("sk-primary")).status_code == 200
    assert keyed.get("/api/admin/state", headers=_auth(fresh)).status_code == 401


def test_cannot_delete_the_last_key(keyed):
    listing = keyed.get("/api/admin/access", headers=_auth("sk-primary")).json()
    primary = listing["keys"][0]["id"]
    response = keyed.delete("/api/admin/keys/" + primary, headers=_auth("sk-primary"))
    assert response.status_code == 409
    assert "至少保留一个" in response.json()["error"]["message"]


def test_disabling_a_key_takes_effect_immediately(keyed):
    created = keyed.post("/api/admin/keys", headers=_auth("sk-primary"),
                         json={"name": "temp"}).json()
    assert keyed.get("/api/admin/state", headers=_auth(created["key"])).status_code == 200
    patched = keyed.patch("/api/admin/keys/" + created["id"], headers=_auth("sk-primary"),
                          json={"enabled": False})
    assert patched.status_code == 200
    assert patched.json()["enabled"] is False
    assert keyed.get("/api/admin/state", headers=_auth(created["key"])).status_code == 401


def test_unknown_key_id_is_404(keyed):
    assert keyed.delete("/api/admin/keys/nope",
                        headers=_auth("sk-primary")).status_code == 404
    assert keyed.patch("/api/admin/keys/nope", headers=_auth("sk-primary"),
                       json={"enabled": False}).status_code == 404


def test_global_allow_list_blocks_this_test_client(keyed, tmp_path):
    # TestClient reports the address "testclient", which is not loopback, so the
    # escape hatch does not apply and the rule is actually exercised here
    response = keyed.put("/api/admin/access", headers=_auth("sk-primary"),
                         json={"allow_ips": ["10.0.0.0/8"]})
    assert response.status_code == 200
    assert response.json()["allow_ips"] == ["10.0.0.0/8"]

    blocked = keyed.get("/api/admin/state", headers=_auth("sk-primary"))
    assert blocked.status_code == 403
    assert blocked.json()["error"]["code"] == "ip_forbidden"

    # Locking yourself out is possible by design, so the way back matters: the
    # file is read on every request, so fixing it (or coming in over loopback,
    # which is always allowed) takes effect with no restart.
    path = tmp_path / "keys.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["access"]["allow_ips"] = []
    path.write_text(json.dumps(data), encoding="utf-8")
    assert keyed.get("/api/admin/state", headers=_auth("sk-primary")).status_code == 200


def test_allow_list_entries_are_validated(keyed):
    response = keyed.put("/api/admin/access", headers=_auth("sk-primary"),
                         json={"allow_ips": ["not-an-ip"]})
    assert response.status_code == 400
    assert "not an IP" in response.json()["error"]["message"]


def test_env_pinned_allow_list_rejects_the_edit(keyed, monkeypatch):
    monkeypatch.setenv("HS_ALLOW_IPS", "*")
    body = keyed.put("/api/admin/access", headers=_auth("sk-primary"),
                     json={"allow_ips": ["10.0.0.0/8"]})
    assert body.status_code == 409
    assert "HS_ALLOW_IPS" in body.json()["error"]["message"]


def test_access_state_reports_what_is_configured(keyed):
    keyed.post("/api/admin/keys", headers=_auth("sk-primary"),
               json={"name": "lan-only", "allowed_ips": ["192.168.22.0/24"]})
    body = keyed.get("/api/admin/access", headers=_auth("sk-primary")).json()
    assert body["require_key"] is True
    assert body["allow_ips_from_env"] is False
    assert {item["name"] for item in body["keys"]} == {
        "默认（来自 HS_API_KEY）", "lan-only"}
    assert body["keys"][1]["allowed_ips"] == ["192.168.22.0/24"]

