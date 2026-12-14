"""API keys and address rules, without a server in the way."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hsgateway.keys import (ApiKey, KeyStore, ip_matches, mask,  # noqa: E402
                            normalise_patterns)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_KEYS", str(tmp_path / "keys.json"))
    for key in ("HS_ALLOW_IPS", "HS_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HS_CONFIG", str(tmp_path / "config.json"))
    return KeyStore()


# --- address matching -------------------------------------------------------

def test_normalise_accepts_ips_cidr_and_wildcard():
    assert normalise_patterns([" 192.168.1.5 ", "10.0.0.0/8", "*"]) == [
        "192.168.1.5", "10.0.0.0/8", "*"]
    # a /32 is folded to the address itself, and duplicates collapse
    assert normalise_patterns(["192.168.1.5/32", "192.168.1.5"]) == ["192.168.1.5"]
    assert normalise_patterns(["10.1.2.3/8"]) == ["10.0.0.0/8"]


@pytest.mark.parametrize("junk", ["localhost", "10.0.0.300", "192.168.1.5/33", ""])
def test_normalise_rejects_junk(junk):
    if junk == "":
        assert normalise_patterns([junk]) == []      # blank entries are dropped
        return
    with pytest.raises(ValueError):
        normalise_patterns([junk])


def test_ip_matches_semantics():
    assert ip_matches("1.2.3.4", [])                      # no rule = everything
    assert ip_matches("192.168.1.5", ["192.168.1.5"])
    assert not ip_matches("192.168.1.6", ["192.168.1.5"])
    assert ip_matches("10.9.9.9", ["10.0.0.0/8"])
    assert ip_matches("anything", ["*"])
    assert not ip_matches("not-an-ip", ["10.0.0.0/8"])
    assert ip_matches("::1", ["::1"])


def test_mask_keeps_a_hint_of_the_key():
    assert mask("sk-abcdefghijkl") == "sk-a…ijkl"
    assert mask("short") == "*****"


# --- the store --------------------------------------------------------------

def test_bootstrap_seeds_once_and_never_overwrites(store):
    assert store.require_key() is False          # nothing configured yet
    store.bootstrap("sk-first")
    assert store.require_key() is True
    assert [item.key for item in store.keys()] == ["sk-first"]
    store.bootstrap("sk-second")                  # already exists: ignored
    assert [item.key for item in store.keys()] == ["sk-first"]


def test_bootstrap_does_nothing_without_a_key(store):
    store.bootstrap("")
    assert store.keys() == []
    assert store.require_key() is False


def test_create_returns_the_secret_and_persists(store):
    store.bootstrap("sk-first")
    fresh = store.create("爬虫", ["10.0.0.0/8"])
    assert fresh.key.startswith("sk-") and len(fresh.key) > 20
    assert fresh.allowed_ips == ["10.0.0.0/8"]
    stored = json.loads(store.path.read_text(encoding="utf-8"))
    assert [item["name"] for item in stored["keys"]] == ["默认（来自 HS_API_KEY）", "爬虫"]


def test_public_view_hides_the_secret(store):
    store.bootstrap("sk-first")
    body = store.create("x").public()
    assert "key" not in body
    assert set(body) == {"id", "name", "masked", "enabled", "allowed_ips", "created_at"}


def test_update_and_disable(store):
    store.bootstrap("sk-first")
    fresh = store.create("temp")
    updated = store.update(fresh.id, name="renamed", enabled=False)
    assert updated.name == "renamed" and updated.enabled is False
    assert [item.id for item in store.enabled()] == ["primary"]


def test_delete_works_but_cannot_remove_the_last_enabled_key(store):
    store.bootstrap("sk-first")
    extra = store.create("extra")
    assert store.delete(extra.id) is True
    assert [item.id for item in store.keys()] == ["primary"]
    with pytest.raises(PermissionError):
        store.delete("primary")
    assert store.require_key() is True


def test_cannot_disable_the_last_enabled_key(store):
    store.bootstrap("sk-first")
    with pytest.raises(PermissionError):
        store.update("primary", enabled=False)


def test_delete_unknown_id_reports_false(store):
    store.bootstrap("sk-first")
    assert store.delete("nope") is False


# --- authentication ---------------------------------------------------------

def test_no_keys_means_open(store):
    assert store.authenticate(None, "1.2.3.4") == (True, "open", "no key configured")


def test_correct_key_from_anywhere(store):
    store.bootstrap("sk-first")
    ok, code, _ = store.authenticate("sk-first", "203.0.113.9")
    assert (ok, code) == (True, "ok")


def test_wrong_or_missing_key(store):
    store.bootstrap("sk-first")
    for given in (None, "", "sk-other"):
        ok, code, detail = store.authenticate(given, "203.0.113.9")
        assert (ok, code) == (False, "invalid_api_key")
        assert "Incorrect API key" in detail


def test_global_allow_list_blocks_even_a_valid_key(store):
    store.bootstrap("sk-first")
    store.set_allow_ips(["10.0.0.0/8"])
    ok, code, detail = store.authenticate("sk-first", "203.0.113.9")
    assert (ok, code) == (False, "ip_forbidden")
    assert "203.0.113.9" in detail
    assert store.authenticate("sk-first", "10.1.2.3")[0] is True


def test_loopback_always_passes_the_allow_list(store):
    store.bootstrap("sk-first")
    store.set_allow_ips(["10.0.0.0/8"])
    assert store.authenticate("sk-first", "127.0.0.1")[0] is True
    assert store.authenticate("sk-first", "::1")[0] is True
    # ...but the key is still required from loopback
    assert store.authenticate(None, "127.0.0.1")[1] == "invalid_api_key"


def test_per_key_address_rule(store):
    store.bootstrap("sk-first")
    scoped = store.create("only-lan", ["192.168.0.0/16"])
    assert store.authenticate(scoped.key, "192.168.5.5")[0] is True
    ok, code, detail = store.authenticate(scoped.key, "203.0.113.9")
    assert (ok, code) == (False, "ip_forbidden")
    assert "only-lan" in detail
    # a different key is unaffected by that rule
    assert store.authenticate("sk-first", "203.0.113.9")[0] is True


def test_disabled_key_stops_working(store):
    store.bootstrap("sk-first")
    extra = store.create("temporary")
    assert store.authenticate(extra.key, "10.0.0.1")[0] is True
    store.update(extra.id, enabled=False)
    assert store.authenticate(extra.key, "10.0.0.1")[1] == "invalid_api_key"


def test_deleted_key_stops_working(store):
    store.bootstrap("sk-first")
    extra = store.create("temporary")
    store.delete(extra.id)
    assert store.authenticate(extra.key, "10.0.0.1")[1] == "invalid_api_key"


def test_allow_ips_from_env_wins(store, monkeypatch):
    store.bootstrap("sk-first")
    store.set_allow_ips(["10.0.0.0/8"])
    assert store.allow_ips() == ["10.0.0.0/8"]
    monkeypatch.setenv("HS_ALLOW_IPS", "172.16.0.0/12, 192.168.22.23")
    assert store.allow_ips() == ["172.16.0.0/12", "192.168.22.23"]
    assert store.allow_ips_from_env() is True
    ok, code, _ = store.authenticate("sk-first", "10.1.1.1")
    assert (ok, code) == (False, "ip_forbidden")     # the file value no longer applies


def test_corrupt_file_degrades_to_open(tmp_path, monkeypatch):
    path = tmp_path / "keys.json"
    path.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("HS_KEYS", str(path))
    broken = KeyStore()
    assert broken.keys() == []
    assert broken.authenticate(None, "1.2.3.4")[0] is True


def test_state_payload_shape(store):
    store.bootstrap("sk-first")
    store.create("mine", ["10.0.0.0/8"])
    body = store.state()
    assert body["require_key"] is True
    assert body["allow_ips"] == []
    assert body["allow_ips_from_env"] is False
    assert {item["name"] for item in body["keys"]} == {"默认（来自 HS_API_KEY）", "mine"}
    assert all("masked" in item and "key" not in item for item in body["keys"])


def test_writes_are_atomic_and_leave_no_temp_files(store, tmp_path):
    store.bootstrap("sk-first")
    for index in range(5):
        store.create(f"k{index}")
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".keys-")]
    assert leftovers == []


def test_dataclass_defaults():
    item = ApiKey(id="a", name="b", key="c")
    assert item.enabled is True and item.allowed_ips == [] and item.created_at > 0
