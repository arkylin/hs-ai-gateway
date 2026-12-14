"""API keys and IP access rules, managed from the /models page.

One JSON file next to the config file:

    ~/.hs-ai-gateway/keys.json            (HS_KEYS overrides the location)

    {"access": {"allow_ips": ["10.0.0.0/8", "192.168.1.5"]},
     "keys": [{"id": "primary", "name": "默认", "key": "sk-...",
               "enabled": true, "allowed_ips": [], "created_at": 1765000000.0}]}

Once it exists this file is the single source of truth: creating, disabling and
deleting a key takes effect on the next request, with no restart. On the very
first start it is seeded from HS_API_KEY, so an existing deployment keeps
authenticating with the key its clients already send.

Two layers of address control:

* `access.allow_ips` applies to the whole service (empty = any address);
* `allowed_ips` on a key narrows that key to particular addresses.

Both accept a single address, a CIDR block, or `*`. Loopback is always accepted
so an operator can fix a mistake from the machine itself.
"""

from __future__ import annotations

import ipaddress
import json
import os
import secrets
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

LOOPBACK = ("127.0.0.1", "::1", "::ffff:127.0.0.1")

__all__ = ["ApiKey", "KeyStore", "keys_path", "ip_matches", "normalise_patterns", "mask"]


def keys_path() -> Path:
    explicit = os.environ.get("HS_KEYS")
    if explicit:
        return Path(explicit).expanduser()
    from . import config_store  # noqa: PLC0415 - avoids a circular import

    return config_store.config_path().parent / "keys.json"


def normalise_patterns(values: Iterable[str] | None) -> list[str]:
    """Validate addresses/CIDR blocks into a stable list. Raises ValueError."""
    clean: list[str] = []
    for raw in values or []:
        item = (raw or "").strip()
        if not item:
            continue
        if item in ("*", "any"):
            clean.append("*")
            continue
        try:
            if "/" in item:
                network = ipaddress.ip_network(item, strict=False)
                # a single-address block is just the address; storing it either
                # way would leave two rules that mean the same thing
                clean.append(str(network.network_address) if network.num_addresses == 1
                             else str(network))
            else:
                clean.append(str(ipaddress.ip_address(item)))
        except ValueError as exc:
            raise ValueError(f"{item!r} is not an IP address or CIDR block") from exc
    seen: set[str] = set()
    return [item for item in clean if not (item in seen or seen.add(item))]


def ip_matches(client_ip: str, patterns: Iterable[str] | None) -> bool:
    """True when there is no rule, or the address is inside one."""
    rules = [rule for rule in (patterns or []) if rule]
    if not rules:
        return True
    # the wildcard means "anyone", even a source we cannot parse as an address
    if any(rule in ("*", "any") for rule in rules):
        return True
    try:
        address = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    for raw in rules:
        try:
            if "/" in raw:
                if address in ipaddress.ip_network(raw, strict=False):
                    return True
            elif address == ipaddress.ip_address(raw):
                return True
        except ValueError:
            continue
    return False


def mask(secret: str) -> str:
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}…{secret[-4:]}"


@dataclass
class ApiKey:
    id: str
    name: str
    key: str
    created_at: float = field(default_factory=time.time)
    enabled: bool = True
    allowed_ips: list[str] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        """Everything except the secret, which is shown once at creation."""
        return {
            "id": self.id,
            "name": self.name,
            "masked": mask(self.key),
            "enabled": self.enabled,
            "allowed_ips": list(self.allowed_ips),
            "created_at": self.created_at,
        }


def _to_key(item: dict[str, Any]) -> ApiKey:
    return ApiKey(
        id=str(item.get("id") or secrets.token_hex(4)),
        name=str(item.get("name") or "key"),
        key=str(item["key"]),
        created_at=float(item.get("created_at") or time.time()),
        enabled=bool(item.get("enabled", True)),
        allowed_ips=[str(entry) for entry in (item.get("allowed_ips") or [])],
    )


class KeyStore:
    """The keys and the address rules, read and written as one small file."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else keys_path()
        self._lock = threading.RLock()

    # -- file ---------------------------------------------------------------

    def _read(self) -> dict[str, Any]:
        fallback = {"access": {"allow_ips": []}, "keys": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return fallback
        if not isinstance(data, dict):
            return fallback
        access = data.get("access") if isinstance(data.get("access"), dict) else {}
        raw_keys = data.get("keys") if isinstance(data.get("keys"), list) else []
        return {
            "access": {"allow_ips": [str(item) for item in (access.get("allow_ips") or [])]},
            "keys": [item for item in raw_keys
                     if isinstance(item, dict) and str(item.get("key") or "")],
        }

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        handle, temp_name = tempfile.mkstemp(dir=str(self.path.parent),
                                             prefix=".keys-", suffix=".json")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(temp_name, self.path)
        except BaseException:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    # -- reading ------------------------------------------------------------

    def keys(self) -> list[ApiKey]:
        return [_to_key(item) for item in self._read()["keys"]]

    def enabled(self) -> list[ApiKey]:
        return [item for item in self.keys() if item.enabled]

    def require_key(self) -> bool:
        return bool(self.enabled())

    def allow_ips(self) -> list[str]:
        """The effective global rules: a real HS_ALLOW_IPS beats the file."""
        env = os.environ.get("HS_ALLOW_IPS")
        if env is not None and env.strip():
            try:
                return normalise_patterns(env.split(","))
            except ValueError:
                return []
        return list(self._read()["access"]["allow_ips"])

    def allow_ips_from_env(self) -> bool:
        return bool((os.environ.get("HS_ALLOW_IPS") or "").strip())

    def state(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "require_key": self.require_key(),
            "allow_ips": self.allow_ips(),
            "allow_ips_from_env": self.allow_ips_from_env(),
            "keys": [item.public() for item in self.keys()],
        }

    # -- writing ------------------------------------------------------------

    def bootstrap(self, primary: str) -> None:
        """Seed from HS_API_KEY, once, so an upgrade does not lock anyone out."""
        if not primary:
            return
        with self._lock:
            if self.path.exists():
                return
            self._write({"access": {"allow_ips": []},
                         "keys": [asdict(ApiKey(id="primary",
                                                name="默认（来自 HS_API_KEY）",
                                                key=primary))]})

    def create(self, name: str, allowed_ips: Iterable[str] | None = None,
               key: str | None = None) -> ApiKey:
        rules = normalise_patterns(allowed_ips)
        with self._lock:
            data = self._read()
            fresh = ApiKey(id=secrets.token_hex(4),
                           name=(name or "").strip() or "key",
                           key=key or ("sk-" + secrets.token_urlsafe(24)),
                           created_at=time.time(),
                           enabled=True,
                           allowed_ips=rules)
            data["keys"].append(asdict(fresh))
            self._write(data)
            return fresh

    def update(self, key_id: str, *, name: str | None = None,
               enabled: bool | None = None,
               allowed_ips: Iterable[str] | None = None) -> ApiKey:
        rules = normalise_patterns(allowed_ips) if allowed_ips is not None else None
        with self._lock:
            data = self._read()
            for item in data["keys"]:
                if str(item.get("id")) != key_id:
                    continue
                if name is not None:
                    item["name"] = (name or "").strip() or str(item.get("name") or "key")
                if enabled is not None:
                    item["enabled"] = bool(enabled)
                if rules is not None:
                    item["allowed_ips"] = rules
                if not any(bool(entry.get("enabled", True)) for entry in data["keys"]):
                    raise PermissionError("至少保留一个启用的 key，否则服务无法再认证")
                self._write(data)
                return _to_key(item)
            raise KeyError(key_id)

    def delete(self, key_id: str) -> bool:
        with self._lock:
            data = self._read()
            remaining = [item for item in data["keys"] if str(item.get("id")) != key_id]
            if len(remaining) == len(data["keys"]):
                return False
            if not any(bool(entry.get("enabled", True)) for entry in remaining):
                raise PermissionError("至少保留一个启用的 key，否则服务无法再认证")
            data["keys"] = remaining
            self._write(data)
            return True

    def set_allow_ips(self, values: Iterable[str] | None) -> list[str]:
        rules = normalise_patterns(values)
        with self._lock:
            data = self._read()
            data["access"]["allow_ips"] = rules
            self._write(data)
            return rules

    # -- authentication -----------------------------------------------------

    def authenticate(self, presented: str | None, client_ip: str) -> tuple[bool, str, str]:
        """(allowed, code, detail). `code` is "open" when no key is configured."""
        data = self._read()
        live = [_to_key(item) for item in data["keys"] if item.get("enabled", True)]
        if not live:
            return True, "open", "no key configured"
        allow = self.allow_ips()
        if client_ip not in LOOPBACK and not ip_matches(client_ip, allow):
            return (False, "ip_forbidden",
                    f"{client_ip} is not in the allowed addresses")
        given = (presented or "").encode()
        for item in live:
            if secrets.compare_digest(given, item.key.encode()):
                if (item.allowed_ips and client_ip not in LOOPBACK
                        and not ip_matches(client_ip, item.allowed_ips)):
                    return (False, "ip_forbidden",
                            f"key {item.name!r} is not allowed from {client_ip}")
                return True, "ok", item.name
        return False, "invalid_api_key", "Incorrect API key provided"
