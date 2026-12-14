"""Keep one embedding worker and one rerank worker alive.

This is the piece that replaces systemd on a laptop: the controller spawns the
workers, restarts them when they die, and swaps a model by stopping the old
process before starting the new one (a single GPU cannot hold two copies).

Workers are ordinary child processes, so Windows, macOS and Linux behave the
same, and Ctrl+C on the controller takes everything down with it.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import requests

from . import config_store, registry
from .config import Settings

ROLES = ("embed", "rerank")


def _free_port(preferred: int) -> int:
    """The first port in a short range that we can bind right now.

    No SO_REUSEADDR here on purpose: on Windows that flag lets a bind succeed on
    a port somebody else is already listening on, which would hand the worker a
    port it cannot use.
    """
    for candidate in range(preferred, preferred + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
                return candidate
            except OSError:
                continue
    raise RuntimeError(f"no free port near {preferred}")


class Worker:
    def __init__(self, role: str, port: int, model: str, name: str):
        self.role = role
        self.port = port
        self.model = model
        self.name = name
        self.proc: subprocess.Popen | None = None
        self.state = "stopped"           # stopped | starting | ready | failed
        self.error: str | None = None
        self.started_at: float | None = None
        self.log: deque[str] = deque(maxlen=200)
        self.restarts = 0
        self._reader: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def snapshot(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "state": self.state,
            "model": self.model,
            "name": self.name,
            "port": self.port,
            "url": self.url,
            "pid": self.proc.pid if self.proc and self.proc.poll() is None else None,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else None,
            "restarts": self.restarts,
            "error": self.error,
            "log": list(self.log)[-40:],
        }


class Supervisor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.workers: dict[str, Worker] = {}
        self._lock = threading.Lock()
        self._stopping: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._python = sys.executable

    # --- lifecycle ---------------------------------------------------------
    def start_all(self) -> None:
        self._stop.clear()
        for index, role in enumerate(ROLES):
            model, name = self._spec(role)
            port = _free_port(self.settings.base_port + index)
            self.workers[role] = Worker(role, port, model, name)
            self._apply_url(role)
            threading.Thread(target=self._bootstrap, args=(role,), daemon=True,
                             name=f"boot-{role}").start()
        self._thread = threading.Thread(target=self._loop, name="supervisor", daemon=True)
        self._thread.start()

    def stop_all(self, timeout: float = 15.0) -> None:
        """Stop every worker, in parallel, with a bounded wait.

        Sequential shutdown is what makes Ctrl+C feel broken: each worker can
        need several seconds to let go of the GPU, and the terminal looks hung
        while they queue up.
        """
        self._stop.set()
        roles = list(self.workers)
        threads = [threading.Thread(target=self.stop, args=(role,), daemon=True)
                   for role in roles]
        for thread in threads:
            thread.start()
        deadline = time.time() + timeout
        for thread in threads:
            thread.join(max(0.0, deadline - time.time()))

    def _loop(self) -> None:
        while not self._stop.wait(2.0):
            for role, worker in list(self.workers.items()):
                proc = worker.proc
                if proc is None or proc.poll() is None:
                    if worker.state in ("ready", "starting") and proc is not None and proc.poll() is None:
                        continue
                if proc is not None and proc.poll() is not None and role not in self._stopping:
                    code = proc.returncode
                    worker.proc = None
                    worker.state = "failed"
                    worker.error = f"worker exited with code {code}"
                    worker.log.append(worker.error)
                    if worker.restarts < 3:
                        worker.restarts += 1
                        delay = (3, 10, 30)[min(worker.restarts - 1, 2)]
                        threading.Timer(delay, self._bootstrap, args=(role,)).start()
                        worker.log.append(f"restarting in {delay}s")

    def _bootstrap(self, role: str) -> None:
        try:
            self.start(role)
        except Exception as exc:  # noqa: BLE001 - surfaced on the page
            worker = self.workers.get(role)
            if worker is not None:
                worker.state = "failed"
                worker.error = f"{type(exc).__name__}: {exc}"
                worker.log.append(worker.error)

    # --- single worker -----------------------------------------------------
    def _ensure_local(self, worker: Worker) -> str:
        """The worker needs a directory, not a repo id.

        A first run with the stock defaults has nothing on disk yet, so fetch it
        into models_dir (the page then shows it like any other model).
        """
        resolved = registry.resolve(worker.model, self.settings.models_dir)
        if resolved is not None:
            return str(resolved)
        from .downloads import ensure_local  # noqa: PLC0415

        worker.state = "downloading"
        try:
            return ensure_local(worker.model, self.settings.models_dir,
                                worker.log.append)
        except Exception as exc:  # noqa: BLE001 - reported on the page
            raise RuntimeError(f"cannot fetch {worker.model}: {exc}") from exc

    def start(self, role: str, timeout: float = 240.0) -> bool:
        worker = self.workers.get(role)
        if worker is None:
            return False
        worker.state = "starting"
        worker.error = None
        downloading = registry.resolve(worker.model, self.settings.models_dir) is None
        if downloading:
            timeout = max(timeout, 3600.0)   # a first download can be gigabytes
        try:
            worker.model = self._ensure_local(worker)
        except RuntimeError as exc:
            worker.state = "failed"
            worker.error = str(exc)
            worker.log.append(str(exc))
            return False
        worker.port = _free_port(worker.port or self.settings.base_port)
        self._apply_url(role)
        env = self._worker_env(role, worker)
        # make the package importable no matter where the controller was started
        repo_root = Path(__file__).resolve().parents[1]
        env["PYTHONPATH"] = os.pathsep.join(
            [str(repo_root)] + [part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part]
        )
        command = [
            self._python, "-m", "hsgateway", "worker",
            "--role", role,
            "--port", str(worker.port),
            "--model", worker.model,
            "--name", worker.name,
        ]
        worker.log.append("$ " + " ".join(command))
        creation = {}
        if os.name == "posix":
            creation["start_new_session"] = True   # survive our own signals
        else:  # pragma: no cover - windows only
            creation["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            command, env=env, cwd=str(repo_root),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, **creation,
        )
        worker.proc = proc
        worker.started_at = time.time()
        worker._reader = threading.Thread(target=self._pump, args=(worker,),
                                          name=f"log-{role}", daemon=True)
        worker._reader.start()
        if self._wait_ready(worker, timeout):
            worker.state = "ready"
            worker.log.append(f"ready on {worker.url}")
            return True
        worker.state = "failed"
        worker.error = worker.error or "did not answer /healthz in time"
        worker.log.append(worker.error)
        self._kill(worker)
        return False

    def stop(self, role: str) -> None:
        worker = self.workers.get(role)
        if worker is None:
            return
        self._stopping.add(role)
        try:
            worker.state = "stopped"
            self._kill(worker)
        finally:
            self._stopping.discard(role)

    def restart(self, role: str) -> bool:
        self.stop(role)
        worker = self.workers.get(role)
        if worker is not None:
            worker.restarts = 0
        return self.start(role)

    def activate(self, role: str, spec: str, name: str | None = None) -> dict[str, Any]:
        """Persist a new resident model and make it the running one."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        resolved = registry.resolve(spec, self.settings.models_dir)
        if resolved is None:
            raise ValueError(f"{spec!r} is not downloaded yet - fetch it first")
        kind = registry.classify(resolved)
        if kind not in ("unknown", role):
            raise ValueError(f"{spec!r} looks like a {kind} model, not {role}")
        public_name = (name or "").strip() or resolved.name
        prefix = "HS_EMBED" if role == "embed" else "HS_RERANK"
        saved = config_store.write({
            f"{prefix}_MODEL": str(resolved),
            f"{prefix}_NAME": public_name,
        })
        self.settings.embed_model = saved.get("HS_EMBED_MODEL", self.settings.embed_model)
        self.settings.embed_name = saved.get("HS_EMBED_NAME", self.settings.embed_name)
        self.settings.rerank_model = saved.get("HS_RERANK_MODEL", self.settings.rerank_model)
        self.settings.rerank_name = saved.get("HS_RERANK_NAME", self.settings.rerank_name)
        worker = self.workers.get(role)
        if worker is not None:
            worker.model = str(resolved)
            worker.name = public_name
        started = self.restart(role) if worker is not None else False
        return {"role": role, "model": str(resolved), "name": public_name,
                "started": started, "state": self.workers[role].state if worker else "stopped"}

    # --- helpers -----------------------------------------------------------
    def _spec(self, role: str) -> tuple[str, str]:
        if role == "embed":
            return self.settings.embed_model, self.settings.embed_name
        return self.settings.rerank_model, self.settings.rerank_name

    def _apply_url(self, role: str) -> None:
        worker = self.workers.get(role)
        if worker is None:
            return
        if role == "embed":
            self.settings.embed_url = worker.url
        else:
            self.settings.rerank_url = worker.url

    def _worker_env(self, role: str, worker: Worker) -> dict[str, str]:
        env = os.environ.copy()
        env.update({
            "HS_MODE": role,
            "HS_HOST": "127.0.0.1",
            "HS_PORT": str(worker.port),
            "HS_MODEL_SPEC": worker.model,
            "HS_MODEL_NAME": worker.name,
            "HS_DEVICE": self.settings.device,
            "HS_MONITOR": "0",          # the controller owns the dashboard
            "HS_API_KEY": "",           # loopback only; the controller authenticates
            "HS_PARENT_PID": str(os.getpid()),   # the worker leaves when we do
            "HS_PYTHONUNBUFFERED": "1",
        })
        env.pop("HS_DOTENV", None)
        return env

    def _pump(self, worker: Worker) -> None:
        proc = worker.proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            worker.log.append(line.rstrip())

    def _wait_ready(self, worker: Worker, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            proc = worker.proc
            if proc is not None and proc.poll() is not None:
                worker.error = f"worker exited with code {proc.returncode} during start"
                return False
            try:
                response = requests.get(worker.url + "/healthz", timeout=2)
                if response.status_code == 200:
                    return True
            except requests.RequestException:
                pass
            time.sleep(1.0)
        return False

    @staticmethod
    def _kill(worker: Worker) -> None:
        proc = worker.proc
        worker.proc = None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass

    # --- reporting ---------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "workers": [self.workers[role].snapshot() for role in ROLES if role in self.workers],
            "python": self._python,
            "base_port": self.settings.base_port,
        }
