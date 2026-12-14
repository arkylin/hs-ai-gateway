"""Background downloads for the model page.

One worker thread and a FIFO queue: a GPU box has no business pulling three
repos at once. Progress comes from the size on disk, which works for every
snapshot layout and needs no cooperation from the downloader.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import registry

# Formats sentence-transformers never loads. Leaving them out turns a 890 MB
# pull into a 90 MB one; the safetensors/bin decision below is made per repo.
IGNORE_PATTERNS = [
    "*.onnx", "onnx/*", "*.h5", "*.msgpack", "*.tflite", "*.ot", "*.mlmodel",
    "coreml/*", "openvino/*", "*.ckpt", "*.pth", "*.gguf", "*.onnx_data",
]


def repo_info(repo_id: str) -> tuple[int, bool]:
    """(bytes worth downloading, whether the repo ships safetensors)."""
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415
    except ImportError:
        return 0, False
    try:
        info = HfApi().model_info(repo_id, files_metadata=True)
    except Exception:  # noqa: BLE001 - size is a nicety, never fatal
        return 0, False
    total = 0
    has_safetensors = False
    siblings = [(getattr(s, "rfilename", "") or "", int(getattr(s, "size", None) or 0))
                for s in getattr(info, "siblings", []) or []]
    for name, size in siblings:
        if name.endswith(".safetensors"):
            has_safetensors = True
    for name, size in siblings:
        if name.endswith((".onnx", ".h5", ".msgpack", ".tflite", ".ot", ".ckpt", ".pth", ".gguf")):
            continue
        if name.startswith(("onnx/", "coreml/", "openvino/")):
            continue
        if has_safetensors and name == "pytorch_model.bin":
            continue
        total += size
    return total, has_safetensors


def patterns_for(skip_bin: bool) -> list[str]:
    return IGNORE_PATTERNS + (["pytorch_model.bin"] if skip_bin else [])


@dataclass
class Job:
    id: str
    repo_id: str
    kind: str
    target: Path
    state: str = "queued"           # queued | running | done | failed | canceled
    bytes_done: int = 0
    bytes_total: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    log: deque[str] = field(default_factory=lambda: deque(maxlen=40))

    def snapshot(self) -> dict[str, Any]:
        percent = None
        if self.bytes_total > 0:
            percent = round(min(100.0, self.bytes_done / self.bytes_total * 100), 1)
        return {
            "id": self.id,
            "repo_id": self.repo_id,
            "kind": self.kind,
            "state": self.state,
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "percent": percent,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1)
                         if self.started_at else None,
            "log": list(self.log),
        }


class Downloader:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir).expanduser()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    # --- queue -------------------------------------------------------------
    def submit(self, repo_id: str, kind: str = "auto") -> Job:
        repo_id = repo_id.strip().strip("/")
        if not repo_id or ".." in repo_id:
            raise ValueError("repo id looks wrong")
        with self._lock:
            for job in self._jobs.values():
                if job.repo_id == repo_id and job.state in ("queued", "running"):
                    return job
            target = self.models_dir / repo_id
            job = Job(id=uuid.uuid4().hex[:12], repo_id=repo_id, kind=kind, target=target)
            self._jobs[job.id] = job
            self._order.append(job.id)
        self._ensure_thread()
        self._wake.set()
        return job

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state not in ("queued", "running"):
                return False
            if job.state == "queued":
                job.state = "canceled"
                job.finished_at = time.time()
                return True
            job.state = "canceled"      # running: the worker stops at the next check
            return True

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = [self._jobs[identifier] for identifier in reversed(self._order)]
            snapshots = []
            for job in jobs:
                if job.state == "running":
                    job.bytes_done = registry.dir_size(job.target)
                snapshots.append(job.snapshot())
            return snapshots

    def active(self) -> bool:
        with self._lock:
            return any(job.state in ("queued", "running") for job in self._jobs.values())

    # --- worker ------------------------------------------------------------
    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="downloader", daemon=True)
        self._thread.start()

    def _next(self) -> Job | None:
        with self._lock:
            for identifier in self._order:
                job = self._jobs[identifier]
                if job.state == "queued":
                    return job
        return None

    def _run(self) -> None:
        while True:
            job = self._next()
            if job is None:
                self._wake.wait(2.0)
                self._wake.clear()
                continue
            self._download(job)

    def _download(self, job: Job) -> None:
        job.state = "running"
        job.started_at = time.time()
        job.target.mkdir(parents=True, exist_ok=True)
        job.log.append(f"target {job.target}")
        try:
            from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415
        except ImportError:
            job.state = "failed"
            job.error = "huggingface_hub is not installed (pip install huggingface_hub)"
            job.finished_at = time.time()
            return

        job.bytes_total, skip_bin = repo_info(job.repo_id)
        if job.bytes_total:
            job.log.append(f"remote size {job.bytes_total / 1024 ** 3:.2f} GiB")

        # a repo that ships safetensors does not need the duplicate .bin
        patterns = patterns_for(skip_bin)

        stop = threading.Event()

        def tick() -> None:
            while not stop.wait(1.0):
                job.bytes_done = registry.dir_size(job.target)
                if job.state == "canceled":
                    return

        watcher = threading.Thread(target=tick, name=f"bytes-{job.id}", daemon=True)
        watcher.start()
        try:
            # downloads resume on their own; resume_download= is deprecated
            snapshot_download(repo_id=job.repo_id, local_dir=str(job.target),
                              max_workers=4, ignore_patterns=patterns)
            if job.state == "canceled":
                job.error = "canceled by user"
            else:
                job.state = "done"
                job.bytes_done = registry.dir_size(job.target)
                job.kind = registry.classify(job.target)
                job.log.append(f"done: {job.bytes_done / 1024 ** 3:.2f} GiB")
        except BaseException as exc:  # noqa: BLE001 - reported to the UI
            if job.state == "canceled":
                job.error = "canceled by user"
            else:
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
            job.log.append(job.error or "failed")
        finally:
            stop.set()
            job.finished_at = time.time()
            if job.state not in ("done", "failed", "canceled"):
                job.state = "failed"


def ensure_local(spec: str, models_dir: Path, log=None) -> str:
    """Turn a repo id into a local directory under models_dir.

    sentence-transformers would happily download to its own cache, which the
    /models page does not look at and the user cannot find. Doing it here keeps
    one directory of truth and makes the page's list match reality.
    """
    existing = registry.resolve(spec, models_dir)
    if existing is not None:
        return str(existing)
    target = Path(models_dir).expanduser() / Path(spec).name
    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is missing (pip install "
                           "huggingface_hub, or use a model directory)") from exc
    if log is not None:
        log(f"downloading {spec} -> {target}")
    _, skip_bin = repo_info(spec)
    try:
        snapshot_download(repo_id=spec, local_dir=str(target),
                          max_workers=4, ignore_patterns=patterns_for(skip_bin))
    except Exception as exc:  # noqa: BLE001 - the message is the point
        raise RuntimeError(
            f"cannot fetch {spec!r} from Hugging Face ({type(exc).__name__}: {exc}). "
            f"If it is a local model name, put the weights in {models_dir} "
            f"(or point HS_MODELS_DIR at the directory that holds them), or pick "
            f"a different model on /models."
        ) from exc
    if log is not None:
        log(f"downloaded {spec} ({registry.dir_size(target) / 1024 ** 2:.0f} MiB)")
    return str(target)


def prune_empty(models_dir: Path) -> None:
    """Remove directories left behind by a canceled or failed download."""
    root = Path(models_dir).expanduser()
    if not root.is_dir():
        return
    for entry in list(root.rglob("*")):
        if not entry.is_dir():
            continue
        try:
            if not any(entry.iterdir()):
                os.rmdir(entry)
        except OSError:
            continue
