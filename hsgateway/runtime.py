"""Torch-side helpers. Imports torch lazily so the monitor and proxy modes
run on a machine where torch is not installed."""

from __future__ import annotations

import os
import threading
import time
from typing import Any


def torch_module() -> Any:
    try:
        import torch  # noqa: PLC0415 - deliberately lazy
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise SystemExit(
            "torch is required for embedding/rerank but is not installed.\n"
            "  pip install -r requirements-gpu.txt   (or: pip install 'hs-ai-gateway[gpu]')"
        ) from exc
    return torch


def require_sentence_transformers() -> Any:
    """Import the model stack, or stop with something readable."""
    try:
        import sentence_transformers  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "the model runtime is not installed in this Python.\n"
            "  pip install -r requirements-gpu.txt    (or: pip install 'hs-ai-gateway[gpu]')\n"
            f"  ({type(exc).__name__}: {exc})"
        ) from exc
    return sentence_transformers


def resolve_device(requested: str) -> str:
    torch = torch_module()
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def capability(device: str) -> tuple[int, int] | None:
    """Compute capability of the selected CUDA device, None for cpu/mps."""
    torch = torch_module()
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    index = 0
    if ":" in device:
        try:
            index = int(device.split(":", 1)[1])
        except ValueError:
            index = 0
    major, minor = torch.cuda.get_device_capability(index)
    return int(major), int(minor)


def resolve_dtype(requested: str, device: str, default_bf16: bool = True) -> Any:
    """auto -> bfloat16 on Ampere and newer, float32 elsewhere.

    On Pascal (GTX 10xx) bf16 is emulated element-wise, which is slower than
    float32 and has no fast matmul path, so old cards get float32.
    """
    torch = torch_module()
    name = (requested or "auto").lower()
    table = {"float32": torch.float32, "fp32": torch.float32,
             "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
             "float16": torch.float16, "fp16": torch.float16}
    if name in table:
        return table[name]
    if device == "cpu":
        return torch.float32
    caps = capability(device)
    if caps is None:
        return torch.float16 if default_bf16 else torch.float32
    if caps >= (8, 0):
        return torch.bfloat16
    return torch.float32


def device_label(device: str) -> str:
    torch = torch_module()
    if device.startswith("cuda") and torch.cuda.is_available():
        index = 0
        if ":" in device:
            try:
                index = int(device.split(":", 1)[1])
            except ValueError:
                index = 0
        try:
            return torch.cuda.get_device_name(index)
        except Exception:  # pragma: no cover - driver dependent
            return device
    return device


def empty_cache() -> None:
    try:
        torch = torch_module()
    except SystemExit:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pid_alive(pid: int) -> bool:
    """Is this process still running? No psutil, no /proc assumptions."""
    if pid <= 0:
        return False
    if os.name == "nt":  # pragma: no cover - windows only
        import ctypes  # noqa: PLC0415

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True          # exists, just not ours to signal
    return True


def watch_parent(interval: float = 3.0) -> bool:
    """Exit when the controller that spawned us is gone.

    Workers start in their own session so a Ctrl+C on the controller does not
    half-kill them mid-request. The flip side is that a hard kill of the
    controller would leave them holding VRAM forever, so each worker also
    watches its parent and leaves on its own.
    """
    raw = os.environ.get("HS_PARENT_PID")
    if not raw:
        return False
    try:
        parent = int(raw)
    except ValueError:
        return False
    if parent <= 0 or parent == os.getpid():
        return False

    def loop() -> None:
        while True:
            time.sleep(interval)
            if not pid_alive(parent):
                os._exit(0)

    threading.Thread(target=loop, name="parent-watch", daemon=True).start()
    return True


def total_vram_mib() -> int | None:
    try:
        torch = torch_module()
    except SystemExit:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        return int(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024)
    except Exception:  # pragma: no cover
        return None
