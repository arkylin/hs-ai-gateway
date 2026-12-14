"""Host telemetry. nvidia-smi first (every vendor driver ships it), psutil for
CPU/RAM/disk. Nothing here needs torch, so the monitor runs on any machine."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time

try:  # psutil is optional at import time so the API can still start without it
    import psutil
except Exception:  # pragma: no cover
    psutil = None

SMI_GPU = ("index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
           "power.draw,power.limit,fan.speed,clocks.sm")
SMI_APPS = "pid,process_name,used_memory"

# --query-compute-apps costs about as much as --query-gpu, and which process
# holds VRAM does not change from one one-second sample to the next.
APPS_EVERY = 5


def _to_float(value: str) -> float | None:
    text = value.strip()
    if not text or text.lower() in ("n/a", "[not supported]", "not supported"):
        return None
    try:
        return float(text.split()[0])
    except (ValueError, IndexError):
        return None


class Hardware:
    def __init__(self, interval: float = 1.0, roles: dict[int, str] | None = None):
        self.interval = max(0.25, float(interval))
        self.roles = roles or {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._smi = shutil.which("nvidia-smi")
        self._gpus: list[dict] = []
        self._apps: list[dict] = []
        self._cpu_percent: float | None = None
        self._memory: dict = {}
        self._disk: dict = {"read_mib_s": 0.0, "write_mib_s": 0.0}
        self._last_disk: tuple[float, float, float] | None = None
        self._error: str | None = None
        self._sampled_at: float = 0.0
        self._turns: int = 0

    # --- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="hardware", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception as exc:  # pragma: no cover - never kill the sampler
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.interval)

    # --- sampling ----------------------------------------------------------
    def _read_gpus(self) -> tuple[list[dict], str | None]:
        if not self._smi:
            return [], "nvidia-smi not found"
        try:
            out = subprocess.run(
                [self._smi, f"--query-gpu={SMI_GPU}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4, check=True,
            ).stdout
        except subprocess.SubprocessError as exc:
            return [], f"nvidia-smi failed: {type(exc).__name__}"
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 10:
                continue
            gpus.append({
                "index": int(float(parts[0] or 0)),
                "name": parts[1],
                "util": _to_float(parts[2]),
                "mem_used_mib": _to_float(parts[3]),
                "mem_total_mib": _to_float(parts[4]),
                "temp_c": _to_float(parts[5]),
                "power_w": _to_float(parts[6]),
                "power_limit_w": _to_float(parts[7]),
                "fan_pct": _to_float(parts[8]),
                "clock_mhz": _to_float(parts[9]),
            })
        return gpus, None

    def _read_apps(self) -> list[dict]:
        if not self._smi:
            return []
        try:
            out = subprocess.run(
                [self._smi, f"--query-compute-apps={SMI_APPS}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4, check=True,
            ).stdout
        except subprocess.SubprocessError:
            return []
        apps = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                pid = int(float(parts[0]))
            except ValueError:
                continue
            used = _to_float(parts[2])
            if not used:
                # Windows reports every graphics process with no memory figure;
                # only rows that actually hold VRAM are interesting here.
                continue
            apps.append({
                "pid": pid,
                "name": parts[1].rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
                "used_mib": used,
                "role": self.roles.get(pid, ""),
            })
        apps.sort(key=lambda item: item["used_mib"] or 0, reverse=True)
        return apps[:12]

    def sample(self) -> None:
        gpus, error = self._read_gpus()
        apps: list[dict] = []
        if gpus:
            self._turns += 1
            if self._turns == 1 or self._turns % APPS_EVERY == 0:
                apps = self._read_apps()
            else:
                apps = self._apps        # still the same PIDs holding the same VRAM
        else:
            self._turns = 0
        cpu_percent = None
        memory: dict = {}
        disk = {"read_mib_s": 0.0, "write_mib_s": 0.0}
        if psutil is not None:
            cpu_percent = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            memory = {
                "used_mib": round(vm.used / 1024 / 1024, 1),
                "total_mib": round(vm.total / 1024 / 1024, 1),
                "percent": vm.percent,
            }
            try:
                counters = psutil.disk_io_counters()
            except Exception:
                counters = None
            now = time.time()
            if counters is not None:
                if self._last_disk is not None:
                    prev_at, prev_read, prev_write = self._last_disk
                    elapsed = max(now - prev_at, 1e-3)
                    disk = {
                        "read_mib_s": round(max(0.0, counters.read_bytes - prev_read) / 1048576 / elapsed, 2),
                        "write_mib_s": round(max(0.0, counters.write_bytes - prev_write) / 1048576 / elapsed, 2),
                    }
                self._last_disk = (now, counters.read_bytes, counters.write_bytes)
        with self._lock:
            self._gpus = gpus
            self._apps = apps
            self._cpu_percent = cpu_percent
            self._memory = memory
            self._disk = disk
            self._error = error
            self._sampled_at = time.time()

    # --- reading -----------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            gpus = [dict(g) for g in self._gpus]
            apps = [dict(a) for a in self._apps]
            cpu_percent = self._cpu_percent
            memory = dict(self._memory)
            disk = dict(self._disk)
            error = self._error
            sampled_at = self._sampled_at
        used = sum(g["mem_used_mib"] or 0 for g in gpus)
        total = sum(g["mem_total_mib"] or 0 for g in gpus)
        load1 = None
        try:
            if psutil is not None:
                load1 = round(psutil.getloadavg()[0], 2)
        except Exception:  # pragma: no cover - not on every platform
            load1 = None
        return {
            "gpus": gpus,
            "apps": apps,
            "cpu": {"percent": cpu_percent, "cores": psutil.cpu_count() if psutil else None,
                    "load1": load1},
            "memory": memory,
            "disk": disk,
            "vram": {
                "used_mib": round(used, 1),
                "total_mib": round(total, 1),
                "percent": round(used / total * 100, 1) if total else None,
            },
            "source": "nvidia-smi" if sampled_at else "none",
            "error": error,
            "sampled_at": sampled_at,
        }
