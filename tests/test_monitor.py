"""Monitor payloads: the full snapshot, the one-point stream frame, sample cost.

    python -m pytest tests/test_monitor.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hsgateway.config import load_settings  # noqa: E402
from hsgateway.hardware import APPS_EVERY, Hardware  # noqa: E402
from hsgateway.monitor import Monitor  # noqa: E402
from hsgateway.stats import Stats  # noqa: E402

GPU = {"index": 0, "name": "fake", "util": 0.0, "mem_used_mib": 16.0,
       "mem_total_mib": 8192.0, "temp_c": 30.0, "power_w": 8.0,
       "power_limit_w": 198.0, "fan_pct": 0.0, "clock_mhz": 139.0}


@pytest.fixture()
def monitor(tmp_path, monkeypatch):
    monkeypatch.setenv("HS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HS_MODE", "monitor")
    monkeypatch.setenv("HS_MONITOR", "0")
    monkeypatch.chdir(tmp_path)
    settings = load_settings("monitor", config=False)
    return Monitor(settings, Stats(), Hardware(interval=settings.monitor_interval))


def test_full_snapshot_carries_the_ring(monitor):
    snap = monitor.snapshot()
    assert snap["history"]                       # a reload redraws the last minutes
    assert "latest" not in snap
    assert snap["history_cap"] == monitor.s.history_size


def test_stream_frame_carries_one_point(monitor):
    frame = monitor.snapshot(include_history=False)
    assert "history" not in frame
    assert frame["latest"]["t"] > 0
    assert frame["history_cap"] == monitor.s.history_size
    for key in ("service", "hardware", "backends", "rates", "latency", "totals", "recent"):
        assert key in frame                      # only the ring is left out


def test_compute_apps_are_read_less_often_than_the_gpu(monkeypatch):
    hardware = Hardware(interval=1.0)
    calls = []
    monkeypatch.setattr(hardware, "_read_gpus", lambda: ([dict(GPU)], None))
    monkeypatch.setattr(hardware, "_read_apps",
                        lambda: calls.append(1) or [{"pid": 7, "name": "worker",
                                                     "used_mib": 16.0, "role": "embed"}])
    for _ in range(APPS_EVERY * 2):
        hardware.sample()
    assert len(calls) == 3                       # turns 1, APPS_EVERY, 2 * APPS_EVERY
    assert hardware.snapshot()["apps"][0]["pid"] == 7   # the cached list still ships
