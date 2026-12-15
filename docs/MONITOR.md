# Monitor

`GET /monitor` is a single page: no build step, no framework, no CDN. It reads
`GET /api/monitor` once and then follows `GET /api/monitor/stream` (SSE, one
frame per `HS_MONITOR_INTERVAL`, default 1 s). If EventSource is unavailable the
page falls back to polling.

The first request returns the full snapshot including `history`; every stream
frame after that carries **one point** (`latest`) plus `history_cap`, and the
page appends it to its own ring. Resending the ring each second cost 34 KB of a
54 KB frame for no new information.

![monitor dashboard](monitor.png)

## What the page shows

```
status strip   overall state · per-model pills (state, port) · req/s · p95 · totals
               VRAM make-up bar: embed / rerank / other / free
metric cards   GPU util, VRAM, temperature, power       (sparkline + 均/峰/谷 + Δ vs 30 s ago)
               CPU, RAM, embedding t/s, rerank docs/s  (bars or sparklines)
donut          VRAM composition, with per-segment GB and %
chart          throughput history, dual line, hover crosshair + tooltip, mm:ss axis
tables         models & services · GPU detail + VRAM holders · recent requests (expand/collapse)
```

Every card carries its own accent colour and icon, the sparklines are drawn in
that colour with a dot on the newest sample, and the numbers flash briefly when
they change. Light and dark themes are both defined; the toggle in the header
remembers the choice in `localStorage`, and the first paint follows
`prefers-color-scheme`. Nothing on the page is fetched from a CDN and there is
still no build step — one CSS file, one JS file, hand-drawn canvases.

The layout is `repeat(auto-fit, minmax(232px, 1fr))`, so a narrow window shows
two columns instead of collapsing everything into one long stack.

## What is measured, and where it comes from

| Panel | Source |
|---|---|
| GPU utilisation, VRAM, temperature, power, fan, clock | `nvidia-smi --query-gpu` |
| Which process holds VRAM | `nvidia-smi --query-compute-apps`, labelled with its role |
| CPU load, cores, load average, RAM, disk throughput | `psutil` |
| Requests, items, tokens, latency p50/p95, recent list | the gateway's own counters |
| Per-model throughput | each worker's `/api/local` counters, summed by the controller |

Nothing on the page is simulated. When a sensor is missing the number stays
`—` and the banner says why; no value is invented to fill a panel.

## Auth

`/api/monitor` and `/api/local` follow the service key. Three ways to present it:

* `Authorization: Bearer <key>`
* `X-API-Key: <key>`
* `?key=<key>` (the SSE stream uses this, since EventSource cannot set headers)

The page itself and its CSS/JS are always served, so the browser can load the
key prompt. `HS_MONITOR_PUBLIC=1` opens the data endpoints, which is reasonable
on a private network and not on the public internet. The key is stored in
`localStorage` and never leaves the browser except in those headers.

## JSON shape

```json
{"service": {"version": "1.0.0", "hostname": "gpu-01", "mode": "proxy",
             "uptime_s": 3600, "auth_required": true,
             "models": ["embeddinggemma-2", "hs-rerank-1"], "endpoints": ["…"]},
 "hardware": {"gpus": [{"index": 0, "name": "NVIDIA GeForce GTX 1080",
                        "util": 0, "mem_used_mib": 3730, "mem_total_mib": 8192,
                        "temp_c": 33, "power_w": 8.1, "power_limit_w": 198,
                        "fan_pct": 0, "clock_mhz": 139}],
              "apps": [{"pid": 109766, "name": "python3", "role": "embed", "used_mib": 3018}],
              "cpu": {"percent": 4.1, "cores": 8, "load1": 0.12},
              "memory": {"used_mib": 3277, "total_mib": 8089, "percent": 40.5},
              "disk": {"read_mib_s": 0.0, "write_mib_s": 1.2},
              "vram": {"used_mib": 3730, "total_mib": 8192, "percent": 45.5},
              "error": null},
 "backends": [{"role": "embed", "url": "http://127.0.0.1:18101", "ok": true,
               "detail": {"loaded": {"embed": {"name": "embeddinggemma-2", "dtype": "float32"}},
                          "stats": {"totals": {"requests": 845}, "latency": {"p95_ms": 41.2}}}}],
 "rates": {"requests_per_s": 0.4, "embeddings_per_s": 12.5, "rerank_docs_per_s": 0.0},
 "latency": {"avg_ms": 38.4, "p50_ms": 31.0, "p95_ms": 74.9, "samples": 200},
 "totals": {"requests": 845, "items": 2600, "tokens": 918233, "errors": 0, "since": 1765000000.0},
 "recent": [{"at": 1765000000.0, "endpoint": "/v1/embeddings", "model": "embeddinggemma-2",
             "items": 2, "tokens": 16, "ms": 31.4, "status": 200}],
 "history_cap": 180,
 "workers": [{"role": "embed", "state": "ready", "model": "/opt/hs-models/x",
              "name": "embeddinggemma-2", "port": 18101, "pid": 2325,
              "uptime_s": 86400.0, "restarts": 0, "error": null}],
 "history": [{"t": 1765000000.0, "gpu_util": 0, "vram_used_mib": 3730, "gpu_temp": 33,
              "power_w": 8.1, "cpu": 4.1, "ram_percent": 40.5,
              "emb_per_s": 12.5, "rerank_per_s": 0.0, "req_per_s": 0.4}]}
```

`workers` is present only when the process is the controller (it owns the
workers); a proxy or monitor instance has no such key, and the page then falls
back to the per-backend `ok` flag. `state` is the supervisor's own view —
`starting`, `downloading`, `ready`, `failed`, `stopped` — which is how the page
can say "启动中" instead of "离线". The worker `log` is trimmed out of these
frames; the `/models` page is where logs live.

`history` holds `HS_HISTORY_SIZE` samples (default 180), so a reload keeps the
last three minutes of context. It rides only on `GET /api/monitor`; a stream
frame has `"latest"` (one sample) and `"history_cap"` in its place.

## Operational notes

* Rates use a 10 s sliding window; latency percentiles use the last 200 calls.
* `nvidia-smi --query-gpu` runs once per interval (~29 ms) and
  `--query-compute-apps` once every fifth sample (~25 ms when it runs), because
  which PID holds VRAM does not change between two one-second samples. That is
  why the dashboard needs no driver bindings or `pynvml`.
* Measured on a GTX 1080 box: sampling costs ~29 ms of CPU per second (2.9 % of
  one core), each open page ~20 KB/s. No CUDA context is created, so the monitor
  takes **no GPU compute** and no VRAM. `HS_MONITOR_INTERVAL=2` halves the
  sampling cost and the set of chart points; the default stays at 1 s because
  the panel is meant to be live.
* The snapshot is assembled per request, so a page opened right after traffic
  sees that traffic; there is no cached frame to go stale.
* `HS_MONITOR=0` disables the sampler and the endpoints on a worker you never
  look at directly (the controller still aggregates).
* `GET /api/local` is the worker-level payload the controller merges: role,
  loaded model info and that worker's own counters.
* Model management lives on the other page: see `/models` in
  [`API.md`](API.md#admin-api-the-models-page).
