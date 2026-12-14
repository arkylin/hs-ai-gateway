# Monitor

`GET /monitor` is a single page: no build step, no framework, no CDN. It reads
`GET /api/monitor` once and then follows `GET /api/monitor/stream` (SSE, one
frame per `HS_MONITOR_INTERVAL`, default 1 s). If EventSource is unavailable the
page falls back to polling.

![monitor dashboard](monitor.png)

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
 "history": [{"t": 1765000000.0, "gpu_util": 0, "vram_used_mib": 3730, "gpu_temp": 33,
              "power_w": 8.1, "cpu": 4.1, "ram_percent": 40.5,
              "emb_per_s": 12.5, "rerank_per_s": 0.0, "req_per_s": 0.4}]}
```

`history` holds `HS_HISTORY_SIZE` samples (default 180), so a reload keeps the
last three minutes of context.

## Operational notes

* Rates use a 10 s sliding window; latency percentiles use the last 200 calls.
* `nvidia-smi` is called once per interval. That is ~30 ms of CPU and it is why
  the dashboard needs no driver bindings or `pynvml`.
* The snapshot is assembled per request, so a page opened right after traffic
  sees that traffic; there is no cached frame to go stale.
* `HS_MONITOR=0` disables the sampler and the endpoints on a worker you never
  look at directly (the controller still aggregates).
* `GET /api/local` is the worker-level payload the controller merges: role,
  loaded model info and that worker's own counters.
* Model management lives on the other page: see `/models` in
  [`API.md`](API.md#admin-api-the-models-page).
