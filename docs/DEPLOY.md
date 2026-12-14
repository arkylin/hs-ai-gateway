# Deployment

Four shapes, in increasing order of how much you have to think. All of them are
Python: there is no shell script to translate and no service manager to learn.

## 1. Double-click (`start.py`)

```bash
python start.py                 # start, then open http://localhost:8000/models
python start.py --no-browser    # start and print the URLs only
python start.py --port 9000
```

On Windows, `start.cmd` does the same from Explorer (it prefers `.venv` when it
exists). This is the fastest path to a working service on a laptop.

## 2. The controller (`python -m hsgateway`)

```
client ──▶ controller (:8000)  pages: /models, /monitor
             ├──▶ worker embed   (127.0.0.1:18101)
             └──▶ worker rerank  (127.0.0.1:18102)
```

The controller is `HS_MODE=proxy` with `HS_SUPERVISOR=1`, which is the default.
It spawns the two workers as child processes, waits for each to answer
`/healthz`, restarts one that exits (3 attempts, 3/10/30 s backoff), and swaps a
model by stopping the old worker before starting the new one — a single GPU
cannot hold two copies.

Workers start in their own session, so:

* Ctrl+C on the controller shuts both down (bounded, parallel, ~8 s worst case);
* if the controller is killed outright, each worker notices within 3 s and exits
  on its own instead of holding VRAM forever.

Ports: `HS_BASE_PORT` and the next free port after it. If something else owns
18101/18102 the workers move on to the next free pair and the controller follows.
`/healthz` reports the actual URLs.

## 3. Installed copy with autostart

```bash
python deploy/install.py --dir ~/hs-ai-gateway --port 8000 --api-key sk-local
python deploy/install.py --service            # register autostart, same flags
```

What it does, in order:

1. checks for Python 3.10+ and creates `<dir>/.venv` unless `--no-venv`;
2. installs the API stack, then the model runtime (`--cpu` skips torch);
3. writes the config file the pages also use, with `HS_MODELS_DIR` under `<dir>`;
4. with `--service`, writes and enables an autostart entry:
   - Linux: `/etc/systemd/system/hs-ai-gateway.service` (needs sudo)
   - macOS: `~/Library/LaunchAgents/cn.ioioi.hs-ai-gateway.plist`
   - Windows: `…\Startup\hs-ai-gateway.cmd`

`--pip-arg=-i --pip-arg=<mirror>` passes a mirror through to pip.

### The unit it writes, and why

```ini
[Service]
Type=simple
User=i
WorkingDirectory=/opt/hs-ai-gateway
EnvironmentFile=/opt/hs-ai-gateway/env
Environment=LD_LIBRARY_PATH=/opt/hs-venv/lib
Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ExecStart=/opt/hs-venv/bin/python -m hsgateway serve --host 0.0.0.0 --port 8000
Restart=on-failure
RestartSec=5
KillMode=mixed          # controller gets SIGTERM, and stops its own workers
TimeoutStopSec=40       # embed takes ~25 s to load, rerank ~12 s
```

`KillMode=mixed` and a generous `TimeoutStopSec` matter: with the systemd default
the whole cgroup is signalled at once, the controller never gets to run its
bounded parallel shutdown, and `stop` looks like it hangs for 90 s. With this
unit `systemctl restart` takes about as long as a cold start (25–30 s here).

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` keeps VRAM from fragmenting
across model swaps — without it, swapping the embedding model twice in a row can
fail with a CUDA OOM even though the total is fine.

## Upgrading an installed copy

```bash
git pull                      # or unpack the new version over the directory
systemctl restart hs-ai-gateway
```

The unit never changes during an upgrade, and `HS_MODELS_DIR` is outside the code
directory, so the weights and the saved config survive. If the new version needs
a dependency the old one did not, install it into the same venv first:

```bash
/opt/hs-ai-gateway/.venv/bin/pip install -e /opt/hs-ai-gateway -r requirements.txt
```

## 4. Docker

```bash
export HS_MODELS_HOST=/srv/models        # keep the weights outside the image
export HS_API_KEY=sk-local
docker compose -f deploy/docker/docker-compose.yml up -d
open http://localhost:8000/models
```

One container runs the controller, which spawns both workers inside it, so a
single GPU is enough and there is no cross-container networking to configure.
Weights are a volume: download them once and recreating the container keeps them.

## One process, no controller

For a small card or an experiment where two CUDA contexts do not fit:

```bash
python -m hsgateway serve --no-supervisor --mode all --device cpu
```

Both models load into one process and share one lock. The pages still work, but
`/models` cannot download or swap anything — it says so in a banner, because
there are no workers to restart. Use the CLI (`python -m hsgateway download`)
instead.

## Keys and who may connect

Two things live in `~/.hs-ai-gateway/keys.json` (next to `config.json`;
`HS_KEYS` overrides the path):

```json
{"access": {"allow_ips": ["192.168.22.0/24"]},
 "keys": [{"id": "primary", "name": "默认", "key": "sk-...",
           "enabled": true, "allowed_ips": [], "created_at": 1765000000.0}]}
```

* The first start seeds it from `HS_API_KEY`, so nothing breaks on upgrade.
* Create/disable/delete from `/models` → **访问控制**, or over the API. Changes
  apply on the next request; no restart, no unit edit.
* `allow_ips` limits the whole service, `allowed_ips` on a key limits that key.
  Both take a single address, a CIDR block or `*`.
* The last enabled key cannot be deleted, and the last one cannot be disabled:
  a service with no key would be wide open.
* **Loopback is always allowed** — that is the way back when an allow-list
  excludes you. From the machine: `curl -X PUT http://127.0.0.1:8000/api/admin/access`
  with `{"allow_ips": []}`.

Behind nginx/Caddy, set `HS_TRUST_PROXY=1` so the client address comes from
`X-Forwarded-For`; without a proxy leave it off, or a caller could claim any
address in that header and walk around the allow-list.

## Models

Any SentenceTransformer works for embeddings and any CrossEncoder for rerank;
the names are configuration, not code.

```bash
python -m hsgateway download --embed BAAI/bge-m3 --rerank BAAI/bge-reranker-v2-m3
HS_EMBED_MODEL=$PWD/models/bge-m3 HS_EMBED_NAME=bge-m3 \
HS_RERANK_MODEL=$PWD/models/bge-reranker-v2-m3 HS_RERANK_NAME=bge-reranker-v2-m3 \
  python -m hsgateway serve --mode all
```

The defaults (`embeddinggemma-2`, `hs-rerank-1`) are **directory names**, not
repo ids: the weights have to be in `HS_MODELS_DIR`. Point that variable at the
directory that already holds them — `/opt/hs-models` in the reference
deployment — and the first start loads them without touching the network.

A value that is not on disk *and* looks like a repo id is downloaded into
`HS_MODELS_DIR` at first use, so the page and the loader always agree on where a
model lives. If a name is neither on disk nor a public repo, the worker fails
with a message saying exactly that, and `/models` still lets you pick something
else. `HS_*_NAME` is what clients send in `"model"`; keep it stable when you swap
weights underneath.

Downloads skip files sentence-transformers never loads (ONNX, TensorFlow, Flax,
CoreML, OpenVINO) and skip `pytorch_model.bin` when the repo ships safetensors.

## Sizing

| Card | Embedding | Rerank | Notes |
|---|---|---|---|
| GTX 1080 8 GB | fp32, ~3.0 GB | int8, ~0.7 GB | both fit with ~4 GB spare |
| RTX 3060 12 GB | bf16, ~1.6 GB | int8, ~0.7 GB | bf16 is native here |
| CPU only | fp32 | fp32 or int8 off | ~100 ms per small batch; fine for a laptop |

VRAM is dominated by the embedding model's activation workspace, not the
weights: one 1024x1024 image needs about 1.2 GB while it is being encoded, which
is why media inputs are encoded one at a time.

## Reverse proxy

Put nginx, Caddy or Cloudflare in front and keep the bearer key:

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_set_header Authorization $http_authorization;
    proxy_buffering off;              # the monitor uses SSE
    proxy_read_timeout 900s;          # big embedding batches take a while
}
```

`proxy_buffering off` matters: with buffering on, `/api/monitor/stream` arrives
in a burst instead of once per second.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `/models` says "not the controller" | started with `--no-supervisor` or a hand-written unit; use `python -m hsgateway` |
| a worker sits at `downloading` | first run is fetching weights; watch the log box on the page |
| `502 backend … unreachable` | that worker is stopped; restart it from the page |
| `503 this process does not serve …` | wrong `HS_MODE` for that port |
| monitor shows `no GPU` | `nvidia-smi` not on `PATH` |
| 401 on `/api/monitor` or `/api/admin/*` | key is set: paste it in the page's prompt, or `HS_MONITOR_PUBLIC=1` |
| a download is slow | set `HF_ENDPOINT=https://hf-mirror.com` before starting |
