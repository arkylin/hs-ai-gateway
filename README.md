# HS AI Gateway

OpenAI-compatible **embedding + rerank** service for one GPU, with the two
things a first run always needs: **download models from the browser** and **pick
which model stays resident** — plus a live monitor for the hardware.

No shell scripts, no systemd requirement, no Docker requirement. One Python
package that starts the same way on Windows, macOS and Linux:

```
POST /v1/embeddings   multilingual text, image, audio, video  ->  vectors
POST /v1/rerank       (query, documents)                      ->  0..1 relevance
GET  /v1/models       model list with kind, modalities, dims
GET  /healthz         aggregated health of every worker

GET  /models          manage models: download, choose the resident one
GET  /monitor         live dashboard: GPU, VRAM, CPU, RAM, throughput, requests
```

## The two pages

`/models` — what is on disk, what is running, what to fetch next:

![models page](docs/models.png)

`/monitor` — hardware and throughput, one push per second:

![monitor dashboard](docs/monitor.png)

The page opens with a status strip: overall state, one pill per model (its
supervisor state and port), request rate, p95 and totals, plus a VRAM make-up
bar split into embed / rerank / other / free. Below it, eight metric cards each
carry their own icon and accent colour, a sparkline with a mean / peak / low line
and a delta against 30 s ago; then a VRAM donut, a throughput chart with an mm:ss
axis and a hover tooltip, and the tables (models, GPU detail, recent requests).
Dark and light themes are both defined — the toggle remembers the choice — and
the grid is `auto-fit`, so a narrow window gets two columns instead of one long
stack. Still one CSS file, one JS file, no CDN, no build step.

## Quick start

```bash
git clone https://github.com/arkylin/hs-ai-gateway && cd hs-ai-gateway
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e . -r requirements.txt -r requirements-gpu.txt
python start.py                                     # or: python -m hsgateway
```

It opens <http://localhost:8000/models>. The two workers start with the default
models; if those weights are not on disk, each one says so in its log and you
pick a model on that page instead (or paste any Hugging Face repo id), wait for
the progress bar, and press **嵌入** / **重排** to make it the resident model.
Both pages work from then on, and so do the two API endpoints.

The defaults are the two models this gateway was built around —
`embeddinggemma-2` (768-d, text/image/audio/video) and `hs-rerank-1`
(int8 CrossEncoder). They are **directory names**, so the weights have to be in
`HS_MODELS_DIR` (default `./models`); point that variable at the directory that
already holds them and the first start finds them with no download at all.

On a machine without those weights, either copy them in or use the page to fetch
something else: `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` for multilingual work,
or the two ~90 MB MiniLM models (`all-MiniLM-L6-v2` and
`ms-marco-MiniLM-L-6-v2`) for a quick CPU-only trial. Whatever you pick is
remembered in the config file and becomes the default from then on.

## Why this instead of a general inference server

* **Embedding and rerank only.** No chat endpoint, no sampling knobs, no model
  zoo. The contract is the one a RAG pipeline already speaks: the OpenAI
  embeddings shape and the Cohere/Jina rerank shape.
* **Two models, two processes, one port.** A controller owns one worker per
  model. Each worker has its own VRAM, lock and crash domain, so a big embedding
  batch cannot starve a rerank call and one worker dying leaves the other
  serving. The controller restarts a worker that exits, and a worker exits on its
  own if the controller disappears.
* **Runs anywhere Python runs.** Workers are plain child processes: no shell, no
  service manager, no `sudo`. Autostart is optional and written per platform by
  `deploy/install.py --service` (systemd / launchd / Startup folder).
* **Built for small cards.** Batches are sized by token budget with OOM backoff,
  the reranker quantizes its linear layers to int8 (DP4A), and on Pascal
  (GTX 10xx) the backbone stays in fp32 because bf16 is emulated there. A
  GTX 1080 with 8 GB runs both models with headroom.
* **Downloads that respect the disk.** Only the files sentence-transformers
  reads are fetched: no ONNX, no TensorFlow, no Flax, no duplicate
  `pytorch_model.bin` next to safetensors. A 90 MB model pulls 90 MB, not 890.
* **Keys and addresses you can change from the page.** Add or revoke an API
  key, disable it, or tie it to a subnet — from `/models`, taking effect on the
  next request. A service-wide allow-list sits in front, and loopback always
  passes so a wrong rule is recoverable on the machine itself.
* **A dashboard that shows the truth.** Hardware comes from `nvidia-smi` and
  `psutil`, throughput and latency come from the workers themselves. When a
  sensor is missing the number stays `—`; nothing is invented.

## Configuration

Everything is an environment variable, and every one is optional. Settings saved
from the pages go to `~/.hs-ai-gateway/config.json` (`HS_CONFIG` overrides the
path); a real environment variable always wins over that file. See
[`.env.example`](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `HS_MODE` | `proxy` | `proxy` = controller, `all` = both models in one process, `embed` / `rerank` = one model, `monitor` = dashboard only |
| `HS_HOST` / `HS_PORT` | `0.0.0.0` / `8000` | bind address |
| `HS_API_KEY` | empty | bearer key; empty = open |
| `HS_MODELS_DIR` | `./models` | weights; a bare name resolves here, then as a HF repo id |
| `HS_EMBED_MODEL` / `HS_EMBED_NAME` | `embeddinggemma-2-st` / `embeddinggemma-2` | weights and the id clients send |
| `HS_RERANK_MODEL` / `HS_RERANK_NAME` | `hs-rerank-1` / `hs-rerank-1` | same for the reranker |
| `HS_DEVICE` | `auto` | `auto` \| `cuda` \| `cuda:1` \| `cpu` \| `mps` |
| `HS_EMBED_DTYPE` / `HS_RERANK_DTYPE` | `auto` | `auto` = bf16 on Ampere+, fp32 on older cards |
| `HS_RERANK_INT8` | `1` | int8 linear layers for the reranker |
| `HS_SUPERVISOR` | `1` | spawn workers; `0` = load the models in this process |
| `HS_BASE_PORT` | `18101` | first worker port; the second is the next free one |
| `HS_BACKEND_KEY` | `HS_API_KEY` | key the controller presents to its workers |
| `HS_ALLOW_IPS` | empty | client addresses allowed to reach the API: single IP, CIDR or `*`; loopback always passes |
| `HS_KEYS` | `keys.json` next to the config | where the API keys live |
| `HS_TRUST_PROXY` | `0` | take the client address from `X-Forwarded-For` (only behind a proxy) |
| `HS_MONITOR` / `HS_MONITOR_PUBLIC` | `1` / `0` | dashboard on, and whether its data endpoints need the key |
| `HF_ENDPOINT` | `https://huggingface.co` | set `https://hf-mirror.com` where that is faster |

## API

```bash
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $HS_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"embeddinggemma-2","input":["查询：社保政策","文档正文……"]}'

curl -s localhost:8000/v1/rerank \
  -H "Authorization: Bearer $HS_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"hs-rerank-1","query":"部署嵌入服务",
       "documents":["今天天气不错","这台机器部署了嵌入与重排服务"]}'
```

One input item yields one vector, which is what vLLM's pooling API does:

```json
{"input": "text"}                            -> 1 vector
{"input": ["a", "b"]}                        -> 2 vectors
{"input": [{"role":"user","content":[…]}]}   -> 1 vector, whole conversation fused
{"messages": [{"role":"user","content":[…]}]} -> 1 vector, fused
```

Content parts may be `text`, `image_url` (data: or http), `input_audio` (any
ffmpeg-readable container) and `input_video` (needs `torchcodec`). `dimensions`
truncates and re-normalizes; `encoding_format` accepts `float` or `base64`;
`prompt_name` selects one of the model's task prompts. Full shapes, error codes
and the admin endpoints are in [`docs/API.md`](docs/API.md).

## Deployment

| Shape | Command |
|---|---|
| Local, any OS | `python start.py` |
| Installed copy | `python deploy/install.py --dir ~/hs-ai-gateway` |
| Autostart on boot | `python deploy/install.py --service` (systemd / launchd / Startup) |
| Docker | `docker compose -f deploy/docker/docker-compose.yml up -d` |
| One process, no controller | `python -m hsgateway serve --no-supervisor --mode all` |

Details, model sizing and troubleshooting: [`docs/DEPLOY.md`](docs/DEPLOY.md).

## Layout

```
start.py            double-clickable launcher
hsgateway/
  __main__.py       CLI: serve, worker, download, init, info, open
  config.py         one Settings object; env + saved config file
  config_store.py   the JSON file behind the pages
  supervisor.py     controller: spawn, health-check, restart, swap models
  downloads.py      background download queue with live byte progress
  registry.py       what is on disk, what it is, what it suggests
  app.py            routes, auth wrapper, admin API
  inputs.py         OpenAI/vLLM payload -> model inputs (text/image/audio/video)
  embedder.py       SentenceTransformer with budgeted, OOM-safe batching
  reranker.py       CrossEncoder with int8 GEMM linears
  monitor.py        the aggregation behind /api/monitor
  hardware.py       nvidia-smi + psutil sampling thread
  stats.py          rates, percentiles, recent requests
  static/           /models and /monitor: HTML + CSS + JS, no build step
deploy/             install.py, docker/
scripts/            smoke_test.py
tests/              pytest: config, registry, stats, admin API, supervisor
```

## 中文速览

* `python start.py` 或 `python -m hsgateway` 就能跑；Windows / macOS / Linux 同一条命令，不依赖 .sh、systemd 或 Docker。
* 打开 `/models` 在网页里下模型、点一下设为常驻；默认就是线上在用的 `embeddinggemma-2` + `hs-rerank-1`（本地目录名，把权重放进 `HS_MODELS_DIR` 即可，不联网）。
* 下模型只拉 sentence-transformers 真正用到的文件（不拉 onnx / TF / 重复 .bin），90 MB 的模型就下 90 MB。
* 控制器拉起两个 worker 子进程：各自锁、各自显存、各自崩溃域；worker 崩了自动重启，控制器被强杀时 worker 也会自己退出，不会残留占显存。
* `/monitor` 实时看 GPU / 显存 / 温度 / 功耗 / CPU / 内存 / 磁盘，以及每个 worker 的吞吐与 p95 延迟。顶部状态条给出整体状态、每个模型的状态与端口、显存构成；八张指标卡各有配色与 sparkline（均/峰/谷 + 30 秒对比），下面是显存圆环、可 hover 的吞吐图和三张表；深/浅色一键切换。
* 老卡（Pascal）自动留在 fp32，重排走 int8，GTX 1080 8G 同时跑两个模型仍有余额。
* 开机自启可选：`python deploy/install.py --service` 按平台写 systemd / launchd / 启动文件夹。

## License

MIT. See [LICENSE](LICENSE).
