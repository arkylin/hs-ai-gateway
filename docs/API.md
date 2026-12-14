# API

Base URL `http://<host>:8000`. Every request except `/healthz`, `/livez` and the
page assets needs `Authorization: Bearer <HS_API_KEY>` when a key is set. The
key can also arrive as `X-API-Key` or `?key=` (the SSE stream needs the query
form, since EventSource cannot set headers).

Errors follow the OpenAI envelope:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": null}}
```

## GET /healthz

No auth. In `proxy` mode it aggregates both workers:

```json
{"status": "ok", "mode": "proxy",
 "backends": {"embed": {"url": "http://127.0.0.1:18101", "ok": true, "detail": {"…"}},
              "rerank": {"url": "http://127.0.0.1:18102", "ok": true, "detail": {"…"}}}}
```

`status` is `degraded` when either worker is unreachable. A worker's own
`/healthz` reports `mode`, `device`, `modalities`, dtype and int8 details.

## GET /v1/models and /v1/models/{id}

```json
{"object": "list", "data": [
  {"id": "embeddinggemma-2", "object": "model", "kind": "embedding",
   "dimensions": 768, "modalities": ["text", "image", "audio", "video"],
   "prompt_names": ["Retrieval-query", "Retrieval-document", "STS", "…"]},
  {"id": "hs-rerank-1", "object": "model", "kind": "rerank",
   "modalities": ["text"], "max_tokens": 8192, "aliases": ["reranker", "…"]}
]}
```

## POST /v1/embeddings

| Field | Type | Notes |
|---|---|---|
| `input` | string \| array \| conversation | one item in, one vector out |
| `messages` | array | chat-style alternative to `input`; fused into one vector |
| `model` | string | must equal `HS_EMBED_NAME` |
| `dimensions` | int | truncate then re-normalize |
| `encoding_format` | `float` \| `base64` | base64 is little-endian float32 |
| `prompt_name` | string | one of the model's prompts; unknown names list the valid set |

Input elements may be a plain string, `{"text": ...}`, a content-part object, or
a conversation. Parts: `text`/`input_text`, `image_url`/`image`/`input_image`
(data: or http), `input_audio` (OpenAI `{data, format}`, base64 or data: URL),
`input_video` (data:, base64 or http; requires `torchcodec`).

```json
{"object": "list",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.013, -0.041, "…"]}],
 "model": "embeddinggemma-2",
 "usage": {"prompt_tokens": 16, "total_tokens": 16}}
```

Batching is by token budget: up to `HS_ENCODE_BATCH` items per forward pass,
capped by `HS_TEXT_TOKEN_BUDGET` tokens in total. If a batch still runs out of
memory it is halved and retried, and a single input is truncated to
`HS_MAX_TEXT_TOKENS` tokens instead of failing the request.

## POST /v1/rerank

| Field | Type | Notes |
|---|---|---|
| `query` | string | |
| `documents` | array of string or `{"text": ...}` | |
| `model` | string | `HS_RERANK_NAME` or one of its aliases |
| `top_n` | int | keep the best N |

Documents are bucketed by token length so a batch pads to its own longest
member, not to `max_length`. Batch size is
`min(HS_RERANK_BATCH, HS_RERANK_TOKEN_BUDGET / longest)`, never below 8.

```json
{"model": "hs-rerank-1", "usage": {"prompt_tokens": 32, "total_tokens": 32},
 "results": [{"index": 1, "relevance_score": 7.35, "document": {"text": "…"}}]}
```

Results always come back sorted by score, best first. Scores are raw
cross-encoder logits; compare them within one query, not across queries.

## POST /v1/chat/completions

`400 endpoint_not_supported`. This gateway has no generative model, and saying so
explicitly is friendlier than a 404 from a client that guessed the endpoint.

## Admin API (the `/models` page)

Available when the process is the controller (`HS_MODE=proxy` with
`HS_SUPERVISOR=1`, which is the default). Everything else answers `409` with a
message saying so. Same auth as the rest of the API.

| Method | Path | Body / meaning |
|---|---|---|
| GET | `/api/admin/state` | workers, jobs, models on disk, the catalog, the residents |
| POST | `/api/admin/download` | `{"repo_id": "BAAI/bge-m3", "kind": "embed"}` → job |
| POST | `/api/admin/download/{id}/cancel` | stop a queued or running job |
| POST | `/api/admin/activate` | `{"role": "embed", "model": "BAAI/bge-m3", "name": "bge-m3"}` → persists and restarts that worker |
| POST | `/api/admin/worker/{role}/restart` | restart `embed` or `rerank` |
| POST | `/api/admin/worker/{role}/stop` | stop it (its endpoint answers 502 until restarted) |
| POST | `/api/admin/rescan` | re-read the models directory, drop empty leftovers |
| GET | `/api/admin/config` | the saved file and the effective settings |
| PUT | `/api/admin/config` | `{"values": {"HS_PORT": 8000}}`; returns `restart_required` |
| GET | `/api/admin/access` | keys (masked), the allow-list, whether a key is required |
| PUT | `/api/admin/access` | `{"allow_ips": ["10.0.0.0/8"]}`; empty list = every address |
| POST | `/api/admin/keys` | `{"name": "crawler", "allowed_ips": []}` → the key, shown once |
| PATCH | `/api/admin/keys/{id}` | `{"enabled": false}`, `{"name": ...}`, `{"allowed_ips": [...]}` |
| DELETE | `/api/admin/keys/{id}` | revoke a key; the last enabled one cannot be deleted |

`/api/admin/state` in short:

```json
{"controller": true,
 "workers": [{"role": "embed", "state": "ready", "model": "/models/bge-m3",
              "name": "bge-m3", "port": 18101, "pid": 1234, "uptime_s": 42.1,
              "restarts": 0, "error": null, "log": ["…"]}],
 "jobs": [{"id": "ab12", "repo_id": "BAAI/bge-m3", "state": "running",
           "bytes_done": 104857600, "bytes_total": 734003200, "percent": 14.3}],
 "residents": {"embed": {"model": "…", "name": "…"}, "rerank": {"…": "…"}},
 "models": [{"id": "BAAI/bge-m3", "kind": "embed", "bytes": 734003200}],
 "catalog": [{"id": "BAAI/bge-m3", "kind": "embed", "note": "…"}],
 "models_dir": "/srv/models", "config_file": "/home/me/.hs-ai-gateway/config.json"}
```

Worker states: `stopped`, `starting`, `downloading` (first run is fetching the
weights), `ready`, `failed`.

## Access control

Keys live in `~/.hs-ai-gateway/keys.json` (next to the config; `HS_KEYS`
overrides the path). The file is seeded from `HS_API_KEY` on the first start, so
upgrading an existing deployment does not lock its clients out. After that the
file is the source of truth: creating, disabling and deleting a key take effect
on the next request, with no restart.

Two layers of address filtering:

* `access.allow_ips` — the whole service (empty = any address);
* `allowed_ips` on a key — narrows that one key further.

Each accepts a single address (`192.168.22.23`), a CIDR block
(`192.168.22.0/24`) or `*`. **Loopback is always accepted** so that locking
yourself out is recoverable from the machine: every other address is refused
even with a valid key.

Failures are distinguishable:

| Status | `code` | Meaning |
|---|---|---|
| 401 | `invalid_api_key` | no key, or one that is not enabled / does not exist |
| 403 | `ip_forbidden` | correct key, wrong address (the message names the caller) |

The pages (`/models`, `/monitor`) and their assets are always served so the
browser can show the key prompt and an "address not allowed" notice; only data
is guarded. The secret is returned once at creation and only its first and last
four characters are ever listed again.

Locked out, with nothing allowed from the outside? On the machine itself:

```bash
curl -s -X PUT http://127.0.0.1:8000/api/admin/access \
  -H "Authorization: Bearer <any working key>" -H 'Content-Type: application/json' \
  -d '{"allow_ips": []}'
```

## Aliases

`/embeddings`, `/rerank` and `/chat/completions` are rewritten to the `/v1/...`
paths before routing, so a client whose base URL leaves out `/v1` still works.
`/models` is **not** rewritten: it is the model management page.
