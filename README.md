<div align="center">

# ICICLE AI Embed Service

**Self-hosted, OpenAI-compatible text embeddings on CPU, or in front of any model server.**

[![Build](https://github.com/ICICLE-ai/icicle-ai-embed-service/actions/workflows/build-push-deploy.yml/badge.svg)](https://github.com/ICICLE-ai/icicle-ai-embed-service/actions/workflows/build-push-deploy.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Version](https://img.shields.io/badge/version-0.3.0-informational.svg)](component-info.yaml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![OpenAI compatible](https://img.shields.io/badge/API-OpenAI%20compatible-412991.svg)](#post-v2embeddings)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED.svg)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg?logo=docker&logoColor=white)](#how-to-deploy-with-docker)

[Quickstart](#quickstart) · [Configuration](#configuration) · [API](#api-endpoints) · [Architecture](#architecture) · [Docs](https://icicle-ai.github.io/training-catalog/docs/ICICLE%20Embedding%20Service) · [Issues](https://github.com/ICICLE-ai/icicle-ai-embed-service/issues)

</div>

Self-hosted, **OpenAI-compatible** text embedding service. Point any OpenAI client (OpenAI SDK, LangChain, LlamaIndex, ...) at `base_url=https://<host>/v2` and get vectors back from a model you run yourself.

- **Two backends, picked by env:** run the model in-process on CPU with **onnxruntime** (default: Google's **EmbeddingGemma 2**, weight-only int8, 768-d; Qwen3-Embedding or other ONNX models via env), or forward to any OpenAI-compatible server such as **llama.cpp `llama-server`** on a separate pod, vLLM or Hugging Face TEI.
- **Vendor-neutral auth, picked by env:** `none` for local dev, or JWTs from **any issuer** that publishes a JWKS (Keycloak, Auth0, Okta, Entra ID, Google, or your own). Header names, claims and multiple issuers/tenants are all configurable.
- **One image, any deployment:** every setting is an environment variable; nothing provider-specific is baked in.
- **Secure by default in containers:** the image runs with `APP_ENV=prod`, which refuses to start without auth and rejects risky settings.

Pairs with the [ICICLE AI Vector Service](https://github.com/ICICLE-ai/icicle-ai-vector-service): this service produces vectors, that service stores and searches them.

**Tags:** `AI4CI` `Software`

### License

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for details.

## References

- [EmbeddingGemma 2 model card](https://huggingface.co/google/embeddinggemma-2) (default model)
- [EmbeddingGemma 2 ONNX export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)
- [Qwen3-Embedding ONNX export](https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX) (optional model)
- [OpenAI Embeddings API](https://platform.openai.com/docs/api-reference/embeddings)
- [ONNX Runtime](https://onnxruntime.ai/)
- [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [OpenID Connect Discovery](https://openid.net/specs/openid-connect-discovery-1_0.html)
- [Diataxis Framework](https://diataxis.fr/)

## Acknowledgements

*National Science Foundation (NSF) funded AI institute for Intelligent Cyberinfrastructure with Computational Learning in the Environment (ICICLE) (OAC 2112606)*

## Issue Reporting

Please report issues via [GitHub Issues](https://github.com/ICICLE-ai/icicle-ai-embed-service/issues). Include steps to reproduce, expected behavior, and any relevant logs.

---

# Tutorials

## Quickstart

### Prerequisites

- Python 3.11+ (no C/C++ toolchain needed - every dependency ships as a wheel)
- ~3 GB free RAM and ~1.5 GB free disk for the **one-time** first boot (download + quantize); afterwards ~240 MB on disk and ~0.6 GB RAM idle, up to ~2.5 GB under large batches

### Step 1: Configure

```bash
cp .env.example .env
```

The defaults run the ONNX backend with **auth disabled** (`AUTH_PRESET=none`, `APP_ENV=dev`), which is fine on your laptop. See [Configuration](#configuration) for every variable, and [How to Deploy to Production](#how-to-deploy-to-production) before exposing it to anyone else.

### Step 2: Install and Run

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
uvicorn src.app.main:app --port 8001
```

First boot downloads the fp32 EmbeddingGemma 2 export (~1.1 GB) to a temp dir, quantizes it once (a few seconds) and keeps only the ~240 MB result under `$HF_HOME/onnx-models`. Later boots load from that cache in about a second, also offline.

### Step 3: Embed something

```bash
curl -s http://localhost:8001/v2/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "onnx-community/embeddinggemma-2-ONNX", "input": "hello world"}'
```

---

# How-To Guides

## How to Use the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8001/v2", api_key="<access token, or anything when AUTH_PRESET=none>")
MODEL = client.models.list().data[0].id

docs = client.embeddings.create(model=MODEL, input=["Photosynthesis converts light into chemical energy."])
query = client.embeddings.create(
    model=MODEL,
    input="how do plants make food",
    extra_body={"input_type": "query"},  # applies the model's query prompt
)
print(len(docs.data[0].embedding), docs.usage.prompt_tokens)
```

The SDK sends the key as `Authorization: Bearer <key>`, so with auth enabled pass your access token as `api_key` (and keep `Authorization` in `AUTH_HEADERS`, which is the `oidc` default).

## How to Embed Documents and Queries

Set `input_type: "query"` on search queries and leave the default (`document`) for passages. The service wraps each in the model's prompt, so clients never format prompts themselves. With the default EmbeddingGemma 2:

| `input_type` | Prompt sent to the model | Setting |
| --- | --- | --- |
| `document` (default) | `title: {title} \| text: {text}` | `DOCUMENT_TEMPLATE` |
| `query` | `task: {instruction} \| query: {text}` | `QUERY_TEMPLATE` |

Using the right prompt on each side materially improves retrieval quality.

```bash
curl -s http://localhost:8001/v2/embeddings \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{
    "model": "onnx-community/embeddinggemma-2-ONNX",
    "input": "how do plants make food",
    "input_type": "query",
    "instruction": "question answering"
  }'
```

`instruction` is optional and only applies to queries; it defaults to `DEFAULT_QUERY_INSTRUCTION` (`search result`). EmbeddingGemma 2 tasks include `search result`, `question answering`, `fact checking`, `code retrieval`, `classification`, `clustering` and `sentence similarity`.

### Document titles

Send `title` with documents to give each chunk its context, such as the page and section it came from. The title fills the prompt's `{title}` slot, so it doesn't take space in `text` or end up in the text your search index stores. This helps most when many chunks look alike, for example the install steps of several different components.

```bash
curl -s http://localhost:8001/v2/embeddings \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{
    "model": "onnx-community/embeddinggemma-2-ONNX",
    "input": ["Run `uv sync`, then `uv run main.py --config config.yaml`.", "Set `CACHE_ENABLED=true`."],
    "title": ["Embed Service - How-To Guides > Install", "Embed Service - How-To Guides > Caching"]
  }'
```

The model receives `title: Embed Service - How-To Guides > Install | text: Run uv sync, ...`.

- `title` can be one string for every input, or a list with one entry per input (`null` entries mean no title). A list of a different length is rejected.
- A missing, empty or `null` title becomes `none`, so requests without `title` get the same vectors as before.
- Each title can be up to 1,000 characters; whitespace is collapsed to a single line.
- `title` is ignored for queries and when `DOCUMENT_TEMPLATE` has no `{title}` placeholder (for example `{text}` for Qwen3).
- With the OpenAI SDK, pass it via `extra_body={"title": ...}`. `/v1/embed` accepts it too.
- To get the benefit, embed documents with titles at indexing time. Queries don't change.

## How to Get Smaller Vectors or Base64 Output

- `"dimensions": 256` returns the first 256 components, re-normalized. EmbeddingGemma 2 is trained Matryoshka-style for 768, 512, 256 and 128 dimensions, so truncated vectors stay useful (other values work but aren't trained). Use the same value for indexing and querying.
- **Server-wide default:** set `DEFAULT_DIMENSIONS=256` (for example) and every response is 256-d unless the request sends its own `dimensions`, which always wins (up to the model's own size). Unset or `0` means no truncation: you get whatever size the model produces (768 for the default EmbeddingGemma 2, 1024 from a Qwen3 remote server, and so on). It applies to the deprecated `/v1/embed` too, so all clients get vectors that fit the same index. The service refuses to start if it is larger than the model.
- `"encoding_format": "base64"` returns little-endian float32 bytes, base64-encoded (about 4x smaller on the wire). The OpenAI SDK requests and decodes this automatically.

## How to Batch Embed

Send a list (up to `MAX_INPUTS_PER_REQUEST` strings, each up to `MAX_CHARS_PER_INPUT` characters). The ONNX backend sorts inputs by length and runs them in batches of `BATCH_SIZE`, then returns vectors in input order.

## How to Configure Authentication

Auth is chosen entirely by env, so the same image works with any identity provider.

**No auth (local dev, or behind a trusted gateway).** This is the default:

```bash
AUTH_PRESET=none
```

**Any OIDC provider.** The JWKS URL is discovered from the issuer's `/.well-known/openid-configuration` at startup, unless `AUTH_JWKS_URL` is set:

```bash
AUTH_PRESET=oidc
AUTH_ISSUER=https://keycloak.example.org/realms/myrealm
AUTH_AUDIENCE=embed-service            # optional; aud is checked only when set
AUTH_REQUIRED_CLAIMS={"scope": "embed"} # optional
```

**Several issuers or tenants:**

```bash
AUTH_PRESET=oidc
AUTH_ISSUERS=[{"issuer":"https://kc.example.org/realms/a"},{"issuer":"https://kc.example.org/realms/b"}]
# or one issuer whose tokens carry a tenant claim:
AUTH_TENANT_CLAIM=tenant
AUTH_REQUIRED_CLAIMS={"tenant": ["a", "b"]}
```

**Any other JWT issuer** (no OIDC discovery document, custom header and claims):

```bash
AUTH_PRESET=oidc
AUTH_ISSUER=https://auth.example.org/tokens
AUTH_JWKS_URL=https://auth.example.org/tokens/jwks.json
AUTH_HEADERS=X-Api-Token,Authorization          # first header present wins
AUTH_USERNAME_CLAIM=org/username,sub            # first claim present wins
AUTH_TENANT_CLAIM=org/tenant
AUTH_REQUIRED_CLAIMS={"org/token_type": "access", "org/tenant": ["team-a", "team-b"]}
```

No identity provider is special-cased in the code: everything provider-specific is one of the `AUTH_*` settings above.

How a request is checked:
1. The token is taken from the first header in `AUTH_HEADERS` that is present.
2. Its `iss` must be one of the configured issuers. Unknown issuers are rejected, and keys are never fetched from a URL inside the token.
3. The signature is verified with that issuer's JWKS (cached, refetched when a new `kid` appears), then `exp`/`nbf`/`iss` are checked, plus `aud` if configured.
4. `AUTH_REQUIRED_CLAIMS` are checked. A mismatch on the tenant claim returns `403`; everything else returns `401`.

## How to Choose a Backend (onnx or remote)

Each running instance uses **exactly one** backend, set by `EMBED_BACKEND` at startup. It is not both at once: switching is an env change plus a restart, with no rebuild. To use both, run two deployments of the same image, one per backend.

| | `EMBED_BACKEND=onnx` (default) | `EMBED_BACKEND=remote` |
| --- | --- | --- |
| Where the model runs | In this pod, on CPU (onnxruntime) | On another server (llama.cpp, vLLM, TEI, a hosted API), on CPU or GPU |
| This pod needs | ~0.6 GB RAM idle, up to ~2.5 GB under load (~3 GB on first boot while quantizing), 4+ cores | About 200 MB RAM, 1 core |
| Use when | One small, self-contained deployment | You want a GPU, to scale the model on its own, or to share one model server between services |

Either way this service still handles auth, caching, query templates, normalization, `dimensions` and limits, so clients see the same API.

Minimal env, CPU in-process:

```bash
EMBED_BACKEND=onnx
N_THREADS=4                 # match the pod's CPU limit
AUTH_PRESET=oidc
AUTH_ISSUER=https://idp.example.org/realms/main
ALLOWED_ORIGINS=["https://app.example.org"]
```

Minimal env, remote model server (set the prompts for whatever model it serves, see [How to Use a Different Model](#how-to-use-a-different-model)):

```bash
EMBED_BACKEND=remote
REMOTE_BASE_URL=http://embed-model:8080/v1
MODEL_NAME=embeddinggemma-2
MAX_CONCURRENT_REQUESTS=4
AUTH_PRESET=oidc
AUTH_ISSUER=https://idp.example.org/realms/main
```

## How to Use a Different Model

The defaults are EmbeddingGemma 2's. To run another model, change the model and its prompts together. Vectors from different models aren't comparable, so switching means re-indexing.

**Qwen3-Embedding-0.6B** (in-process, 1024-d, also pinned to a tested commit):

```bash
MODEL_REPO=onnx-community/Qwen3-Embedding-0.6B-ONNX
QUERY_TEMPLATE="Instruct: {instruction}\nQuery: {text}"
DEFAULT_QUERY_INSTRUCTION="Given a web search query, retrieve relevant passages that answer the query"
DOCUMENT_TEMPLATE={text}
POOLING=last
PADDING_SIDE=left
```

**A model without prompts** (most BERT-style models): `QUERY_TEMPLATE={text}`, `DOCUMENT_TEMPLATE={text}`, and the `POOLING` from its model card (usually `mean` or `cls`).

Exports that output a pooled `sentence_embedding` (like EmbeddingGemma 2) ignore `POOLING`. Other models are downloaded from `main` unless you set `MODEL_REVISION`; pin one so vectors can't change underneath your index.

## How to Run llama.cpp (or vLLM / TEI) on a Separate Pod

Run the model server on its own pod and point this service at it with `EMBED_BACKEND=remote`. This service keeps auth, caching, prompts, normalization, `dimensions` and request limits; the model server only runs the model. The prompts are applied here, so set them for the model the server runs. Example with Qwen3-Embedding on llama.cpp:

```bash
# model pod
llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf --embeddings --pooling last \
  --host 0.0.0.0 --port 8080 -c 8192 -ub 8192

# this service
EMBED_BACKEND=remote
REMOTE_BASE_URL=http://llama-embed:8080/v1     # or https://... (REMOTE_VERIFY_TLS / CA bundle)
MODEL_NAME=qwen3-embedding-0.6b                 # id your clients send
MAX_CONCURRENT_REQUESTS=4                       # in-flight calls to the model pod
QUERY_TEMPLATE="Instruct: {instruction}\nQuery: {text}"
DEFAULT_QUERY_INSTRUCTION="Given a web search query, retrieve relevant passages that answer the query"
DOCUMENT_TEMPLATE={text}
```

The two pods can start in any order. If the model server is down at boot, this service logs a warning, `/readyz` returns `503`, and requests return `502` until it is reachable again. Failed calls (connection errors, 408/429/5xx) are retried `REMOTE_MAX_RETRIES` times with backoff, honouring `Retry-After`. Use `REMOTE_API_KEY` if the model server needs a static key, or `REMOTE_FORWARD_AUTH=true` to pass the caller's token through.

### What the remote backend does and doesn't change

**By default (nothing extra set), this service:**
- returns vectors at **the size the remote model produces**. A 1024-d model gives 1024-d vectors, a 768-d model 768-d. The size is read from the server's replies, never assumed from the default in-process model.
- always asks the model server for full-size vectors. `dimensions` is never forwarded, so servers that don't support it (such as llama-server) work.
- adds the prompts from `QUERY_TEMPLATE` / `DOCUMENT_TEMPLATE` before sending text. They default to EmbeddingGemma 2's, so **set them for the model the server runs** (or `{text}` for a model without prompts).
- normalizes vectors to unit length, as OpenAI does.
- caches query vectors in Redis and reports usage from the server's token count.

**Vectors are shortened only if you ask for it:**
- a request sends `dimensions` (it always wins, up to the model's size), or
- the operator sets `DEFAULT_DIMENSIONS` (applies when a request sends none).

Only shorten models trained for it (Matryoshka, e.g. EmbeddingGemma 2, Qwen3-Embedding). For other models leave both unset.

**Not done for you:** model choice and quantization (the model server's job), and checking `DEFAULT_DIMENSIONS` at startup when the server is down then. In that case it is checked on each request instead (`500` if it is larger than the model).

## How to Deploy with Docker

```bash
docker build -t embed-service .

# local try-out without auth (the image defaults to APP_ENV=prod, which requires auth)
docker run --rm -p 8001:8000 -e APP_ENV=dev \
  -v embed-models:/home/app/.cache/huggingface embed-service

# real deployment
docker run -d -p 8000:8000 --env-file prod.env \
  -v embed-models:/home/app/.cache/huggingface embed-service
```

Mount any persistent storage at `/home/app/.cache/huggingface` (Docker volume, Kubernetes PVC, or your platform's volume) so the quantized model survives restarts. About 250 MB is needed for the default model (about 620 MB for Qwen3-Embedding-0.6B). The fp32 source used for quantization goes to the container's temp dir (or `ONNX_SOURCE_DIR`) and is deleted afterwards.

- Use `/healthz` for liveness and `/readyz` for readiness.
- Set `N_THREADS` to the container's CPU limit; onnxruntime otherwise sizes its pool from the host's cores.
- The image runs one uvicorn worker on purpose. Scale with replicas. `UVICORN_HOST`, `UVICORN_PORT` and `UVICORN_WORKERS` can be overridden.

## How to Deploy to Production

`APP_ENV` switches the service between permissive local defaults and production guards:

| | `APP_ENV=dev` (default for `uvicorn`) | `APP_ENV=prod` (default in the Docker image) |
| --- | --- | --- |
| `AUTH_PRESET=none` | allowed, with a warning | **refuses to start** unless `AUTH_ALLOW_NONE=true` |
| `ALLOWED_ORIGINS=["*"]` without auth | warning | **refuses to start** |
| `REMOTE_VERIFY_TLS=false` | warning | **refuses to start** |
| Tokens sent over plain `http` to a non-local remote/MLflow host | warning | **refuses to start** |
| `ALLOWED_ORIGINS=["*"]` with auth | warning | warning |

Nothing else changes between the two: limits, logging and API behaviour are identical.

Checklist:
1. **Auth:** set `AUTH_PRESET=oidc` and your issuer (see [How to Configure Authentication](#how-to-configure-authentication)). Use `AUTH_ALLOW_NONE=true` only if a gateway in front of the service already authenticates every request.
2. **CORS:** leave `ALLOWED_ORIGINS` empty unless a web page calls the API directly from the browser. If one does, list exactly its origin(s), e.g. `["https://app.example.org"]`. SDKs, backends and curl don't use CORS at all.
3. **TLS:** terminate HTTPS in front of the service (ingress, load balancer or reverse proxy). Tokens are bearer credentials.
4. **Limits:** review `MAX_INPUTS_PER_REQUEST`, `MAX_TOKENS_PER_REQUEST`, `MAX_REQUEST_BYTES` and `QUEUE_TIMEOUT_SECONDS` for your hardware. Add per-user rate limiting at your gateway if the service is shared widely.
5. **Model:** keep the default pinned revision, or pin your own with `MODEL_REVISION`, so vectors don't change underneath your index.
6. **Resources:** set `N_THREADS` to the CPU limit, mount a volume for the model cache, and use `/readyz` as the readiness probe.

## How to Migrate from /v1

`/v1/embed` and `/v1/model` still work, but respond with `Deprecation: true` and a `Link` header pointing to `/v2` (plus `Sunset` when `V1_SUNSET_DATE` is set).

| v1 | v2 |
| --- | --- |
| `POST /v1/embed` `{input, input_type, instruction, normalize}` | `POST /v2/embeddings` `{model, input, input_type, instruction, dimensions, encoding_format}` |
| response `{model, dim, input_type, normalized, data:[{index, embedding}]}` | response `{object:"list", data:[{object:"embedding", index, embedding}], model, usage}` |
| `GET /v1/model` | `GET /v2/models`, `GET /v2/models/{id}` |
| errors `{"detail": ...}` | errors `{"error": {message, type, param, code}}` |

v2 vectors are always unit-length (as in OpenAI). If you relied on `normalize: false`, keep using v1 for now.

**Upgrading from 0.2.x:** the default model changed from Qwen3-Embedding-0.6B (GGUF, 1024-d) to EmbeddingGemma 2 (768-d). Re-embed your corpus, or keep Qwen with the settings in [How to Use a Different Model](#how-to-use-a-different-model). v1 clients that send Qwen-style `instruction` sentences should switch to EmbeddingGemma task names (e.g. `question answering`) or drop `instruction`.

## Troubleshooting

- **Startup exits with "Refusing to start"**: the message names the setting. Common cases: `APP_ENV=prod` (the Docker default) without `AUTH_PRESET=oidc`; OIDC discovery can't reach `<issuer>/.well-known/openid-configuration` (set `AUTH_JWKS_URL`); or an unsafe combination listed in [How to Deploy to Production](#how-to-deploy-to-production).
- **`413 request_too_large`**: the body exceeds `MAX_REQUEST_BYTES`. Split the batch.
- **`400` "...MAX_TOKENS_PER_REQUEST"**: the batch has too many tokens in total. Split it into smaller requests.
- **Browser gets a CORS error**: add the page's origin to `ALLOWED_ORIGINS`.
- **`401`**: check the header name (`AUTH_HEADERS`), that the token isn't expired, and that its `iss` exactly matches a configured issuer (including trailing slashes).
- **`404 model_not_found`**: send the id from `GET /v2/models` as `model`.
- **`503 Server is busy`**: requests waited longer than `QUEUE_TIMEOUT_SECONDS` for an inference slot. Add replicas, or raise `MAX_CONCURRENT_REQUESTS` for remote backends.
- **First boot killed (OOM)**: quantization briefly needs about 2x the fp32 model in RAM (~2.5 GB for the default, ~4.5 GB for Qwen3-Embedding-0.6B). Quantize once somewhere bigger and mount the cache, or point `MODEL_PATH` at a pre-quantized model with `ONNX_QUANTIZE=none`.
- **Slow in a container**: set `N_THREADS` to the CPU limit.
- **Very long inputs are slow**: attention cost grows with the square of the length, so a single 4k-8k-token input takes seconds on CPU. Chunk documents on the client (512-1024 tokens is typical for retrieval), or lower `MAX_SEQ_LEN`, which truncates.
- **Redis or MLflow unreachable**: requests keep working. Both fail open and log a warning.

---

# Explanation

## Architecture

The same image runs in one of two shapes, chosen by `EMBED_BACKEND`.

**Remote backend:** this service is a thin gateway (auth, cache, limits, `/v2` API) and the model runs on a separate server, on CPU or GPU.

<p align="center">
  <img src="assets/architecture-remote.png" alt="Remote backend architecture" width="820">
</p>

**In-process backend (default):** the model, EmbeddingGemma 2 by default, runs inside the service on CPU with ONNX Runtime.

<p align="center">
  <img src="assets/architecture-onnx-gemma2.png" alt="In-process ONNX architecture with EmbeddingGemma 2" width="820">
</p>

Request flow inside the service:

```
client ──> FastAPI ──> auth ──> validate ──> cache (queries only) ──hit──> response
                                                   │
                                                  miss
                                                   v
                                    limiter (MAX_CONCURRENT_REQUESTS)
                                                   │
                                     ┌─────────────┴─────────────┐
                                     v                           v
                              onnx backend                remote backend
                        onnxruntime, in-process     POST {REMOTE_BASE_URL}/embeddings
                                     └─────────────┬─────────────┘
                                                   v
                                normalize ─> dimensions ─> JSON (orjson)
```

The pipeline lives in `src/app/service.py`. Backends (`src/app/backends/`) only turn formatted text into raw vectors, so query templates, normalization, `dimensions`, caching and limits behave the same whichever backend runs the model.

## Why EmbeddingGemma 2, ONNX, and Which Quantization

**Model.** [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Google DeepMind, Apache 2.0) is multimodal (text, images, video, audio in one 768-d space). Its modality encoders are separate files, and this service loads only the 270M-parameter text model. Measured against the previous default on BEIR retrieval (NDCG@10, CPU, both weight-only int8):

| Model | SciFact | NFCorpus | Docs throughput (4 threads) | Query latency | RAM | Disk | Dim |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **EmbeddingGemma 2 (default)** | **0.848** | **0.372** | **1,685 tok/s** | **8.6 ms** | **2.5 GB** | **239 MB** | 768 |
| Qwen3-Embedding-0.6B | 0.698 | 0.367 | 603 tok/s | 22.6 ms | 4.3 GB | 610 MB | 1024 |

SciFact is a fact-checking task, which EmbeddingGemma was trained on, so expect a smaller gap on your own data; the point is that it is at least as good while being ~2.7x faster and less than half the size. Qwen3-Embedding remains a supported option.

**Quantization.** EmbeddingGemma 2 variants on SciFact (Apple M3 Pro, 4 threads):

| Variant | NDCG@10 | Docs throughput | Disk |
| --- | --- | --- | --- |
| ONNX fp32 | 0.851 | - | 1.08 GB |
| Hub `model_q4` | 0.843 | 965 tok/s | 175 MB |
| **ONNX weight-only int8 + int4 embeddings (default)** | **0.848** | **1,685 tok/s** | **239 MB** |

- The int8 exports published on the Hub use *dynamic activation* quantization. On Qwen3-Embedding it measurably damaged vectors (0.79-0.89 cosine vs the reference), and the result even changes with what else is in the batch. They are not used.
- Weight-only quantization (`MatMulNBits`) keeps activations in float, so results are deterministic and close to fp32. It runs once on first boot and only the result is cached.
- **Why ONNX over llama.cpp:** with Qwen3-Embedding-0.6B (the previous llama.cpp Q8_0 GGUF setup), ONNX weight-only int8 matched it (0.998 cosine) and was ~1.8x faster on batches (2.8 s vs 5.2 s for 32 texts) and on long inputs (2k tokens: 3.6 s vs 7.9 s).

## Request Handling and the Event Loop

- **One uvicorn worker.** onnxruntime already uses `N_THREADS` cores for a single call, so more processes would only multiply RAM and fight over cores. Scale with replicas.
- **Nothing CPU-heavy on the event loop.** JWT signature checks and JWKS fetches, tokenization, inference, base64 encoding and JSON serialization all run in worker threads. `/healthz` keeps answering in milliseconds while a large batch is being embedded.
- **Bounded concurrency.** A limiter (`MAX_CONCURRENT_REQUESTS`) queues bursts instead of oversubscribing cores; a request that waits longer than `QUEUE_TIMEOUT_SECONDS` gets `503` with `Retry-After`.
- **Fast JSON.** Vectors stay numpy float32 end to end and are serialized by orjson directly from the arrays.

## Design Decisions

- **OpenAI-compatible v2, deprecated v1.** Standard clients work unchanged. `input_type`/`instruction`/`title` are optional extensions that the OpenAI SDK passes via `extra_body`.
- **Vendor-neutral by default.** Auth defaults to `none`; JWT verification is an explicit choice, and no identity provider is special-cased in code.
- **Prompts applied by the service.** Clients set `input_type` (and optionally `instruction` or `title`) instead of formatting prompts themselves; `QUERY_TEMPLATE` and `DOCUMENT_TEMPLATE` make this work for any prompted model, in-process or remote.
- **Cache queries, not documents.** Queries repeat; documents are embedded once and live in the vector store. Query vectors are written to Redis after the response (write-behind), and the cache fails open.
- **Exact-match cache, not semantic.** Finding a "similar" cached query would need an embedding first, which is the work being saved, and would return a neighbour's vector. Queries get meaning-preserving cleanup before the key and the model (Unicode NFC, trim, collapse whitespace). Case is kept, because models are case-sensitive (`US` vs `us`, gene names, code).
- **Self-invalidating keys.** The key includes a fingerprint of everything that changes vectors (model repo/revision/file, quantization, pooling, upstream URL/model, prompt templates), so changing any of them never serves stale vectors. Old entries age out by TTL/LFU.
- **LFU eviction.** Query traffic is skewed: a few queries repeat constantly. `allkeys-lfu` keeps those even when a burst of one-off queries arrives; use `volatile-lfu` if the Redis instance is shared with other apps. 1 GB holds about 300k EmbeddingGemma 2 (768-d) or 230k Qwen3 (1024-d) query vectors, twice that with `CACHE_FLOAT16=true`.
- **No server-side chunking.** Chunking strategy is domain-specific, so callers own it.

## Security Posture

- **Secure defaults where it matters.** The container image runs with `APP_ENV=prod`: it won't start without auth unless you opt out explicitly, and it rejects insecure transport settings. Local `uvicorn` runs default to `dev` for convenience.
- **JWT verification.** Only asymmetric algorithms are accepted (`none` and HS* are refused), `exp` is required, and the issuer must be in the configured allowlist. Keys are never fetched from a URL inside a token. A token with an unknown key id triggers a JWKS refetch at most once per `AUTH_JWKS_MIN_REFRESH_SECONDS` per issuer, so forged tokens can't hammer your identity provider; real key rotation is still picked up.
- **No cross-origin browser access by default.** `ALLOWED_ORIGINS` is empty, and CORS never enables credentials (tokens travel in headers, not cookies).
- **Bounded work per request.** The body size is capped (`MAX_REQUEST_BYTES`, checked before parsing), as are the number of inputs, characters per input, total tokens per request (`MAX_TOKENS_PER_REQUEST`, checked before inference) and tokens per input (`MAX_SEQ_LEN`). Concurrency is bounded too: a request that waits longer than `QUEUE_TIMEOUT_SECONDS` gets `503`. `/readyz` is unauthenticated and triggers at most one upstream probe every 5 seconds.
- **Pinned model.** The default model (and Qwen3-Embedding-0.6B) is downloaded at a fixed, tested commit. ONNX and tokenizer files are data, not executable code.
- **Credentials stay put.** Caller tokens are forwarded only if you enable it (`REMOTE_FORWARD_AUTH`, MLflow), and never over plain http to a non-local host in prod. Upstream error bodies are logged, never returned to clients.
- **No request-body logging.** Logs record payload shape and the authenticated username, never input text or tokens.
- **Anonymous metrics only.** MLflow receives request shape (counts, tokens, cache hits, latency, model, backend), never usernames, tenants, claims or text.
- **Container hygiene.** Runs as a non-root user, has no compilers in the image, and keeps model files on a mountable volume.
- **Out of scope:** per-user rate limiting and TLS termination belong in your gateway or ingress.

> **Data handling notice:** input text is held in memory only for the duration of the request. When the cache is enabled, **query** vectors are stored in Redis under a SHA-256 hash of (model fingerprint, instruction, normalize flag, storage type, cleaned text), expiring after `CACHE_TTL_SECONDS`. Document vectors are never cached.

---

# Reference

## API Endpoints

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/v2/embeddings` | yes | OpenAI-compatible embeddings |
| `GET` | `/v2/models` | yes | OpenAI-compatible model list |
| `GET` | `/v2/models/{id}` | yes | One model |
| `POST` | `/v1/embed` | yes | **Deprecated** - use `/v2/embeddings` |
| `GET` | `/v1/model` | yes | **Deprecated** - use `/v2/models` |
| `GET` | `/healthz` | no | Liveness |
| `GET` | `/readyz` | no | Readiness (model loaded / remote reachable) |

## `POST /v2/embeddings`

| Field | Required | Description |
| --- | --- | --- |
| `model` | yes | Id from `GET /v2/models` (`MODEL_NAME`). Anything else returns `404 model_not_found`. |
| `input` | yes | String or list of strings. Token arrays are not supported. |
| `encoding_format` | no | `float` (default) or `base64`. |
| `dimensions` | no | Keep the first N components, re-normalized. Must be <= the model's dimension. |
| `user` | no | Accepted for compatibility; ignored. |
| `input_type` | no | Extension: `document` (default) or `query`. |
| `instruction` | no | Extension: query task instruction (max 2000 chars). |

Response: `{"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [...]}], "model": "...", "usage": {"prompt_tokens": N, "total_tokens": N}}`. Errors use the OpenAI shape `{"error": {"message", "type", "param", "code"}}`.

## Configuration

Every variable is optional. `.env.example` shows the common ones; this table lists them all.

| Variable | Default | Description |
| --- | --- | --- |
| `EMBED_BACKEND` | `onnx` | `onnx` (in-process) or `remote` (OpenAI-compatible server). |
| `MODEL_NAME` | derived | Model id reported to clients. |
| `DEFAULT_DIMENSIONS` | `0` (full size) | Vector size when a request sends no `dimensions` (Matryoshka truncation, re-normalized). Requests can override it. |
| `QUERY_TEMPLATE` | `task: {instruction} \| query: {text}` | Applied to `input_type=query`; `{instruction}` and `{text}` are filled in. |
| `DEFAULT_QUERY_INSTRUCTION` | `search result` | Instruction used when a query request doesn't send one. |
| `DOCUMENT_TEMPLATE` | `title: {title} \| text: {text}` | Applied to `input_type=document`; `{title}` (the request's `title`, or `none`) and `{text}` are filled in. Use `{text}` for models without prompts. |
| `MODEL_REPO` | `onnx-community/embeddinggemma-2-ONNX` | Hugging Face repo (onnx backend). |
| `MODEL_FILE` | `onnx/model.onnx` | ONNX file inside the repo or `MODEL_PATH`. |
| `MODEL_PATH` | empty | Local model dir instead of downloading. |
| `MODEL_REVISION` | tested commit (EmbeddingGemma 2, Qwen3-Embedding-0.6B) / `main` | Hugging Face commit or tag to download. |
| `ONNX_QUANTIZE` | `int8` | `none`, `int8` or `int4` weight-only quantization on first boot. |
| `ONNX_QUANTIZE_EMBEDDINGS` | `true` | Also quantize the token-embedding table to 4-bit. |
| `ONNX_CACHE_DIR` | `$HF_HOME/onnx-models` | Model cache (put it on a volume). |
| `ONNX_SOURCE_DIR` | system temp | Scratch dir for the fp32 source during quantization. |
| `N_THREADS` | `0` (all cores) | onnxruntime threads. |
| `MAX_SEQ_LEN` (alias `N_CTX`) | `8192` | Max tokens per input; longer inputs are truncated. |
| `BATCH_SIZE` | `16` | Texts per onnxruntime call. |
| `POOLING` | `mean` | `last`, `mean` or `cls`. Ignored for exports that output a pooled `sentence_embedding` (EmbeddingGemma 2). Qwen3: `last`. |
| `PADDING_SIDE` | `right` | Tokenizer padding side. Qwen3: `left`. |
| `REMOTE_BASE_URL` | empty | Required for `remote`, e.g. `http://llama:8080/v1`. |
| `REMOTE_API_KEY` | empty | Static bearer key for the remote server. |
| `REMOTE_MODEL` | `MODEL_NAME` | Model id sent upstream. |
| `REMOTE_TIMEOUT_SECONDS` | `60` | Per-call timeout. |
| `REMOTE_MAX_RETRIES` | `2` | Retries on connection errors / 408 / 429 / 5xx. |
| `REMOTE_VERIFY_TLS` | `true` | `true`, `false` or a CA bundle path. |
| `REMOTE_BATCH_SIZE` | `64` | Texts per upstream call. |
| `REMOTE_FORWARD_AUTH` | `false` | Forward the caller's token upstream. |
| `MAX_CONCURRENT_REQUESTS` | `1` | Concurrent inference calls. |
| `QUEUE_TIMEOUT_SECONDS` | `30` | Max wait for an inference slot before `503`. |
| `MAX_INPUTS_PER_REQUEST` | `256` | Max strings per request. |
| `MAX_CHARS_PER_INPUT` | `200000` | Max characters per string. |
| `MAX_TOKENS_PER_REQUEST` | `32768` | Max total tokens per request (onnx backend), e.g. 64 chunks of 512 tokens. Keeps one call to about 20 s on CPU so others do not hit `QUEUE_TIMEOUT_SECONDS`. |
| `MAX_REQUEST_BYTES` | `16000000` | Max HTTP body size; larger bodies get `413`. |
| `APP_ENV` | `dev` (`prod` in the image) | `prod` enforces auth and safe settings at startup. |
| `ALLOWED_ORIGINS` | `[]` | Browser origins allowed via CORS (JSON list). Empty = none. |
| `V1_SUNSET_DATE` | empty | `Sunset` header value for `/v1`. |
| `AUTH_PRESET` | `none` | `none` or `oidc` (JWTs from any JWKS-publishing issuer). |
| `AUTH_ALLOW_NONE` | `false` | Allow `AUTH_PRESET=none` under `APP_ENV=prod`. |
| `AUTH_HEADERS` | preset | Comma list of token headers; `Authorization` strips `Bearer `. |
| `AUTH_ISSUER` / `AUTH_JWKS_URL` | empty | Single issuer; JWKS discovered if empty. |
| `AUTH_ISSUERS` | empty | JSON list of `{issuer, jwks_url?, audience?}`. |
| `AUTH_AUDIENCE` | empty | Required `aud` (checked only when set). |
| `AUTH_ALGORITHMS` | `RS256` | Allowed asymmetric algorithms. |
| `AUTH_USERNAME_CLAIM` | preset | Claim(s) used as username (comma list, first present wins). |
| `AUTH_TENANT_CLAIM` | preset | Claim recorded as tenant; mismatches return `403`. |
| `AUTH_REQUIRED_CLAIMS` | empty | JSON map claim -> value or any-of list. |
| `AUTH_JWKS_CACHE_SECONDS` | `3600` | JWKS cache lifetime. |
| `AUTH_JWKS_MIN_REFRESH_SECONDS` | `60` | Min interval between JWKS refetches for unknown key ids. |
| `CACHE_ENABLED` | `true` | Redis query cache (fail-open). |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis URL. |
| `REDIS_TIMEOUT_SECONDS` | `0.5` | Redis timeout. |
| `CACHE_TTL_SECONDS` | `2592000` | Cached vector TTL. |
| `CACHE_KEY_PREFIX` | `emb:v2:` | Key prefix. Model/template changes invalidate automatically; bump only to force a flush. |
| `CACHE_FLOAT16` | `false` | Store cached vectors as float16 (half the memory, cosine ~0.9999). |
| `REDIS_MAXMEMORY` / `REDIS_MAXMEMORY_POLICY` | empty / `allkeys-lfu` | Pushed to Redis at startup (best effort; managed Redis may ignore it). |
| `MLFLOW_ENABLED` | `false` | Anonymous per-request metrics. |
| `MLFLOW_TRACKING_URI` | empty | MLflow URL. |
| `MLFLOW_EXPERIMENT` | `embed-service` | Experiment name. |
| `MLFLOW_TOKEN_HEADER` | `Authorization` | Header carrying the token to MLflow. |
| `MLFLOW_TOKEN` | empty | Static MLflow token; empty reuses the caller's token. |
| `UVICORN_HOST` / `UVICORN_PORT` / `UVICORN_WORKERS` | `0.0.0.0` / `8000` / `1` | Server binding (image defaults). |

Every variable has a default, so the service starts with none set. Some become required once you choose a mode: `AUTH_PRESET=oidc` needs an issuer, `EMBED_BACKEND=remote` needs `REMOTE_BASE_URL`, and `APP_ENV=prod` needs auth (or `AUTH_ALLOW_NONE=true`). Missing ones stop startup with a message naming them.

## OpenAPI Schema

The OpenAPI 3.1 spec is in [`openapi.json`](openapi.json). The running app serves it at `GET /openapi.json`, with Swagger UI at `GET /docs`.
