from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, read from environment variables (or `.env`).

    Nothing provider- or deployment-specific is a default: the same image runs
    anywhere and each deployment picks its backend, auth and limits via env.
    """

    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    # --- Backend ---
    # onnx   = run the model in-process on CPU with onnxruntime.
    # remote = forward to any OpenAI-compatible /embeddings endpoint
    #          (llama.cpp llama-server, vLLM, TEI, a hosted API, ...).
    embed_backend: Literal["onnx", "remote"] = "onnx"
    # Model id reported by /v2/models and in responses. Empty = derived from the
    # backend (MODEL_REPO for onnx, REMOTE_MODEL for remote).
    model_name: str = ""
    # Vector size returned when a request doesn't send `dimensions` (Matryoshka
    # truncation + re-normalize). 0 = the model's full size. Requests can still
    # ask for any size up to the model's. EmbeddingGemma 2 is trained for
    # 768/512/256/128. Must match the size your vector index expects.
    default_dimensions: int = Field(default=0, ge=0)

    # --- Prompt formatting (defaults: EmbeddingGemma 2) ---
    # Applied to input_type=query. {instruction} and {text} are filled in.
    # Qwen3-Embedding: "Instruct: {instruction}\nQuery: {text}". No prompts: "{text}".
    query_template: str = "task: {instruction} | query: {text}"
    # Used when a request sends no instruction. EmbeddingGemma 2 tasks include
    # "search result", "question answering", "fact checking", "code retrieval".
    default_query_instruction: str = "search result"
    # Applied to input_type=document. {title} (the request's `title`, or "none"
    # when none is sent) and {text} are filled in. A template without {title}
    # ignores titles. Qwen3-Embedding / no prompts: "{text}".
    document_template: str = "title: {title} | text: {text}"

    # --- ONNX backend ---
    model_repo: str = "onnx-community/embeddinggemma-2-ONNX"
    # fp32 export; quantized on first boot when ONNX_QUANTIZE=int8 (see README).
    model_file: str = "onnx/model.onnx"
    # Local directory (containing tokenizer.json + config.json + the .onnx file)
    # to use instead of downloading MODEL_REPO. MODEL_FILE is relative to it.
    model_path: str | None = None
    # Hugging Face commit/tag to download. Empty = the commit this release was
    # tested with for the default MODEL_REPO, or "main" for any other repo.
    model_revision: str = ""
    # none = run MODEL_FILE as-is. int8/int4 = weight-only quantize it once on
    # first boot and cache the result next to the HF cache.
    onnx_quantize: Literal["none", "int8", "int4"] = "int8"
    # Also quantize the token-embedding table to 4-bit (~40% smaller file,
    # ~0.001 cosine). Set false for the last bit of fidelity.
    onnx_quantize_embeddings: bool = True
    # Scratch dir for the fp32 source while quantizing (deleted afterwards).
    # Empty = system temp dir. Needs ~1.2 GB free for the default model.
    onnx_source_dir: str = ""
    # Where quantized models are cached. Empty = $HF_HOME/onnx-quantized.
    onnx_cache_dir: str = ""
    # onnxruntime intra-op threads. 0 = onnxruntime default (all visible cores).
    # In containers set it to the CPU limit.
    n_threads: int = 0
    max_seq_len: int = Field(
        default=8192, validation_alias=AliasChoices("MAX_SEQ_LEN", "N_CTX")
    )
    # Texts per onnxruntime run. Inputs are length-sorted before batching.
    batch_size: int = 16
    # Ignored when the export already outputs a pooled sentence embedding
    # (EmbeddingGemma 2). Qwen3-Embedding: POOLING=last, PADDING_SIDE=left.
    pooling: Literal["last", "mean", "cls"] = "mean"
    padding_side: Literal["left", "right"] = "right"

    # --- Remote backend (OpenAI-compatible) ---
    # Base URL that serves POST {base}/embeddings, e.g. http://llama:8080/v1
    remote_base_url: str = ""
    remote_api_key: str = ""
    # Model id sent upstream. Empty = MODEL_NAME.
    remote_model: str = ""
    remote_timeout_seconds: float = 60.0
    remote_max_retries: int = 2
    # true / false / path to a CA bundle.
    remote_verify_tls: str = "true"
    remote_batch_size: int = 64
    # Forward the caller's access token upstream as Authorization: Bearer.
    remote_forward_auth: bool = False

    # --- Request management ---
    # Concurrent inference calls. onnxruntime already uses all N_THREADS per
    # call, so 1 is right for onnx; raise it for remote backends.
    max_concurrent_requests: int = 1
    # Max time a request waits for an inference slot before 503.
    queue_timeout_seconds: float = 30.0
    max_inputs_per_request: int = 256
    max_chars_per_input: int = 200_000
    # Total tokens per request (onnx backend; counted after MAX_SEQ_LEN truncation).
    max_tokens_per_request: int = 32_768
    # Max HTTP request body size in bytes (checked before the body is parsed).
    max_request_bytes: int = 16_000_000

    # --- Server ---
    # dev  = permissive local defaults.
    # prod = refuses to start without auth (unless AUTH_ALLOW_NONE=true) and
    #        turns risky settings into startup errors instead of warnings.
    app_env: Literal["dev", "prod"] = "dev"
    # Browser origins allowed to call the API directly (CORS), as a JSON list,
    # e.g. ["https://app.example.org"]. Empty = no cross-origin browser access.
    # Server-side clients (SDKs, backends, curl) never need this.
    allowed_origins: list[str] = []
    # Advertised in the Sunset header of deprecated /v1 routes (HTTP-date or empty).
    v1_sunset_date: str = ""

    # --- Auth ---
    # none = no auth (local dev / behind a trusted gateway).
    # oidc = verify JWTs from any issuer that publishes a JWKS: OIDC providers
    #        (Keycloak, Auth0, Okta, Entra, Google, ...) or any other JWT issuer
    #        (set AUTH_JWKS_URL when it has no OIDC discovery document).
    auth_preset: Literal["none", "oidc"] = "none"
    # Required to run AUTH_PRESET=none with APP_ENV=prod (e.g. behind an
    # authenticating gateway). Makes "no auth in production" a deliberate choice.
    auth_allow_none: bool = False
    # Comma-separated headers to read the token from, first present wins.
    # "Authorization" has its "Bearer " prefix stripped. Empty = preset default.
    auth_headers: str = ""
    auth_issuer: str = ""
    auth_jwks_url: str = ""
    # JSON list of {"issuer", "jwks_url"?, "audience"?} for several issuers/tenants.
    auth_issuers: str = ""
    auth_audience: str = ""
    auth_algorithms: str = "RS256"
    # Empty = preset default.
    auth_username_claim: str = ""
    auth_tenant_claim: str = ""
    # JSON map claim -> value or [values] (any of).
    auth_required_claims: str = ""
    auth_jwks_cache_seconds: int = 3600
    # Tokens with an unknown key id trigger a JWKS refetch at most this often
    # per issuer (stops forged tokens from hammering the identity provider).
    auth_jwks_min_refresh_seconds: int = 60
    auth_discovery_timeout_seconds: float = 10.0

    # --- Cache (Redis, optional & fail-open) ---
    cache_enabled: bool = True
    redis_url: str = "redis://localhost:6379/0"
    redis_timeout_seconds: float = 0.5
    cache_ttl_seconds: int = 2_592_000
    cache_key_prefix: str = "emb:v2:"
    redis_maxmemory: str | None = None
    # LFU keeps frequently repeated queries; a burst of one-off queries can't flush them.
    redis_maxmemory_policy: str | None = "allkeys-lfu"
    # Store cached vectors as float16: half the memory, cosine ~0.9999 to float32.
    cache_float16: bool = False

    # --- Metrics (MLflow, optional & fail-open) ---
    mlflow_enabled: bool = False
    mlflow_tracking_uri: str = ""
    mlflow_experiment: str = "embed-service"
    mlflow_timeout_seconds: float = 2.0
    # Header used to authenticate to MLflow. "Authorization" sends "Bearer <token>".
    mlflow_token_header: str = "Authorization"
    # Static token for MLflow. Empty = reuse the caller's validated access token.
    mlflow_token: str = ""


settings = Settings()
