from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from anyio.to_thread import run_sync
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .auth import init_auth
from .cache import get_cache
from .embedder import get_embedder, init_embedder
from .metrics import get_metrics
from .routes import v1, v2
from .security import BodySizeLimitMiddleware, check_startup_config
from .settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting (APP_ENV=%s, backend=%s)", settings.app_env, settings.embed_backend)
    try:
        check_startup_config(settings)
        # OIDC discovery is blocking network I/O; keep it off the event loop.
        await run_sync(init_auth)
    except Exception as exc:
        logger.error("Configuration error: %s", exc)
        raise SystemExit(f"Refusing to start: {exc}") from exc

    logger.info("Initialising embedder (backend=%s) ...", settings.embed_backend)
    try:
        embedder = init_embedder()
        await embedder.start()
    except Exception as exc:
        logger.error("Failed to initialise embedder: %s", exc)
        raise SystemExit(
            f"Embedder failed to initialise: {exc}. Check EMBED_BACKEND and the "
            "MODEL_* / REMOTE_* settings."
        ) from exc
    if settings.default_dimensions and embedder.dim and settings.default_dimensions > embedder.dim:
        raise SystemExit(
            f"Refusing to start: DEFAULT_DIMENSIONS={settings.default_dimensions} is larger "
            f"than the model's {embedder.dim} dimensions."
        )
    # Cache and metrics are optional and fail-open.
    await get_cache().connect()
    get_metrics().announce()
    logger.info(
        "Embedder ready (model=%s, dim=%s, default output dim=%s).",
        embedder.model_name,
        embedder.dim,
        embedder.output_dim,
    )
    yield
    await get_cache().close()
    await embedder.close()


app = FastAPI(
    title="Embed Service",
    version="0.3.0",
    description=(
        "Self-hosted text embedding service. `/v2` is OpenAI-compatible: point any "
        "OpenAI client at `base_url=https://<host>/v2`. The model runs in-process "
        "with onnxruntime (EMBED_BACKEND=onnx) or on any OpenAI-compatible server "
        "(EMBED_BACKEND=remote). Auth is configured via AUTH_PRESET (none | oidc). "
        "`/v1` is deprecated."
    ),
    lifespan=lifespan,
)

# CORS only matters for browsers calling the API directly from another origin.
# Tokens travel in headers (never cookies), so credentials mode is not needed.
if settings.allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
# Added last so it runs first: oversized bodies are rejected before parsing.
app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)

app.include_router(v2.router)
app.include_router(v1.router)


# ---- OpenAI-style errors for /v2 ---------------------------------------------

_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
    503: "server_error",
}


def _openai_error(
    status_code: int,
    message: str,
    param: str | None = None,
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content={
            "error": {
                "message": message,
                "type": _ERROR_TYPES.get(status_code, "server_error" if status_code >= 500 else "invalid_request_error"),
                "param": param,
                "code": code,
            }
        },
    )


def _is_v2(request: Request) -> bool:
    return request.url.path.startswith("/v2/")


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException):
    if not _is_v2(request):
        return await http_exception_handler(request, exc)
    code = "model_not_found" if exc.status_code == 404 and "model" in str(exc.detail) else None
    return _openai_error(exc.status_code, str(exc.detail), code=code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    if not _is_v2(request):
        return await request_validation_exception_handler(request, exc)
    first = exc.errors()[0] if exc.errors() else {}
    loc = [str(p) for p in first.get("loc", []) if p != "body"]
    message = str(first.get("msg", "Invalid request.")).removeprefix("Value error, ")
    return _openai_error(400, message, param=".".join(loc) or None)


# ---- health -------------------------------------------------------------------


@app.get("/healthz", tags=["health"])
async def health_check() -> dict[str, str]:
    """Liveness: the process is up."""
    return {"status": "ok"}


@app.get("/readyz", tags=["health"])
async def ready_check() -> JSONResponse:
    """Readiness: the model is loaded / the remote backend answers."""
    try:
        ok = await get_embedder().backend.ready()
    except Exception:
        ok = False
    return JSONResponse(
        status_code=200 if ok else 503, content={"status": "ready" if ok else "not_ready"}
    )
