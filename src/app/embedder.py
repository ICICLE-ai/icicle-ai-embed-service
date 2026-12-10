"""Backend-agnostic embedding facade.

Owns everything that must behave the same whatever runs the model: query
instruction formatting, the inference concurrency limit / queue timeout,
L2 normalization and `dimensions` (Matryoshka) truncation.
"""

from __future__ import annotations

import hashlib
import logging
import unicodedata

import anyio
import numpy as np
from fastapi import HTTPException, status

from .backends import EmbeddingBackend, build_backend
from .settings import settings

logger = logging.getLogger(__name__)

# Prompted models wrap queries with a task prompt (QUERY_TEMPLATE) and documents
# with a document prompt (DOCUMENT_TEMPLATE). Defaults are EmbeddingGemma 2's.
DEFAULT_QUERY_INSTRUCTION = settings.default_query_instruction


def clean_query_text(text: str) -> str:
    """Meaning-preserving cleanup for queries: Unicode NFC, trim, collapse whitespace.

    Case is kept on purpose (models are case-sensitive: "US" vs "us", gene names,
    code). Applied before both the cache key and the model, so a cache hit returns
    exactly the vector the model would produce.
    """
    return " ".join(unicodedata.normalize("NFC", text).split())


def _format_query(text: str, instruction: str | None) -> str:
    return settings.query_template.format(
        instruction=instruction or DEFAULT_QUERY_INSTRUCTION, text=text
    )


def _format_document(text: str) -> str:
    return settings.document_template.format(text=text)


def _prepare(texts: list[str], is_query: bool, instruction: str | None) -> list[str]:
    if is_query:
        return [_format_query(t, instruction) for t in texts]
    return [_format_document(t) for t in texts]


def _l2_normalize(vectors: np.ndarray | list[float]) -> np.ndarray:
    """L2-normalize a vector or each row of a matrix. Zero rows are left as-is."""
    arr = np.asarray(vectors)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _truncate(vectors: np.ndarray, dimensions: int | None, normalize: bool) -> np.ndarray:
    """Keep the first `dimensions` components (Matryoshka), re-normalizing if asked."""
    if dimensions is None or dimensions >= vectors.shape[1]:
        return vectors
    out = vectors[:, :dimensions]
    return _l2_normalize(out).astype(np.float32) if normalize else out


class Embedder:
    def __init__(self, backend: EmbeddingBackend) -> None:
        self.backend = backend
        self._limiter = anyio.CapacityLimiter(max(1, settings.max_concurrent_requests))

    @property
    def model_name(self) -> str:
        return self.backend.model_name

    @property
    def dim(self) -> int | None:
        return self.backend.dim

    @property
    def fingerprint(self) -> str:
        """Short hash of everything that changes query vectors (backend + templates).

        Part of the cache key, so changing the model, quantization, revision,
        upstream server or query template never serves stale cached vectors.
        """
        raw = "\x1f".join(
            (
                self.backend.fingerprint,
                settings.query_template,
                DEFAULT_QUERY_INSTRUCTION,
                settings.document_template,
            )
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def resolve_dimensions(self, requested: int | None) -> int | None:
        """Vector size to return: the request's `dimensions`, else DEFAULT_DIMENSIONS.

        None means the model's full size. Raises 400 for a request larger than
        the model, and 500 if DEFAULT_DIMENSIONS is (mis)configured larger.
        """
        dim = self.dim
        if requested is not None:
            if dim and requested > dim:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"dimensions must be <= {dim} for this model.",
                )
            return requested
        default = settings.default_dimensions or None
        if default and dim and default > dim:
            logger.error("DEFAULT_DIMENSIONS=%d exceeds the model's %d dimensions.", default, dim)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Server misconfigured: DEFAULT_DIMENSIONS exceeds the model's size.",
            )
        return default

    @property
    def output_dim(self) -> int | None:
        """Vector size returned by default (DEFAULT_DIMENSIONS or the full size)."""
        default = settings.default_dimensions
        if default and (not self.dim or default <= self.dim):
            return default
        return self.dim

    async def start(self) -> None:
        await self.backend.start()

    async def close(self) -> None:
        await self.backend.close()

    async def embed(
        self,
        texts: list[str],
        is_query: bool,
        instruction: str | None,
        normalize: bool,
        token: str | None = None,
    ) -> tuple[np.ndarray, int]:
        """Return (float32 vectors (n, dim), prompt_tokens) for `texts`."""
        prepared = _prepare(texts, is_query, instruction)
        try:
            with anyio.fail_after(settings.queue_timeout_seconds):
                await self._limiter.acquire()
        except TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server is busy; retry shortly.",
                headers={"Retry-After": "5"},
            ) from exc
        try:
            result = await self.backend.embed(prepared, token)
        finally:
            self._limiter.release()
        vectors = result.vectors.astype(np.float32, copy=False)
        if normalize:
            vectors = _l2_normalize(vectors).astype(np.float32, copy=False)
        return vectors, result.prompt_tokens

    async def count_tokens(self, texts: list[str], is_query: bool, instruction: str | None) -> int | None:
        prepared = _prepare(texts, is_query, instruction)
        return await self.backend.count_tokens(prepared)


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    if _embedder is None:
        raise RuntimeError("Embedder not initialised. Lifespan did not run.")
    return _embedder


def init_embedder() -> Embedder:
    """Build the embedder for EMBED_BACKEND. Call `await embedder.start()` after."""
    global _embedder
    if _embedder is None:
        _embedder = Embedder(build_backend(settings))
    return _embedder


def set_embedder(embedder: Embedder | None) -> None:
    """Swap the global embedder (tests)."""
    global _embedder
    _embedder = embedder
