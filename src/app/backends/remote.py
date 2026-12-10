"""Remote backend: forwards to any OpenAI-compatible POST {base}/embeddings.

Examples: llama.cpp `llama-server --embeddings --pooling last`, vLLM, Hugging Face
TEI, or a hosted API. The service in front keeps auth, caching, query
instructions, normalization and request limits; the remote only runs the model.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
import numpy as np
from fastapi import HTTPException, status

from ..settings import Settings
from .base import BackendResult, EmbeddingBackend

logger = logging.getLogger(__name__)

_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_PROBE_INTERVAL_SECONDS = 5.0


def _verify(value: str) -> bool | str:
    v = value.strip().lower()
    if v in ("true", "1", "yes", ""):
        return True
    if v in ("false", "0", "no"):
        return False
    return value  # path to a CA bundle


class RemoteBackend(EmbeddingBackend):
    name = "remote"

    def __init__(self, s: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not s.remote_base_url:
            raise ValueError("EMBED_BACKEND=remote needs REMOTE_BASE_URL.")
        self._s = s
        self._model = s.remote_model or s.model_name
        self._dim: int | None = None
        # False after an upstream failure until a call succeeds again (readiness).
        self._healthy = False
        self._last_probe = 0.0
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def model_name(self) -> str:
        return self._s.model_name or self._s.remote_model or "remote"

    @property
    def fingerprint(self) -> str:
        return f"remote|{self._s.remote_base_url.rstrip('/')}|{self._model or ''}"

    @property
    def dim(self) -> int | None:
        return self._dim

    async def start(self) -> None:
        headers = {"Content-Type": "application/json"}
        if self._s.remote_api_key:
            headers["Authorization"] = f"Bearer {self._s.remote_api_key}"
        limit = max(1, self._s.max_concurrent_requests)
        self._client = httpx.AsyncClient(
            base_url=self._s.remote_base_url.rstrip("/"),
            headers=headers,
            timeout=self._s.remote_timeout_seconds,
            verify=_verify(self._s.remote_verify_tls),
            limits=httpx.Limits(max_connections=limit, max_keepalive_connections=limit),
            transport=self._transport,
        )
        # Pods may start in any order: a down remote is a warning, not a crash.
        try:
            await self.embed(["dimension probe"])
            logger.info(
                "Remote backend ready: %s (model=%s, dim=%s)",
                self._s.remote_base_url,
                self._model or "(server default)",
                self._dim,
            )
        except Exception as exc:
            logger.warning(
                "Remote backend %s not reachable yet (%s); will retry on first request.",
                self._s.remote_base_url,
                getattr(exc, "detail", exc),
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def ready(self) -> bool:
        if self._healthy:
            return True
        # /readyz is unauthenticated: never let it drive more than one upstream
        # probe every few seconds.
        now = time.monotonic()
        if now - self._last_probe < _PROBE_INTERVAL_SECONDS:
            return False
        self._last_probe = now
        try:
            await self.embed(["dimension probe"])
        except Exception:
            return False
        return self._healthy

    async def embed(self, texts: list[str], token: str | None = None) -> BackendResult:
        bs = max(1, self._s.remote_batch_size)
        parts: list[np.ndarray] = []
        tokens = 0
        try:
            for start in range(0, len(texts), bs):
                vecs, used = await self._post(texts[start : start + bs], token)
                parts.append(vecs)
                tokens += used
        except HTTPException:
            self._healthy = False
            raise
        self._healthy = True
        vectors = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        if self._dim is None:
            self._dim = int(vectors.shape[1])
        return BackendResult(vectors=vectors, prompt_tokens=tokens)

    async def _post(self, chunk: list[str], token: str | None) -> tuple[np.ndarray, int]:
        assert self._client is not None, "RemoteBackend.start() was not called"
        body: dict[str, Any] = {"input": chunk, "encoding_format": "float"}
        if self._model:
            body["model"] = self._model
        headers = {}
        if self._s.remote_forward_auth and token:
            headers["Authorization"] = f"Bearer {token}"

        attempts = max(0, self._s.remote_max_retries) + 1
        last_error = ""
        for attempt in range(attempts):
            try:
                resp = await self._client.post("/embeddings", json=body, headers=headers)
            except httpx.TimeoutException as exc:
                last_error = f"timeout: {exc}"
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.5 * 2**attempt)
                    continue
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Upstream embedding server timed out.",
                ) from exc
            except httpx.TransportError as exc:
                last_error = f"connection error: {exc}"
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.5 * 2**attempt)
                    continue
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Upstream embedding server is unreachable.",
                ) from exc

            if resp.status_code in _RETRY_STATUS and attempt + 1 < attempts:
                last_error = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 0.5 * 2**attempt
                await asyncio.sleep(min(delay, 10.0))
                continue
            if resp.status_code >= 400:
                logger.warning("Upstream returned %s: %s", resp.status_code, resp.text[:500])
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Upstream embedding server returned HTTP {resp.status_code}.",
                )
            return self._parse(resp.json(), len(chunk))

        raise HTTPException(  # pragma: no cover - loop always returns or raises
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream embedding server failed: {last_error}",
        )

    @staticmethod
    def _parse(payload: dict[str, Any], expected: int) -> tuple[np.ndarray, int]:
        try:
            data = sorted(payload["data"], key=lambda d: d.get("index", 0))
            vectors = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream embedding server returned an unexpected response.",
            ) from exc
        if vectors.ndim != 2 or vectors.shape[0] != expected:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream embedding server returned the wrong number of vectors.",
            )
        usage = payload.get("usage") or {}
        return vectors, int(usage.get("prompt_tokens") or 0)
