"""Embed pipeline shared by every API version: cache -> backend -> metrics."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from fastapi import BackgroundTasks

from .auth import UserContext
from .cache import get_cache
from .embedder import Embedder, clean_query_text
from .metrics import get_metrics

logger = logging.getLogger(__name__)


@dataclass
class EmbedOutcome:
    vectors: np.ndarray  # (n, dim) float32, full model dimension
    prompt_tokens: int
    cache_hits: int
    cache_misses: int


async def embed_texts(
    embedder: Embedder,
    texts: list[str],
    *,
    input_type: str,
    instruction: str | None,
    normalize: bool,
    user: UserContext,
    background_tasks: BackgroundTasks,
    api_version: str,
    titles: list[str | None] | None = None,
) -> EmbedOutcome:
    """Embed `texts`, serving query vectors from Redis when possible.

    Only queries are cached: documents are embedded once and live in a vector
    store, so caching them mostly wastes memory. The backend runs only on cache
    misses, and the cache is filled asynchronously (write-behind) after the
    response is sent.

    `titles` (one per text) fill DOCUMENT_TEMPLATE's {title} slot; queries ignore them.
    """
    is_query = input_type == "query"
    if is_query:
        # Same cleanup with or without the cache, so vectors never depend on it.
        texts = [clean_query_text(t) for t in texts]
        titles = None
    total_chars = sum(len(t) for t in texts)
    # Log shape, never the text itself.
    logger.info(
        "Embedding %d text(s) for user '%s' (api=%s, type=%s, normalize=%s, total_chars=%d)",
        len(texts),
        user.username,
        api_version,
        input_type,
        normalize,
        total_chars,
    )

    started = time.perf_counter()
    cache = get_cache()
    use_cache = is_query and cache.available

    if not use_cache:
        vectors, tokens = await embedder.embed(
            texts, is_query, instruction, normalize, user.token, titles
        )
        outcome = EmbedOutcome(vectors, tokens, cache_hits=0, cache_misses=len(texts))
    else:
        keys = [
            cache.make_key(embedder.fingerprint, "query", instruction, normalize, t)
            for t in texts
        ]
        cached = await cache.get_many(keys)
        miss_idx = [i for i, v in enumerate(cached) if v is None]
        hit_idx = [i for i, v in enumerate(cached) if v is not None]

        tokens = 0
        computed: np.ndarray | None = None
        if miss_idx:
            computed, tokens = await embedder.embed(
                [texts[i] for i in miss_idx], is_query, instruction, normalize, user.token
            )
            to_store = {keys[i]: computed[j] for j, i in enumerate(miss_idx)}
            # Write-behind: never blocks the response, never breaks it if Redis is down.
            background_tasks.add_task(cache.set_many, to_store)

        dim = computed.shape[1] if computed is not None else cached[hit_idx[0]].shape[0]  # type: ignore[union-attr]
        vectors = np.empty((len(texts), dim), dtype=np.float32)
        for i in hit_idx:
            vectors[i] = cached[i]
        if computed is not None:
            vectors[miss_idx] = computed

        # Usage should reflect every input, not just misses, when we can count.
        if hit_idx:
            hit_tokens = await embedder.count_tokens(
                [texts[i] for i in hit_idx], is_query, instruction
            )
            tokens += hit_tokens or 0

        logger.info(
            "Cache: %d/%d query hit(s); embedded %d miss(es) for user '%s'",
            len(hit_idx),
            len(texts),
            len(miss_idx),
            user.username,
        )
        outcome = EmbedOutcome(vectors, tokens, len(hit_idx), len(miss_idx))

    latency_ms = (time.perf_counter() - started) * 1000.0

    # Anonymous metrics only (no username/tenant/text). Runs after the response
    # is sent and is fully fail-open.
    metrics = get_metrics()
    if metrics.enabled:
        background_tasks.add_task(
            metrics.log_embed,
            user.token,
            {
                "n_texts": float(len(texts)),
                "total_chars": float(total_chars),
                "prompt_tokens": float(outcome.prompt_tokens),
                "cache_hits": float(outcome.cache_hits),
                "cache_misses": float(outcome.cache_misses),
                "latency_ms": latency_ms,
            },
            {
                "model": embedder.model_name,
                "backend": embedder.backend.name,
                "api_version": api_version,
                "input_type": input_type,
                "normalized": str(normalize),
            },
        )
    return outcome
