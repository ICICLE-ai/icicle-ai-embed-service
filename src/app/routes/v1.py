"""Deprecated v1 API, kept for existing clients. Use /v2 (OpenAI-compatible)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, BackgroundTasks, Depends
from fastapi.responses import Response

from ..auth import UserContext, get_current_user
from ..embedder import Embedder, _truncate, get_embedder
from ..schemas import EmbedRequest, EmbedResponse, ModelInfoResponse
from ..service import embed_texts
from ..settings import settings
from . import json_response

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["v1 (deprecated)"], deprecated=True)

_warned = False


def _deprecation_headers(successor: str) -> dict[str, str]:
    global _warned
    if not _warned:
        logger.warning("Deprecated /v1 API in use; clients should move to /v2.")
        _warned = True
    headers = {
        "Deprecation": "true",
        "Link": f'<{successor}>; rel="successor-version"',
    }
    if settings.v1_sunset_date:
        headers["Sunset"] = settings.v1_sunset_date
    return headers


@router.get("/model", response_model=ModelInfoResponse)
async def model_info(
    embedder: Embedder = Depends(get_embedder),
    _user: UserContext = Depends(get_current_user),
) -> Response:
    return await json_response(
        {"model": embedder.model_name, "dim": embedder.output_dim or 0, "n_ctx": settings.max_seq_len},
        headers=_deprecation_headers("/v2/models"),
    )


@router.post("/embed", response_model=EmbedResponse)
async def embed(
    payload: EmbedRequest,
    background_tasks: BackgroundTasks,
    embedder: Embedder = Depends(get_embedder),
    user: UserContext = Depends(get_current_user),
) -> Response:
    texts = [payload.input] if isinstance(payload.input, str) else payload.input
    outcome = await embed_texts(
        embedder,
        texts,
        input_type=payload.input_type,
        instruction=payload.instruction,
        normalize=payload.normalize,
        user=user,
        background_tasks=background_tasks,
        api_version="v1",
        titles=payload.titles(),
    )
    # v1 has no per-request size; DEFAULT_DIMENSIONS applies so v1 and v2 match.
    vectors = _truncate(outcome.vectors, embedder.resolve_dimensions(None), payload.normalize)
    return await json_response(
        {
            "model": embedder.model_name,
            "dim": int(vectors.shape[1]),
            "input_type": payload.input_type,
            "normalized": payload.normalize,
            "data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)],
        },
        headers=_deprecation_headers("/v2/embeddings"),
    )
