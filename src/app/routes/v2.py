"""OpenAI-compatible API. Point any OpenAI client at base_url=https://<host>/v2."""

from __future__ import annotations

import base64
import time

import numpy as np
from anyio.to_thread import run_sync
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from fastapi.responses import Response

from ..auth import UserContext, get_current_user
from ..embedder import Embedder, _truncate, get_embedder
from ..schemas import (
    EmbeddingsRequest,
    EmbeddingsResponse,
    ErrorResponse,
    ModelList,
    ModelObject,
)
from ..service import embed_texts
from . import json_response

router = APIRouter(prefix="/v2", tags=["v2 (OpenAI-compatible)"])

_STARTED = int(time.time())
_ERRORS: dict[int | str, dict] = {
    code: {"model": ErrorResponse} for code in (400, 401, 403, 404, 503)
}


def _model_object(embedder: Embedder) -> dict:
    return ModelObject(id=embedder.model_name, created=_STARTED, owned_by="system").model_dump()


def _encode(vectors: np.ndarray, fmt: str) -> list:
    if fmt == "base64":
        return [base64.b64encode(row.astype("<f4").tobytes()).decode("ascii") for row in vectors]
    return list(vectors)


@router.get("/models", response_model=ModelList, responses=_ERRORS)
async def list_models(
    embedder: Embedder = Depends(get_embedder),
    _user: UserContext = Depends(get_current_user),
) -> Response:
    return await json_response({"object": "list", "data": [_model_object(embedder)]})


@router.get("/models/{model_id:path}", response_model=ModelObject, responses=_ERRORS)
async def get_model(
    model_id: str,
    embedder: Embedder = Depends(get_embedder),
    _user: UserContext = Depends(get_current_user),
) -> Response:
    if model_id != embedder.model_name:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"The model '{model_id}' does not exist.",
        )
    return await json_response(_model_object(embedder))


@router.post("/embeddings", response_model=EmbeddingsResponse, responses=_ERRORS)
async def create_embeddings(
    payload: EmbeddingsRequest,
    background_tasks: BackgroundTasks,
    embedder: Embedder = Depends(get_embedder),
    user: UserContext = Depends(get_current_user),
) -> Response:
    if payload.model != embedder.model_name:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"The model '{payload.model}' does not exist. "
                f"This server serves '{embedder.model_name}'."
            ),
        )
    dimensions = embedder.resolve_dimensions(payload.dimensions)

    texts = [payload.input] if isinstance(payload.input, str) else payload.input
    outcome = await embed_texts(
        embedder,
        texts,
        input_type=payload.input_type,
        instruction=payload.instruction,
        normalize=True,  # OpenAI embeddings are unit-length
        user=user,
        background_tasks=background_tasks,
        api_version="v2",
        titles=payload.titles(),
    )
    vectors = np.ascontiguousarray(_truncate(outcome.vectors, dimensions, True))
    encoded = await run_sync(_encode, vectors, payload.encoding_format)
    return await json_response(
        {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": e}
                for i, e in enumerate(encoded)
            ],
            "model": embedder.model_name,
            "usage": {
                "prompt_tokens": outcome.prompt_tokens,
                "total_tokens": outcome.prompt_tokens,
            },
        }
    )
