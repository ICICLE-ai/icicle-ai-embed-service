from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .settings import settings


def validate_texts(v: Any) -> str | list[str]:
    """Shared input validation for v1 and v2 (DOS guards + non-empty)."""
    max_chars = settings.max_chars_per_input
    max_items = settings.max_inputs_per_request

    if isinstance(v, str):
        if not v.strip():
            raise ValueError("input must be a non-empty string.")
        if len(v) > max_chars:
            raise ValueError(
                f"input exceeds max_chars_per_input ({max_chars}). Got {len(v)} chars."
            )
        return v

    if not isinstance(v, list):
        raise ValueError("input must be a string or a list of strings.")
    if not v:
        raise ValueError("input list must contain at least one item.")
    if len(v) > max_items:
        raise ValueError(
            f"input list exceeds max_inputs_per_request ({max_items}). Got {len(v)} items."
        )
    for i, s in enumerate(v):
        if isinstance(s, (int, list)):
            raise ValueError(
                "Token-array inputs are not supported; send text strings instead."
            )
        if not isinstance(s, str):
            raise ValueError(f"input[{i}] must be a string.")
        if not s.strip():
            raise ValueError(f"input[{i}] must be non-empty.")
        if len(s) > max_chars:
            raise ValueError(
                f"input[{i}] exceeds max_chars_per_input ({max_chars}). Got {len(s)} chars."
            )
    return v


_INPUT_TYPE_DESC = (
    "`query` wraps each input with the query prompt (QUERY_TEMPLATE); "
    "`document` (default) wraps it with the document prompt (DOCUMENT_TEMPLATE)."
)
_INSTRUCTION_DESC = (
    "Task instruction for query-side inputs, e.g. 'question answering' or 'fact checking' "
    "(EmbeddingGemma 2). Ignored when input_type='document'. "
    "Defaults to DEFAULT_QUERY_INSTRUCTION."
)


# ----------------------------------------------------------------------------
# v2: OpenAI-compatible
# ----------------------------------------------------------------------------


class EmbeddingsRequest(BaseModel):
    """OpenAI `POST /embeddings` request, plus optional `input_type`/`instruction`."""

    model: str = Field(..., description="Model id from GET /v2/models.")
    input: Any = Field(
        ...,
        description="A string or a list of strings to embed.",
        json_schema_extra={
            "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]
        },
    )
    encoding_format: Literal["float", "base64"] = Field(
        default="float",
        description="`base64` returns little-endian float32 bytes, base64-encoded.",
    )
    dimensions: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Return only the first N dimensions (Matryoshka), re-normalized. "
            "Defaults to DEFAULT_DIMENSIONS, or the model's full size if unset."
        ),
    )
    user: str | None = Field(
        default=None, description="Accepted for OpenAI compatibility; not stored."
    )
    input_type: Literal["query", "document"] = Field(
        default="document", description=_INPUT_TYPE_DESC
    )
    instruction: str | None = Field(
        default=None, max_length=2_000, description=_INSTRUCTION_DESC
    )

    @field_validator("input", mode="before")
    @classmethod
    def _validate_input(cls, v: Any) -> str | list[str]:
        return validate_texts(v)


class EmbeddingObject(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float] | str


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingsResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[EmbeddingObject]
    model: str
    usage: Usage


class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject]


class ErrorDetail(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ----------------------------------------------------------------------------
# v1: deprecated
# ----------------------------------------------------------------------------


class EmbedRequest(BaseModel):
    input: str | list[str] = Field(
        ...,
        description="A single string or list of strings to embed.",
    )
    input_type: Literal["query", "document"] = Field(
        default="document", description=_INPUT_TYPE_DESC
    )
    instruction: str | None = Field(
        default=None, max_length=2_000, description=_INSTRUCTION_DESC
    )
    normalize: bool = Field(
        default=True,
        description="L2-normalize the returned vectors (recommended for cosine search).",
    )

    @field_validator("input")
    @classmethod
    def _validate_input(cls, v: str | list[str]) -> str | list[str]:
        return validate_texts(v)


class EmbedItem(BaseModel):
    index: int
    embedding: list[float]


class EmbedResponse(BaseModel):
    model: str
    dim: int
    input_type: Literal["query", "document"]
    normalized: bool
    data: list[EmbedItem]


class ModelInfoResponse(BaseModel):
    model: str
    dim: int
    n_ctx: int
