from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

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


MAX_CHARS_PER_TITLE = 1_000


def validate_titles(v: Any) -> str | list[str | None] | None:
    """Shared `title` validation for v1 and v2: a string, a list, or null."""
    if v is None:
        return None
    if isinstance(v, str):
        if len(v) > MAX_CHARS_PER_TITLE:
            raise ValueError(f"title exceeds {MAX_CHARS_PER_TITLE} chars. Got {len(v)} chars.")
        return v
    # ValueError (not TypeError) so pydantic reports it as a validation error.
    if not isinstance(v, list):
        raise ValueError("title must be a string, a list of strings, or null.")  # noqa: TRY004
    for i, t in enumerate(v):
        if t is None:
            continue
        if not isinstance(t, str):
            raise ValueError(f"title[{i}] must be a string or null.")  # noqa: TRY004
        if len(t) > MAX_CHARS_PER_TITLE:
            raise ValueError(
                f"title[{i}] exceeds {MAX_CHARS_PER_TITLE} chars. Got {len(t)} chars."
            )
    return v


def align_titles(
    texts: str | list[str], titles: str | list[str | None] | None
) -> list[str | None] | None:
    """Return one title per input (or None for no titles). Raises on a length mismatch."""
    if titles is None:
        return None
    n = 1 if isinstance(texts, str) else len(texts)
    if isinstance(titles, str):
        return [titles] * n
    if isinstance(texts, str) or len(titles) != n:
        raise ValueError(
            f"title list must have one entry per input: got {len(titles)} title(s) "
            f"for {n} input(s). Send a single string to use one title for every input."
        )
    return titles


_TITLE_DESC = (
    "Document title(s) for input_type='document', filled into DOCUMENT_TEMPLATE's "
    "{title} slot, e.g. 'My Service - How-To Guides > Install'. A string applies to "
    "every input; a list gives one title per input (null entries mean no title). "
    "Missing or empty titles become 'none'. Ignored for queries and when "
    f"DOCUMENT_TEMPLATE has no {{title}} placeholder. Max {MAX_CHARS_PER_TITLE} chars each."
)
_TITLE_SCHEMA = {
    "anyOf": [
        {"type": "string"},
        {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        {"type": "null"},
    ]
}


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
    title: Any = Field(default=None, description=_TITLE_DESC, json_schema_extra=_TITLE_SCHEMA)

    @field_validator("input", mode="before")
    @classmethod
    def _validate_input(cls, v: Any) -> str | list[str]:
        return validate_texts(v)

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, v: Any, info: ValidationInfo) -> str | list[str | None] | None:
        v = validate_titles(v)
        if "input" in info.data:  # absent if `input` itself failed validation
            align_titles(info.data["input"], v)
        return v

    def titles(self) -> list[str | None] | None:
        """One title per input, or None when no title was sent."""
        return align_titles(self.input, self.title)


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
    title: Any = Field(default=None, description=_TITLE_DESC, json_schema_extra=_TITLE_SCHEMA)
    normalize: bool = Field(
        default=True,
        description="L2-normalize the returned vectors (recommended for cosine search).",
    )

    @field_validator("input")
    @classmethod
    def _validate_input(cls, v: str | list[str]) -> str | list[str]:
        return validate_texts(v)

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, v: Any, info: ValidationInfo) -> str | list[str | None] | None:
        v = validate_titles(v)
        if "input" in info.data:  # absent if `input` itself failed validation
            align_titles(info.data["input"], v)
        return v

    def titles(self) -> list[str | None] | None:
        """One title per input, or None when no title was sent."""
        return align_titles(self.input, self.title)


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
