"""Pydantic validator tests for EmbedRequest.

Highest-ROI tests: every input-validation rule we care about lives here, and
they run in milliseconds without any I/O.
"""

import pytest
from pydantic import ValidationError

from src.app.schemas import MAX_CHARS_PER_TITLE, EmbedRequest


def test_single_string_accepted():
    req = EmbedRequest(input="hello")
    assert req.input == "hello"


def test_list_accepted():
    req = EmbedRequest(input=["a", "b", "c"])
    assert req.input == ["a", "b", "c"]


def test_empty_string_rejected():
    with pytest.raises(ValidationError, match="non-empty"):
        EmbedRequest(input="")


def test_whitespace_only_string_rejected():
    with pytest.raises(ValidationError, match="non-empty"):
        EmbedRequest(input="    \t\n")


def test_empty_list_rejected():
    with pytest.raises(ValidationError, match="at least one"):
        EmbedRequest(input=[])


def test_list_with_empty_item_rejected():
    with pytest.raises(ValidationError, match="non-empty"):
        EmbedRequest(input=["good", ""])


def test_list_with_whitespace_item_rejected():
    with pytest.raises(ValidationError, match="non-empty"):
        EmbedRequest(input=["good", "   "])


def test_oversized_string_rejected():
    with pytest.raises(ValidationError, match="max_chars"):
        EmbedRequest(input="x" * 200_001)


def test_oversized_list_rejected():
    with pytest.raises(ValidationError, match="max_inputs"):
        EmbedRequest(input=["x"] * 257)


def test_default_input_type_is_document():
    req = EmbedRequest(input="hello")
    assert req.input_type == "document"


def test_default_normalize_is_true():
    req = EmbedRequest(input="hello")
    assert req.normalize is True


def test_default_instruction_is_none():
    req = EmbedRequest(input="hello")
    assert req.instruction is None


def test_invalid_input_type_rejected():
    with pytest.raises(ValidationError):
        EmbedRequest(input="hello", input_type="something_else")  # type: ignore[arg-type]


def test_query_input_type_accepted():
    req = EmbedRequest(input="hello", input_type="query")
    assert req.input_type == "query"


def test_oversized_instruction_rejected():
    with pytest.raises(ValidationError):
        EmbedRequest(input="hello", instruction="x" * 2001)


def test_normalize_can_be_false():
    req = EmbedRequest(input="hello", normalize=False)
    assert req.normalize is False


# ---- v2 (OpenAI-compatible) -------------------------------------------------

from src.app.schemas import EmbeddingsRequest


def test_v2_minimal_request():
    req = EmbeddingsRequest(model="m", input="hello")
    assert req.encoding_format == "float"
    assert req.dimensions is None
    assert req.input_type == "document"


def test_v2_requires_model():
    with pytest.raises(ValidationError):
        EmbeddingsRequest(input="hello")  # type: ignore[call-arg]


def test_v2_token_arrays_rejected():
    with pytest.raises(ValidationError, match="Token-array"):
        EmbeddingsRequest(model="m", input=[[1, 2, 3]])
    with pytest.raises(ValidationError, match="Token-array"):
        EmbeddingsRequest(model="m", input=[1, 2, 3])


def test_v2_bad_encoding_format_rejected():
    with pytest.raises(ValidationError):
        EmbeddingsRequest(model="m", input="x", encoding_format="int8")  # type: ignore[arg-type]


def test_v2_dimensions_must_be_positive():
    with pytest.raises(ValidationError):
        EmbeddingsRequest(model="m", input="x", dimensions=0)


def test_v2_shares_input_limits():
    with pytest.raises(ValidationError, match="non-empty"):
        EmbeddingsRequest(model="m", input=["ok", " "])
    with pytest.raises(ValidationError, match="max_inputs"):
        EmbeddingsRequest(model="m", input=["x"] * 257)


# --- title -------------------------------------------------------------------


def test_title_defaults_to_none():
    assert EmbedRequest(input=["a", "b"]).titles() is None


def test_single_title_applies_to_every_input():
    req = EmbeddingsRequest(model="m", input=["a", "b"], title="Doc")
    assert req.titles() == ["Doc", "Doc"]


def test_title_list_aligned_with_input():
    req = EmbeddingsRequest(model="m", input=["a", "b"], title=["A", None])
    assert req.titles() == ["A", None]


@pytest.mark.parametrize("model", [EmbedRequest, EmbeddingsRequest])
def test_title_list_length_mismatch_rejected(model):
    with pytest.raises(ValidationError, match="one entry per input"):
        model(model="m", input=["a", "b"], title=["only one"])
    with pytest.raises(ValidationError, match="one entry per input"):
        model(model="m", input="a", title=["A"])


def test_title_too_long_rejected():
    with pytest.raises(ValidationError, match=f"exceeds {MAX_CHARS_PER_TITLE}"):
        EmbedRequest(input="a", title="x" * (MAX_CHARS_PER_TITLE + 1))
    with pytest.raises(ValidationError, match=r"title\[1\] exceeds"):
        EmbedRequest(input=["a", "b"], title=["ok", "x" * (MAX_CHARS_PER_TITLE + 1)])


def test_title_wrong_type_rejected():
    with pytest.raises(ValidationError, match="title must be"):
        EmbedRequest(input="a", title=5)
    with pytest.raises(ValidationError, match=r"title\[0\] must be"):
        EmbedRequest(input=["a"], title=[5])
