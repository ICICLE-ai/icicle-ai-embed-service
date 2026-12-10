"""Tests for pure helper functions in embedder.py.

These touch no model and no network — fast and deterministic.
"""

import math

import numpy as np

from src.app.embedder import (
    DEFAULT_QUERY_INSTRUCTION,
    _format_query,
    _l2_normalize,
    _truncate,
)


def test_format_query_uses_default_instruction():
    out = _format_query("how do plants make food", None)
    assert DEFAULT_QUERY_INSTRUCTION in out
    assert "query: how do plants make food" in out


def test_format_query_uses_custom_instruction():
    out = _format_query("hello", "Find related code")
    assert "Find related code" in out
    assert DEFAULT_QUERY_INSTRUCTION not in out


def test_format_query_template_shape():
    out = _format_query("foo", "fact checking")
    assert out == "task: fact checking | query: foo"


def test_format_document_template_shape():
    from src.app.embedder import _format_document

    assert _format_document("some passage") == "title: none | text: some passage"
    # Braces in user text are not treated as template fields.
    assert _format_document("{x}") == "title: none | text: {x}"


def test_l2_normalize_produces_unit_vector():
    out = _l2_normalize([3.0, 4.0])
    norm = math.sqrt(sum(x * x for x in out))
    assert abs(norm - 1.0) < 1e-9


def test_l2_normalize_preserves_direction():
    v = [1.0, 2.0, 3.0]
    out = _l2_normalize(v)
    # Same direction => same ratios between components
    assert abs(out[0] / out[1] - v[0] / v[1]) < 1e-9
    assert abs(out[1] / out[2] - v[1] / v[2]) < 1e-9


def test_l2_normalize_handles_zero_vector():
    # Should not divide by zero — returns input unchanged.
    assert _l2_normalize([0.0, 0.0, 0.0]).tolist() == [0.0, 0.0, 0.0]


def test_l2_normalize_handles_negative_components():
    out = _l2_normalize([-3.0, 4.0])
    norm = math.sqrt(sum(x * x for x in out))
    assert abs(norm - 1.0) < 1e-9
    assert out[0] < 0
    assert out[1] > 0


def test_l2_normalize_idempotent_on_unit_vector():
    v = [0.6, 0.8]  # already unit length
    out = _l2_normalize(v)
    assert all(abs(a - b) < 1e-9 for a, b in zip(v, out))


def test_l2_normalize_rows_of_matrix():
    m = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    out = _l2_normalize(m)
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out[[0, 2]], axis=1), 1.0)
    assert out[1].tolist() == [0.0, 0.0]


def test_truncate_renormalizes():
    v = _l2_normalize(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    out = _truncate(v, 2, normalize=True)
    assert out.shape == (1, 2)
    assert abs(float(np.linalg.norm(out[0])) - 1.0) < 1e-6
    # Direction of the kept components is preserved.
    assert abs(out[0, 0] / out[0, 1] - 0.5) < 1e-6


def test_truncate_noop_when_none_or_full():
    v = np.ones((2, 4), dtype=np.float32)
    assert _truncate(v, None, True) is v
    assert _truncate(v, 4, True) is v
