"""Query cache: text cleanup, fingerprinted keys, float16 storage, hit path."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.app import auth as auth_mod
from src.app import cache as cache_mod
from src.app.auth import Authenticator, build_auth_config
from src.app.backends.onnx import OnnxBackend
from src.app.backends.remote import RemoteBackend
from src.app.embedder import Embedder, clean_query_text, set_embedder
from src.app.main import app
from src.app.settings import Settings

from .fakes import FakeBackend


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


# ---- text cleanup -----------------------------------------------------------


def test_clean_query_text_collapses_whitespace_and_keeps_case():
    assert clean_query_text("  What is\n\tCRISPR?  ") == "What is CRISPR?"
    assert clean_query_text("US  policy") == "US policy"  # case untouched


def test_clean_query_text_nfc():
    decomposed = "café"  # e + combining acute
    assert clean_query_text(decomposed) == "café"


# ---- keys ---------------------------------------------------------------------


def test_key_changes_with_fingerprint_and_dtype(monkeypatch):
    c = cache_mod.EmbeddingCache()
    a = c.make_key("fp1", "query", None, True, "hello")
    assert a == c.make_key("fp1", "query", None, True, "hello")
    assert a != c.make_key("fp2", "query", None, True, "hello")
    assert a != c.make_key("fp1", "query", "other task", True, "hello")
    monkeypatch.setattr(cache_mod.settings, "cache_float16", True)
    assert a != cache_mod.EmbeddingCache().make_key("fp1", "query", None, True, "hello")


def test_key_changes_with_title():
    c = cache_mod.EmbeddingCache()
    base = c.make_key("fp1", "document", None, True, "Run uv sync.")
    a = c.make_key("fp1", "document", None, True, "Run uv sync.", title="Service A")
    b = c.make_key("fp1", "document", None, True, "Run uv sync.", title="Service B")
    assert len({base, a, b}) == 3
    assert a == c.make_key("fp1", "document", None, True, "Run uv sync.", title="Service A")


def test_embedder_fingerprint_tracks_document_template(monkeypatch):
    from src.app.embedder import Embedder

    from .fakes import FakeBackend

    e = Embedder(FakeBackend())
    before = e.fingerprint
    monkeypatch.setattr(cache_mod.settings, "document_template", "{text}")
    assert e.fingerprint != before


def test_onnx_fingerprint_tracks_vector_affecting_settings():
    base = OnnxBackend(_settings()).fingerprint
    assert base != OnnxBackend(_settings(onnx_quantize="int4")).fingerprint
    assert base != OnnxBackend(_settings(model_revision="abc")).fingerprint
    assert base != OnnxBackend(_settings(model_repo="org/other")).fingerprint
    # MODEL_NAME is only a label; renaming must not invalidate the cache.
    assert base == OnnxBackend(_settings(model_name="renamed")).fingerprint


def test_remote_fingerprint_tracks_upstream():
    a = RemoteBackend(_settings(remote_base_url="http://a:8080/v1", remote_model="m"))
    b = RemoteBackend(_settings(remote_base_url="http://b:8080/v1", remote_model="m"))
    assert a.fingerprint != b.fingerprint


def test_embedder_fingerprint_tracks_query_template(monkeypatch):
    e = Embedder(FakeBackend())
    before = e.fingerprint
    monkeypatch.setattr("src.app.embedder.settings.query_template", "{text}")
    assert e.fingerprint != before


# ---- storage --------------------------------------------------------------------


def test_float16_roundtrip_is_close():
    v = np.random.default_rng(0).normal(size=1024).astype(np.float32)
    v /= np.linalg.norm(v)
    out = cache_mod._decode_vector(cache_mod._encode_vector(v, "<f2"), "<f2")
    assert out.dtype == np.float32
    assert float(v @ out / np.linalg.norm(out)) > 0.9999


# ---- hit path through the API -----------------------------------------------------


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    async def mget(self, keys):
        return [self.data.get(k) for k in keys]

    def pipeline(self, transaction=False):
        store = self.data

        class _Pipe:
            def __init__(self):
                self.ops = []

            def set(self, key, value, ex=None):
                self.ops.append((key, value))

            async def execute(self):
                store.update(self.ops)

        return _Pipe()


@pytest.fixture()
def cached_client(monkeypatch):
    backend = FakeBackend(dim=8, model="test-model")
    set_embedder(Embedder(backend))
    auth_mod._authenticator = Authenticator(build_auth_config(_settings()))
    c = cache_mod.EmbeddingCache()
    c._enabled = True
    c._redis = _FakeRedis()  # type: ignore[assignment]
    monkeypatch.setattr(cache_mod, "_cache", c)
    yield TestClient(app), backend
    set_embedder(None)
    auth_mod._authenticator = None


def test_query_cache_hit_ignores_whitespace_but_not_case(cached_client):
    client, backend = cached_client

    def embed(text):
        r = client.post(
            "/v2/embeddings",
            json={"model": "test-model", "input": text, "input_type": "query"},
        )
        assert r.status_code == 200
        return r.json()["data"][0]["embedding"]

    first = embed("What is CRISPR?")
    assert len(backend.calls) == 1
    again = embed("  What   is\nCRISPR? ")  # same after cleanup -> cache hit
    assert len(backend.calls) == 1
    assert np.allclose(first, again)
    embed("what is crispr?")  # different case -> miss
    assert len(backend.calls) == 2


def test_documents_are_not_cached(cached_client):
    client, backend = cached_client
    for _ in range(2):
        client.post("/v2/embeddings", json={"model": "test-model", "input": "doc text"})
    assert len(backend.calls) == 2
