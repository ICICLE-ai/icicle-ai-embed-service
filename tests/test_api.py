"""HTTP-level tests for /v2 (OpenAI-compatible) and deprecated /v1, using a fake
backend. The app lifespan is not run, so no model or network is touched."""

from __future__ import annotations

import asyncio
import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.app import auth as auth_mod
from src.app.auth import Authenticator, build_auth_config
from src.app.embedder import Embedder, set_embedder
from src.app.main import app
from src.app.settings import Settings

from .fakes import FakeBackend

MODEL = "test-model"


@pytest.fixture()
def backend():
    b = FakeBackend(dim=8, model=MODEL)
    set_embedder(Embedder(b))
    auth_mod._authenticator = Authenticator(
        build_auth_config(Settings(_env_file=None))  # type: ignore[call-arg]
    )
    yield b
    set_embedder(None)
    auth_mod._authenticator = None


@pytest.fixture()
def client(backend):
    return TestClient(app)  # no context manager -> lifespan not run


def _post(client, **body):
    body.setdefault("model", MODEL)
    return client.post("/v2/embeddings", json=body)


def test_models_list(client):
    r = client.get("/v2/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == MODEL
    assert body["data"][0]["object"] == "model"


def test_model_retrieve_and_404(client):
    assert client.get(f"/v2/models/{MODEL}").json()["id"] == MODEL
    r = client.get("/v2/models/other")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_embeddings_openai_shape(client):
    r = _post(client, input=["a b", "c"])
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert body["model"] == MODEL
    assert [d["index"] for d in body["data"]] == [0, 1]
    assert all(d["object"] == "embedding" for d in body["data"])
    vec = np.array(body["data"][0]["embedding"])
    assert vec.shape == (8,)
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-5
    # Usage counts the prompted text: "title: none | text: a b" (6 words) + "... c" (5).
    assert body["usage"] == {"prompt_tokens": 11, "total_tokens": 11}


def test_single_string_input(client):
    r = _post(client, input="hello")
    assert len(r.json()["data"]) == 1


def test_base64_roundtrip_matches_float(client):
    f = _post(client, input="hello").json()["data"][0]["embedding"]
    b = _post(client, input="hello", encoding_format="base64").json()["data"][0]["embedding"]
    decoded = np.frombuffer(base64.b64decode(b), dtype="<f4")
    assert np.allclose(decoded, np.array(f, dtype=np.float32), atol=1e-6)


def test_dimensions_truncates_and_renormalizes(client):
    full = np.array(_post(client, input="hello").json()["data"][0]["embedding"])
    short = np.array(_post(client, input="hello", dimensions=3).json()["data"][0]["embedding"])
    assert short.shape == (3,)
    assert abs(np.linalg.norm(short) - 1.0) < 1e-5
    assert np.allclose(short, full[:3] / np.linalg.norm(full[:3]), atol=1e-5)


def test_dimensions_too_large(client):
    r = _post(client, input="x", dimensions=9)
    assert r.status_code == 400
    assert "dimensions" in r.json()["error"]["message"]


def test_query_instruction_applied(client, backend):
    _post(client, input="what is x", input_type="query", instruction="question answering")
    assert backend.calls[-1] == ["task: question answering | query: what is x"]
    _post(client, input="what is x", input_type="query")
    assert backend.calls[-1] == ["task: search result | query: what is x"]
    _post(client, input="plain doc")
    assert backend.calls[-1] == ["title: none | text: plain doc"]


def test_no_title_output_unchanged(client, backend):
    """Regression: without `title`, documents get exactly the pre-title prompt and vectors."""
    from .fakes import FakeBackend

    r = _post(client, input=["first passage", "second passage"])
    assert backend.calls[-1] == ["title: none | text: first passage", "title: none | text: second passage"]
    expected = asyncio.run(
        FakeBackend(dim=8).embed(["title: none | text: first passage", "title: none | text: second passage"])
    ).vectors
    expected = expected / np.linalg.norm(expected, axis=1, keepdims=True)
    got = np.asarray([d["embedding"] for d in r.json()["data"]], dtype=np.float32)
    assert np.allclose(got, expected, atol=1e-6)


def test_document_title_applied(client, backend):
    _post(client, input="Run uv sync.", title="Embed Service - How-To > Install")
    assert backend.calls[-1] == ["title: Embed Service - How-To > Install | text: Run uv sync."]
    _post(client, input=["a", "b"], title=["A", None])
    assert backend.calls[-1] == ["title: A | text: a", "title: none | text: b"]
    # Same text, different title -> different vector.
    one = _post(client, input="same", title="One").json()["data"][0]["embedding"]
    two = _post(client, input="same", title="Two").json()["data"][0]["embedding"]
    assert one != two


def test_title_ignored_for_queries(client, backend):
    _post(client, input="what is x", input_type="query", title="Ignored")
    assert backend.calls[-1] == ["task: search result | query: what is x"]


def test_title_length_mismatch_is_400(client):
    r = _post(client, input=["a", "b"], title=["only one"])
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["param"] == "title"
    assert "one entry per input" in err["message"]


def test_v1_accepts_title(client, backend):
    r = client.post("/v1/embed", json={"input": ["a"], "title": "Doc"})
    assert r.status_code == 200
    assert backend.calls[-1] == ["title: Doc | text: a"]
    r = client.post("/v1/embed", json={"input": ["a", "b"], "title": ["Doc"]})
    assert r.status_code == 422


def test_wrong_model_is_openai_error(client):
    r = _post(client, model="gpt-x", input="x")
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "model_not_found"


def test_validation_error_is_openai_400(client):
    r = _post(client, input=[])
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["param"] == "input"
    assert "at least one" in err["message"]


def test_v1_still_works_with_deprecation_headers(client):
    r = client.post("/v1/embed", json={"input": ["a", "b"], "normalize": False})
    assert r.status_code == 200
    assert r.headers["Deprecation"] == "true"
    assert "/v2/embeddings" in r.headers["Link"]
    body = r.json()
    assert body["dim"] == 8 and body["normalized"] is False
    assert len(body["data"]) == 2


def test_v1_errors_keep_fastapi_shape(client):
    r = client.post("/v1/embed", json={"input": ""})
    assert r.status_code == 422
    assert "detail" in r.json()


def test_auth_required_when_enabled(client):
    auth_mod._authenticator = Authenticator(
        build_auth_config(
            Settings(_env_file=None, auth_preset="oidc", auth_issuer="https://idp", auth_jwks_url="x")  # type: ignore[call-arg]
        )
    )
    r = _post(client, input="x")
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"
    assert r.headers.get("WWW-Authenticate") == "Bearer"


def test_health_endpoints(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200


# ---- DEFAULT_DIMENSIONS --------------------------------------------------------


@pytest.fixture()
def default_dims(monkeypatch):
    from src.app.settings import settings

    monkeypatch.setattr(settings, "default_dimensions", 4)


def _vec(r):
    assert r.status_code == 200, r.text
    return np.array(r.json()["data"][0]["embedding"])


def test_full_size_when_no_default(client):
    assert _vec(_post(client, input="x")).shape == (8,)


def test_default_dimensions_applied_and_normalized(client, default_dims):
    v = _vec(_post(client, input="x"))
    assert v.shape == (4,)
    assert abs(np.linalg.norm(v) - 1.0) < 1e-5


def test_request_dimensions_override_default(client, default_dims):
    assert _vec(_post(client, input="x", dimensions=6)).shape == (6,)
    assert _vec(_post(client, input="x", dimensions=8)).shape == (8,)
    assert _post(client, input="x", dimensions=9).status_code == 400


def test_v1_uses_default_dimensions(client, default_dims):
    r = client.post("/v1/embed", json={"input": "x"})
    assert r.status_code == 200
    assert r.json()["dim"] == 4
    assert len(r.json()["data"][0]["embedding"]) == 4
    assert client.get("/v1/model").json()["dim"] == 4


def test_default_larger_than_model_is_server_error(client, monkeypatch):
    from src.app.settings import settings

    monkeypatch.setattr(settings, "default_dimensions", 16)
    r = _post(client, input="x")
    assert r.status_code == 500
    assert "DEFAULT_DIMENSIONS" in r.json()["error"]["message"]
