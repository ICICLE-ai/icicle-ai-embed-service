"""Remote (OpenAI-compatible upstream) backend, against an in-memory transport."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest
from fastapi import HTTPException

from src.app.backends.remote import RemoteBackend
from src.app.settings import Settings


def _settings(**kw) -> Settings:
    base = dict(
        embed_backend="remote",
        remote_base_url="http://upstream/v1",
        remote_model="up-model",
        remote_batch_size=2,
        remote_max_retries=2,
    )
    base.update(kw)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def _ok(inputs: list[str]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            # Deliberately out of order: the backend must sort by index.
            "data": [
                {"object": "embedding", "index": i, "embedding": [float(len(t)), float(i), 1.0]}
                for i, t in reversed(list(enumerate(inputs)))
            ],
            "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)},
        },
    )


async def _backend(handler, **kw) -> RemoteBackend:
    b = RemoteBackend(_settings(**kw), transport=httpx.MockTransport(handler))
    await b.start()
    return b


async def test_chunks_and_preserves_order(monkeypatch):
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        assert req.url.path == "/v1/embeddings"
        return _ok(body["input"])

    b = await _backend(handler)
    seen.clear()
    res = await b.embed(["a", "bb", "ccc", "dddd", "e"])
    assert [len(s["input"]) for s in seen] == [2, 2, 1]
    assert all(s["model"] == "up-model" and s["encoding_format"] == "float" for s in seen)
    assert res.vectors[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 1.0]
    assert res.prompt_tokens == 5
    assert b.dim == 3


async def test_retries_on_503_then_succeeds(monkeypatch):
    monkeypatch.setattr("src.app.backends.remote.asyncio.sleep", _no_sleep)
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(503)
        return _ok(json.loads(req.content)["input"])

    b = RemoteBackend(_settings(), transport=httpx.MockTransport(handler))
    await b.start()  # probe consumes the 503s and succeeds on the 3rd try
    assert calls["n"] == 3
    assert await b.ready()


async def test_upstream_down_maps_to_502_and_not_ready(monkeypatch):
    monkeypatch.setattr("src.app.backends.remote.asyncio.sleep", _no_sleep)

    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    b = await _backend(handler)  # start() must not raise
    with pytest.raises(HTTPException) as e:
        await b.embed(["x"])
    assert e.value.status_code == 502
    assert not await b.ready()


async def test_upstream_4xx_is_502():
    b = await _backend(lambda req: httpx.Response(400, json={"error": "bad"}))
    with pytest.raises(HTTPException) as e:
        await b.embed(["x"])
    assert e.value.status_code == 502


async def test_wrong_vector_count_is_502():
    b = await _backend(lambda req: httpx.Response(200, json={"data": [], "usage": {}}))
    with pytest.raises(HTTPException):
        await b.embed(["x"])


async def test_api_key_and_forwarded_token():
    headers: list[httpx.Headers] = []

    def handler(req: httpx.Request) -> httpx.Response:
        headers.append(req.headers)
        return _ok(json.loads(req.content)["input"])

    b = await _backend(handler, remote_api_key="k1")
    await b.embed(["x"], token="caller")
    assert headers[-1]["Authorization"] == "Bearer k1"

    b2 = await _backend(handler, remote_forward_auth=True)
    await b2.embed(["x"], token="caller")
    assert headers[-1]["Authorization"] == "Bearer caller"


def test_requires_base_url():
    with pytest.raises(ValueError, match="REMOTE_BASE_URL"):
        RemoteBackend(_settings(remote_base_url=""))


async def _no_sleep(_s):
    return None


def test_vectors_are_float32():
    vecs, _ = RemoteBackend._parse(
        {"data": [{"index": 0, "embedding": [1, 2]}], "usage": {"prompt_tokens": 1}}, 1
    )
    assert vecs.dtype == np.float32
