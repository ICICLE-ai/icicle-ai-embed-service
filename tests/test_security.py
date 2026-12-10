"""Deployment-safety behaviour: APP_ENV=prod guards, CORS default, body-size
limit, JWKS refetch throttling, token budget and model pinning."""

from __future__ import annotations

from types import SimpleNamespace

import jwt
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from src.app.auth import ThrottledJWKClient, build_auth_config
from src.app.backends.onnx import DEFAULT_REPO, PINNED_REVISIONS, OnnxBackend, _revision
from src.app.security import BodySizeLimitMiddleware, check_startup_config
from src.app.settings import Settings


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


# ---- APP_ENV=prod -------------------------------------------------------------


def test_dev_allows_no_auth():
    assert not build_auth_config(_settings(app_env="dev")).enabled


def test_prod_refuses_no_auth():
    with pytest.raises(ValueError, match="AUTH_ALLOW_NONE"):
        build_auth_config(_settings(app_env="prod"))


def test_prod_no_auth_needs_explicit_opt_in():
    cfg = build_auth_config(_settings(app_env="prod", auth_allow_none=True))
    assert not cfg.enabled


def test_prod_with_auth_is_fine():
    cfg = build_auth_config(
        _settings(app_env="prod", auth_preset="oidc", auth_issuer="https://idp", auth_jwks_url="x")
    )
    assert cfg.enabled


def test_wildcard_cors_without_auth_blocks_prod():
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS"):
        check_startup_config(_settings(app_env="prod", allowed_origins=["*"]))


def test_wildcard_cors_with_auth_only_warns(caplog):
    check_startup_config(
        _settings(app_env="prod", allowed_origins=["*"], auth_preset="oidc", auth_issuer="https://idp")
    )
    assert "ALLOWED_ORIGINS" in caplog.text


def test_dev_only_warns(caplog):
    check_startup_config(_settings(app_env="dev", allowed_origins=["*"]))
    assert "ALLOWED_ORIGINS" in caplog.text


def test_insecure_remote_tls_blocks_prod():
    with pytest.raises(ValueError, match="REMOTE_VERIFY_TLS"):
        check_startup_config(
            _settings(
                app_env="prod",
                embed_backend="remote",
                remote_base_url="https://m/v1",
                remote_verify_tls="false",
            )
        )


def test_forwarded_credentials_over_plain_http_block_prod():
    with pytest.raises(ValueError, match="plain http"):
        check_startup_config(
            _settings(
                app_env="prod",
                embed_backend="remote",
                remote_base_url="http://model.example.org/v1",
                remote_forward_auth=True,
            )
        )
    # Local / in-cluster names over http are fine.
    check_startup_config(
        _settings(
            app_env="prod",
            embed_backend="remote",
            remote_base_url="http://localhost:8080/v1",
            remote_forward_auth=True,
        )
    )


def test_mlflow_token_over_plain_http_blocks_prod():
    with pytest.raises(ValueError, match="MLflow"):
        check_startup_config(
            _settings(
                app_env="prod",
                auth_preset="oidc",
                auth_issuer="https://idp",
                mlflow_enabled=True,
                mlflow_tracking_uri="http://mlflow.example.org",
            )
        )


# ---- CORS ---------------------------------------------------------------------


def test_no_cors_headers_by_default():
    from src.app.main import app

    r = TestClient(app).get("/healthz", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in r.headers


# ---- body size limit ------------------------------------------------------------


def _echo_app(max_bytes: int) -> TestClient:
    inner = FastAPI()

    @inner.post("/v2/echo")
    async def echo(request: Request):
        return {"n": len(await request.body())}

    @inner.post("/other")
    async def other(request: Request):
        return {"n": len(await request.body())}

    inner.add_middleware(BodySizeLimitMiddleware, max_bytes=max_bytes)
    return TestClient(inner)


def test_body_under_limit_passes():
    r = _echo_app(100).post("/v2/echo", content=b"x" * 100)
    assert r.status_code == 200 and r.json() == {"n": 100}


def test_body_over_limit_rejected_by_content_length():
    r = _echo_app(100).post("/v2/echo", content=b"x" * 101)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"


def test_streamed_body_over_limit_rejected():
    def gen():
        for _ in range(10):
            yield b"x" * 50

    r = _echo_app(100).post("/other", content=gen())
    assert r.status_code == 413
    assert "MAX_REQUEST_BYTES" in r.json()["detail"]


# ---- JWKS refetch throttle ------------------------------------------------------


class _CountingClient(ThrottledJWKClient):
    def __init__(self, min_refresh: int) -> None:
        super().__init__("https://idp/jwks", min_refresh_seconds=min_refresh)
        self.refreshes = 0

    def get_signing_keys(self, refresh: bool = False):
        if refresh:
            self.refreshes += 1
        return [SimpleNamespace(key_id="known", key="K")]


def test_unknown_kid_refetches_at_most_once_per_interval():
    c = _CountingClient(min_refresh=60)
    for _ in range(20):
        with pytest.raises(jwt.PyJWKClientError):
            c.get_signing_key("forged-kid")
    assert c.refreshes == 1


def test_first_refetch_allowed_on_freshly_booted_host(monkeypatch):
    # time.monotonic() counts from boot; a CI runner or new node can be < 60 s old.
    monkeypatch.setattr("src.app.auth.time.monotonic", lambda: 5.0)
    c = _CountingClient(min_refresh=60)
    for _ in range(3):
        with pytest.raises(jwt.PyJWKClientError):
            c.get_signing_key("forged-kid")
    assert c.refreshes == 1


def test_known_kid_never_refetches():
    c = _CountingClient(min_refresh=60)
    assert c.get_signing_key("known").key == "K"
    assert c.refreshes == 0


def test_zero_interval_keeps_stock_behaviour():
    c = _CountingClient(min_refresh=0)
    for _ in range(3):
        with pytest.raises(jwt.PyJWKClientError):
            c.get_signing_key("forged-kid")
    assert c.refreshes == 3


# ---- token budget ---------------------------------------------------------------


class _FakeTokenizer:
    def encode_batch(self, texts, add_special_tokens=True):
        return [SimpleNamespace(ids=list(range(len(t.split())))) for t in texts]


def test_token_budget_enforced_before_inference():
    b = OnnxBackend(_settings(max_tokens_per_request=5))
    b._tokenizer = _FakeTokenizer()

    def boom(*a, **k):
        raise AssertionError("model must not run")

    b._forward = boom  # type: ignore[method-assign]
    with pytest.raises(HTTPException) as e:
        b._run(["one two three", "four five six"])
    assert e.value.status_code == 400
    assert "MAX_TOKENS_PER_REQUEST" in e.value.detail


# ---- model pinning --------------------------------------------------------------


def test_default_model_is_pinned():
    assert _settings().model_repo == DEFAULT_REPO == "onnx-community/embeddinggemma-2-ONNX"
    assert _revision(_settings()) == PINNED_REVISIONS[DEFAULT_REPO]


def test_qwen_is_also_pinned():
    repo = "onnx-community/Qwen3-Embedding-0.6B-ONNX"
    assert _revision(_settings(model_repo=repo)) == PINNED_REVISIONS[repo]


def test_other_repo_defaults_to_main_and_explicit_wins():
    assert _revision(_settings(model_repo="me/my-model")) is None
    assert _revision(_settings(model_repo="me/my-model", model_revision="v1")) == "v1"
