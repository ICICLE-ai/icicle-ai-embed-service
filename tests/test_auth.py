"""Auth config resolution and token verification. No network: keys are generated
locally and JWKS / OIDC discovery are stubbed."""

from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from starlette.requests import Request

from src.app import auth as auth_mod
from src.app.auth import Authenticator, build_auth_config
from src.app.settings import Settings

ISS_A = "https://idp-a.example.org/realms/a"
ISS_B = "https://idp-b.example.org"


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


def _key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


KEY_A, KEY_B = _key(), _key()


def _token(key, **claims) -> str:
    base = {"exp": int(time.time()) + 300, "sub": "alice"}
    base.update(claims)
    return jwt.encode(base, key, algorithm="RS256")


class _FakeJWKClient:
    def __init__(self, key):
        self._key = key

    def get_signing_key_from_jwt(self, token):
        return SimpleNamespace(key=self._key.public_key())


def _authenticator(cfg, keys: dict) -> Authenticator:
    a = Authenticator(cfg)
    a._clients = {iss: _FakeJWKClient(k) for iss, k in keys.items()}
    return a


def _request(headers: dict[str, str]) -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    return Request({"type": "http", "headers": raw})


# ---- config resolution --------------------------------------------------------


def test_default_is_none_and_needs_nothing():
    cfg = build_auth_config(_settings())
    assert cfg.preset == "none"
    assert not cfg.enabled


def test_oidc_preset_defaults():
    cfg = build_auth_config(_settings(auth_preset="oidc", auth_issuer=ISS_A))
    assert cfg.headers == ["Authorization"]
    assert cfg.username_claims == ["preferred_username", "sub"]
    assert [i.issuer for i in cfg.issuers] == [ISS_A]
    assert cfg.issuers[0].jwks_url == ""  # discovered at startup


def test_oidc_requires_issuer():
    with pytest.raises(ValueError, match="issuer"):
        build_auth_config(_settings(auth_preset="oidc"))


def test_explicit_overrides_win_over_preset():
    cfg = build_auth_config(
        _settings(
            auth_preset="oidc",
            auth_issuer=ISS_A,
            auth_headers="X-Api-Token, Authorization",
            auth_username_claim="email",
            auth_required_claims='{"tenant": ["a", "b"], "scope": "embed"}',
        )
    )
    assert cfg.headers == ["X-Api-Token", "Authorization"]
    assert cfg.username_claims == ["email"]
    assert cfg.required_claims == {"tenant": ["a", "b"], "scope": ["embed"]}


def test_multiple_issuers_merge():
    cfg = build_auth_config(
        _settings(
            auth_preset="oidc",
            auth_issuer=ISS_A,
            auth_issuers=f'[{{"issuer": "{ISS_B}", "jwks_url": "{ISS_B}/jwks", "audience": "embed"}}]',
        )
    )
    assert [i.issuer for i in cfg.issuers] == [ISS_A, ISS_B]
    assert cfg.issuers[1].audience == "embed"


def test_symmetric_algorithms_rejected():
    with pytest.raises(ValueError, match="not allowed"):
        build_auth_config(_settings(auth_preset="oidc", auth_issuer=ISS_A, auth_algorithms="HS256"))


def test_bad_json_is_a_clear_error():
    with pytest.raises(ValueError, match="AUTH_ISSUERS"):
        build_auth_config(_settings(auth_preset="oidc", auth_issuers="not json"))


# ---- header extraction --------------------------------------------------------


def test_extract_token_header_order_and_bearer():
    cfg = build_auth_config(
        _settings(auth_preset="oidc", auth_issuer=ISS_A, auth_headers="X-Api-Token,Authorization")
    )
    a = Authenticator(cfg)
    assert a.extract_token(_request({"Authorization": "Bearer abc"})) == "abc"
    assert a.extract_token(_request({"X-Api-Token": "t", "Authorization": "Bearer abc"})) == "t"
    assert a.extract_token(_request({"Authorization": "Basic xyz"})) is None
    assert a.extract_token(_request({})) is None


# ---- verification -------------------------------------------------------------


def _multi_cfg(**kw):
    return build_auth_config(
        _settings(
            auth_preset="oidc",
            auth_issuers=f'[{{"issuer": "{ISS_A}", "jwks_url": "x"}}, {{"issuer": "{ISS_B}", "jwks_url": "y"}}]',
            **kw,
        )
    )


def test_each_issuer_verified_with_its_own_key():
    a = _authenticator(_multi_cfg(), {ISS_A: KEY_A, ISS_B: KEY_B})
    ua = a.verify(_token(KEY_A, iss=ISS_A, preferred_username="alice"))
    ub = a.verify(_token(KEY_B, iss=ISS_B, sub="bob"))
    assert (ua.username, ua.issuer) == ("alice", ISS_A)
    assert (ub.username, ub.issuer) == ("bob", ISS_B)


def test_wrong_key_for_issuer_rejected():
    a = _authenticator(_multi_cfg(), {ISS_A: KEY_A, ISS_B: KEY_B})
    with pytest.raises(HTTPException) as e:
        a.verify(_token(KEY_B, iss=ISS_A))
    assert e.value.status_code == 401


def test_untrusted_issuer_rejected_without_key_lookup():
    a = Authenticator(_multi_cfg())
    a._clients = {}  # any key lookup would KeyError
    with pytest.raises(HTTPException) as e:
        a.verify(_token(KEY_A, iss="https://evil.example.com"))
    assert e.value.status_code == 401


def test_expired_token_rejected():
    a = _authenticator(_multi_cfg(), {ISS_A: KEY_A, ISS_B: KEY_B})
    with pytest.raises(HTTPException, match="expired"):
        a.verify(_token(KEY_A, iss=ISS_A, exp=int(time.time()) - 10))


def test_audience_checked_only_when_configured():
    a = _authenticator(_multi_cfg(auth_audience="embed"), {ISS_A: KEY_A, ISS_B: KEY_B})
    assert a.verify(_token(KEY_A, iss=ISS_A, aud="embed")).username == "alice"
    with pytest.raises(HTTPException, match="audience"):
        a.verify(_token(KEY_A, iss=ISS_A, aud="other"))


def test_required_claims_any_of_and_tenant_403():
    cfg = _multi_cfg(
        auth_required_claims='{"tenant": ["a", "b"]}', auth_tenant_claim="tenant"
    )
    a = _authenticator(cfg, {ISS_A: KEY_A, ISS_B: KEY_B})
    u = a.verify(_token(KEY_A, iss=ISS_A, tenant="b"))
    assert u.tenant == "b"
    with pytest.raises(HTTPException) as e:
        a.verify(_token(KEY_A, iss=ISS_A, tenant="c"))
    assert e.value.status_code == 403


def test_custom_issuer_fully_configured_by_env():
    """Any JWT issuer (no OIDC discovery) works with generic AUTH_* settings only:
    custom header, username/tenant claims and required claims."""
    cfg = build_auth_config(
        _settings(
            auth_preset="oidc",
            auth_issuer=ISS_A,
            auth_jwks_url=ISS_A + "/jwks.json",
            auth_headers="X-Api-Token",
            auth_username_claim="org/username,sub",
            auth_tenant_claim="org/tenant",
            auth_required_claims='{"org/token_type": "access", "org/tenant": ["t1", "t2"]}',
        )
    )
    a = _authenticator(cfg, {ISS_A: KEY_A})
    assert a.extract_token(_request({"X-Api-Token": "tok"})) == "tok"
    assert a.extract_token(_request({"Authorization": "Bearer tok"})) is None

    ok = _token(KEY_A, iss=ISS_A, **{"org/token_type": "access", "org/tenant": "t2", "org/username": "u1"})
    user = a.verify(ok)
    assert (user.username, user.tenant) == ("u1", "t2")

    refresh = _token(KEY_A, iss=ISS_A, **{"org/token_type": "refresh", "org/tenant": "t1"})
    with pytest.raises(HTTPException) as e:
        a.verify(refresh)
    assert e.value.status_code == 401

    other_tenant = _token(KEY_A, iss=ISS_A, **{"org/token_type": "access", "org/tenant": "t9"})
    with pytest.raises(HTTPException) as e:
        a.verify(other_tenant)
    assert e.value.status_code == 403


# ---- OIDC discovery -----------------------------------------------------------


def test_discovery_uses_jwks_uri(monkeypatch):
    def fake_get(url, timeout):
        assert url == ISS_A + "/.well-known/openid-configuration"
        return httpx.Response(
            200, json={"issuer": ISS_A, "jwks_uri": ISS_A + "/certs"}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(auth_mod.httpx, "get", fake_get)
    a = Authenticator(build_auth_config(_settings(auth_preset="oidc", auth_issuer=ISS_A)))
    a.discover()
    assert a.config.issuers[0].jwks_url == ISS_A + "/certs"
    assert ISS_A in a._clients


def test_discovery_rejects_issuer_mismatch(monkeypatch):
    def fake_get(url, timeout):
        return httpx.Response(
            200,
            json={"issuer": "https://other", "jwks_uri": "https://other/certs"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(auth_mod.httpx, "get", fake_get)
    a = Authenticator(build_auth_config(_settings(auth_preset="oidc", auth_issuer=ISS_A)))
    with pytest.raises(RuntimeError, match="must match"):
        a.discover()


def test_discovery_skipped_when_jwks_url_set(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("discovery should not run")

    monkeypatch.setattr(auth_mod.httpx, "get", boom)
    a = Authenticator(
        build_auth_config(_settings(auth_preset="oidc", auth_issuer=ISS_A, auth_jwks_url=ISS_A + "/k"))
    )
    a.discover()
    assert a.config.issuers[0].jwks_url == ISS_A + "/k"
