"""Vendor-neutral, env-configured JWT authentication.

The deployment picks a mode with AUTH_PRESET:

- ``none`` - no auth (local dev, or behind a trusted gateway).
- ``oidc`` - JWTs from any issuer that publishes a JWKS (Keycloak, Auth0, Okta,
  Entra ID, Google, or any other JWT issuer via AUTH_JWKS_URL).

The preset only supplies defaults; every AUTH_* variable overrides them. No
identity provider is special-cased: provider-specific behaviour (header name,
username/tenant claims, required claims) is all set through AUTH_* by the deployer.
Several issuers (multi-tenant) are supported through AUTH_ISSUERS: the token's
``iss`` picks which issuer's keys verify it, and only issuers in that allowlist
are ever trusted. Keys are never fetched from a URL that comes from a token.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
from anyio.to_thread import run_sync
from fastapi import HTTPException, Request, status

from .settings import Settings, settings

logger = logging.getLogger(__name__)

ANONYMOUS = "anonymous"


@dataclass
class UserContext:
    username: str
    issuer: str | None = None
    tenant: str | None = None
    claims: dict[str, Any] = field(default_factory=dict)
    # The raw, already-validated access token (None when auth is disabled).
    # Kept so downstream calls (remote backend, MLflow) can reuse the caller's
    # own credentials. Never logged and never sent to metrics.
    token: str | None = None


@dataclass
class IssuerConfig:
    issuer: str
    jwks_url: str = ""
    audience: str = ""


@dataclass
class AuthConfig:
    preset: str
    headers: list[str]
    issuers: list[IssuerConfig]
    algorithms: list[str]
    username_claims: list[str]
    tenant_claim: str
    required_claims: dict[str, list[str]]
    jwks_cache_seconds: int = 3600
    jwks_min_refresh_seconds: int = 60
    discovery_timeout_seconds: float = 10.0

    @property
    def enabled(self) -> bool:
        return self.preset != "none"


# Defaults per preset. Anything set explicitly through AUTH_* wins.
_PRESETS: dict[str, dict[str, Any]] = {
    "none": {"headers": [], "username_claims": ["sub"], "tenant_claim": ""},
    "oidc": {
        "headers": ["Authorization"],
        "username_claims": ["preferred_username", "sub"],
        "tenant_claim": "",
    },
}


def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_json(name: str, raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is not valid JSON: {exc}") from exc


def _parse_required_claims(raw: str) -> dict[str, list[str]]:
    if not raw.strip():
        return {}
    data = _parse_json("AUTH_REQUIRED_CLAIMS", raw)
    if not isinstance(data, dict):
        raise ValueError("AUTH_REQUIRED_CLAIMS must be a JSON object.")
    out: dict[str, list[str]] = {}
    for claim, value in data.items():
        values = value if isinstance(value, list) else [value]
        out[str(claim)] = [str(v) for v in values]
    return out


def _parse_issuers(raw: str) -> list[IssuerConfig]:
    if not raw.strip():
        return []
    data = _parse_json("AUTH_ISSUERS", raw)
    if not isinstance(data, list):
        raise ValueError("AUTH_ISSUERS must be a JSON list of objects.")
    issuers: list[IssuerConfig] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not item.get("issuer"):
            raise ValueError(f"AUTH_ISSUERS[{i}] needs an 'issuer' field.")
        issuers.append(
            IssuerConfig(
                issuer=str(item["issuer"]),
                jwks_url=str(item.get("jwks_url") or ""),
                audience=str(item.get("audience") or ""),
            )
        )
    return issuers


def build_auth_config(s: Settings) -> AuthConfig:
    """Resolve AUTH_PRESET defaults + explicit AUTH_* overrides into one config."""
    preset = s.auth_preset
    defaults = _PRESETS[preset]

    explicit_issuers = _parse_issuers(s.auth_issuers)
    if s.auth_issuer:
        explicit_issuers.insert(
            0,
            IssuerConfig(
                issuer=s.auth_issuer, jwks_url=s.auth_jwks_url, audience=s.auth_audience
            ),
        )
    required = _parse_required_claims(s.auth_required_claims)

    issuers = explicit_issuers

    # A global audience applies to issuers that don't set their own.
    if s.auth_audience:
        for iss in issuers:
            iss.audience = iss.audience or s.auth_audience

    cfg = AuthConfig(
        preset=preset,
        headers=_split(s.auth_headers) or list(defaults["headers"]),
        issuers=issuers,
        algorithms=_split(s.auth_algorithms) or ["RS256"],
        username_claims=_split(s.auth_username_claim) or list(defaults["username_claims"]),
        tenant_claim=s.auth_tenant_claim or defaults["tenant_claim"],
        required_claims=required,
        jwks_cache_seconds=s.auth_jwks_cache_seconds,
        jwks_min_refresh_seconds=s.auth_jwks_min_refresh_seconds,
        discovery_timeout_seconds=s.auth_discovery_timeout_seconds,
    )

    if not cfg.enabled and s.app_env == "prod" and not s.auth_allow_none:
        raise ValueError(
            "APP_ENV=prod with AUTH_PRESET=none would accept every request. Configure "
            "AUTH_PRESET=oidc, or set AUTH_ALLOW_NONE=true if an authenticating "
            "gateway in front of this service already enforces access."
        )

    if cfg.enabled:
        if not cfg.issuers:
            raise ValueError(
                f"AUTH_PRESET={preset} needs at least one issuer: set AUTH_ISSUER "
                "or AUTH_ISSUERS."
            )
        if not cfg.headers:
            raise ValueError("AUTH_HEADERS resolved to an empty list.")
        bad = [a for a in cfg.algorithms if a.lower() == "none" or a.upper().startswith("HS")]
        if bad:
            raise ValueError(
                f"AUTH_ALGORITHMS {bad} not allowed: only asymmetric algorithms "
                "verified against a JWKS are supported."
            )
    return cfg


class ThrottledJWKClient(jwt.PyJWKClient):
    """PyJWKClient that refetches the JWKS for an unknown `kid` at most once per
    `min_refresh_seconds`.

    Stock PyJWKClient refetches on *every* unknown kid, so anyone can make the
    service hammer the identity provider by sending tokens with random kids.
    Real key rotation still works: a new kid is picked up within the interval.
    """

    def __init__(self, uri: str, min_refresh_seconds: int, **kwargs: Any) -> None:
        super().__init__(uri, **kwargs)
        self._min_refresh = max(0, min_refresh_seconds)
        # None = never refreshed. Not 0.0: time.monotonic() counts from boot, so on
        # a freshly booted host (CI runner, new node) the first refetch would be
        # throttled.
        self._last_refresh: float | None = None
        self._refresh_lock = threading.Lock()

    def get_signing_key(self, kid: str) -> jwt.PyJWK:
        key = self.match_kid(self.get_signing_keys(), kid)
        if key:
            return key
        with self._refresh_lock:
            now = time.monotonic()
            if self._last_refresh is None or now - self._last_refresh >= self._min_refresh:
                self._last_refresh = now
                key = self.match_kid(self.get_signing_keys(refresh=True), kid)
        if not key:
            raise jwt.PyJWKClientError(f'Unable to find a signing key that matches: "{kid}"')
        return key


class Authenticator:
    """Validates bearer JWTs against an allowlist of issuers."""

    def __init__(self, config: AuthConfig) -> None:
        self.config = config
        self._by_issuer: dict[str, IssuerConfig] = {i.issuer: i for i in config.issuers}
        self._clients: dict[str, jwt.PyJWKClient] = {}

    # ---- startup -------------------------------------------------------------

    def discover(self) -> None:
        """Resolve missing JWKS URLs via OIDC discovery and build key clients.

        Blocking (network); call off the event loop. Raises on any failure so a
        misconfigured deployment fails at boot, not on the first request.
        """
        if not self.config.enabled:
            logger.warning(
                "AUTH DISABLED (AUTH_PRESET=none): every request is accepted without "
                "a token. Only run this way locally or behind an authenticating gateway."
            )
            return
        for iss in self.config.issuers:
            if not iss.jwks_url:
                iss.jwks_url = self._discover_jwks_url(iss.issuer)
            self._clients[iss.issuer] = ThrottledJWKClient(
                iss.jwks_url,
                min_refresh_seconds=self.config.jwks_min_refresh_seconds,
                cache_keys=True,
                lifespan=self.config.jwks_cache_seconds,
            )
        logger.info(
            "Auth enabled (preset=%s, headers=%s, issuers=%s)",
            self.config.preset,
            self.config.headers,
            [i.issuer for i in self.config.issuers],
        )

    def _discover_jwks_url(self, issuer: str) -> str:
        url = issuer.rstrip("/") + "/.well-known/openid-configuration"
        try:
            resp = httpx.get(url, timeout=self.config.discovery_timeout_seconds)
            resp.raise_for_status()
            doc = resp.json()
        except Exception as exc:
            raise RuntimeError(
                f"OIDC discovery failed for issuer '{issuer}' ({url}): {exc}. "
                "Set the issuer's jwks_url explicitly if it does not publish "
                "/.well-known/openid-configuration."
            ) from exc
        if doc.get("issuer") != issuer:
            raise RuntimeError(
                f"OIDC discovery for '{issuer}' returned issuer '{doc.get('issuer')}'. "
                "The configured issuer must match exactly."
            )
        jwks_uri = doc.get("jwks_uri")
        if not jwks_uri:
            raise RuntimeError(f"OIDC discovery for '{issuer}' has no jwks_uri.")
        logger.info("Discovered JWKS for %s: %s", issuer, jwks_uri)
        return str(jwks_uri)

    # ---- per request ---------------------------------------------------------

    def extract_token(self, request: Request) -> str | None:
        for name in self.config.headers:
            value = request.headers.get(name)
            if not value:
                continue
            value = value.strip()
            if name.lower() == "authorization":
                scheme, _, rest = value.partition(" ")
                if scheme.lower() != "bearer" or not rest.strip():
                    continue
                value = rest.strip()
            return value
        return None

    def verify(self, token: str) -> UserContext:
        """Validate a token. Blocking (RSA verify, maybe JWKS fetch): run in a thread."""
        try:
            unverified = jwt.decode(token, options={"verify_signature": False})
        except jwt.PyJWTError as exc:
            raise _unauthorized("Malformed access token.") from exc

        issuer = unverified.get("iss")
        iss_cfg = self._by_issuer.get(issuer) if isinstance(issuer, str) else None
        if iss_cfg is None:
            logger.warning("Rejected token from untrusted issuer")
            raise _unauthorized("Token issuer is not trusted by this service.")

        client = self._clients[iss_cfg.issuer]
        try:
            signing_key = client.get_signing_key_from_jwt(token).key
            claims: dict[str, Any] = jwt.decode(
                token,
                signing_key,
                algorithms=self.config.algorithms,
                issuer=iss_cfg.issuer,
                audience=iss_cfg.audience or None,
                options={"verify_aud": bool(iss_cfg.audience), "require": ["exp"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise _unauthorized("Token has expired. Obtain a fresh access token.") from exc
        except jwt.InvalidAudienceError as exc:
            raise _unauthorized("Token audience is not accepted by this service.") from exc
        except jwt.PyJWTError as exc:
            logger.warning("Rejected invalid token: %s", exc)
            raise _unauthorized("Token validation failed.") from exc

        for claim, allowed in self.config.required_claims.items():
            value = claims.get(claim)
            if value is None or str(value) not in allowed:
                logger.warning("Rejected token: claim '%s' not in allowed values", claim)
                if claim == self.config.tenant_claim:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Access denied for this token's tenant.",
                    )
                raise _unauthorized(f"Token claim '{claim}' is missing or not allowed.")

        username = next(
            (str(claims[c]) for c in self.config.username_claims if claims.get(c)), None
        )
        if not username:
            raise _unauthorized("Token is valid but has no username claim.")
        tenant = (
            str(claims[self.config.tenant_claim])
            if self.config.tenant_claim and claims.get(self.config.tenant_claim)
            else None
        )
        return UserContext(
            username=username,
            issuer=iss_cfg.issuer,
            tenant=tenant,
            claims=claims,
            token=token,
        )


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


_authenticator: Authenticator | None = None


def init_auth() -> Authenticator:
    """Build the authenticator from env and run discovery. Blocking."""
    global _authenticator
    if _authenticator is None:
        auth = Authenticator(build_auth_config(settings))
        auth.discover()
        _authenticator = auth
    return _authenticator


def get_authenticator() -> Authenticator:
    if _authenticator is None:
        raise RuntimeError("Auth not initialised. Lifespan did not run.")
    return _authenticator


async def get_current_user(request: Request) -> UserContext:
    auth = get_authenticator()
    if not auth.config.enabled:
        return UserContext(username=ANONYMOUS)
    token = auth.extract_token(request)
    if not token:
        raise _unauthorized(
            f"Missing access token. Send it in one of: {', '.join(auth.config.headers)}."
        )
    # Signature verification (and an occasional JWKS fetch) is CPU/network work:
    # keep it off the event loop.
    user = await run_sync(auth.verify, token)
    logger.info("Authenticated user '%s' (issuer: %s)", user.username, user.issuer)
    return user
