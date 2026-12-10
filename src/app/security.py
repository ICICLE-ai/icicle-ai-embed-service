"""Deployment safety: request-size limits and startup configuration checks."""

from __future__ import annotations

import json
import logging
from urllib.parse import urlparse

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .settings import Settings

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class BodySizeLimitMiddleware:
    """Reject request bodies larger than `max_bytes` with 413, before parsing.

    Checks Content-Length up front and also counts streamed (chunked) bodies, so
    a client can't make the server buffer an arbitrarily large JSON document.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    if int(value) > self.max_bytes:
                        await self._reject(scope, send)
                        return
                except ValueError:
                    pass
                break

        received = 0
        too_large = False

        async def limited_receive() -> Message:
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    too_large = True
                    # End the body early; the app sees a truncated request and
                    # we replace its response below.
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        response_started = False

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if too_large:
                if not response_started:
                    response_started = True
                    await self._reject(scope, send)
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        await self.app(scope, limited_receive, guarded_send)

    async def _reject(self, scope: Scope, send: Send) -> None:
        message = f"Request body exceeds MAX_REQUEST_BYTES ({self.max_bytes} bytes)."
        if scope.get("path", "").startswith("/v2/"):
            payload = {
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "request_too_large",
                }
            }
        else:
            payload = {"detail": message}
        body = json.dumps(payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _plain_http_to_remote(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "http" and (parsed.hostname or "") not in _LOCAL_HOSTS


def check_startup_config(s: Settings) -> None:
    """Log (dev) or refuse (prod) risky combinations of settings.

    Auth-specific checks (e.g. prod without auth) live in auth.build_auth_config.
    """
    problems: list[str] = []

    if "*" in s.allowed_origins:
        msg = (
            'ALLOWED_ORIGINS contains "*": any website can call this API from a '
            "visitor's browser. List your front-end origins instead."
        )
        if s.auth_preset == "none":
            # Without auth, any page a user on your network visits could use the
            # service through their browser.
            problems.append(msg)
        else:
            # With bearer tokens a foreign site can't obtain the token, so this
            # is a hygiene issue rather than a hole.
            logger.warning("Security warning: %s", msg)
    if s.embed_backend == "remote":
        if s.remote_verify_tls.strip().lower() in ("false", "0", "no"):
            problems.append("REMOTE_VERIFY_TLS=false disables certificate checks to the model server.")
        if (s.remote_forward_auth or s.remote_api_key) and _plain_http_to_remote(s.remote_base_url):
            problems.append(
                "Credentials are sent to REMOTE_BASE_URL over plain http to a non-local "
                "host; use https or a private network."
            )
    if (
        s.mlflow_enabled
        and s.auth_preset != "none"
        and not s.mlflow_token
        and _plain_http_to_remote(s.mlflow_tracking_uri)
    ):
        problems.append(
            "MLflow would receive callers' access tokens over plain http to a non-local "
            "host; use https, a private network, or a dedicated MLFLOW_TOKEN."
        )

    if not problems:
        return
    if s.app_env == "prod":
        raise ValueError(
            "Unsafe configuration for APP_ENV=prod:\n- " + "\n- ".join(problems)
        )
    for p in problems:
        logger.warning("Security warning: %s", p)
