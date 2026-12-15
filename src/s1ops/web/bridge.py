"""Opt-in authentication for a container published only on host loopback."""
from __future__ import annotations

import base64
import hmac
import os
from pathlib import Path
import re
import stat

from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_AUTHENTICATED = object()
DATA = Path("/data")


def authenticated(scope: Scope) -> bool:
    # A private marker, never an HTTP header or a rewritten peer address.
    return scope.get("s1ops.bridge") is _AUTHENTICATED


def within_data(path: str) -> bool:
    try:
        return Path(path).resolve().is_relative_to(DATA)
    except (ValueError, OSError, RuntimeError):
        return False


def read_key(path: str) -> bytes:
    """A separate, owner-only secret mount. Do not read FIFOs or follow symlinks."""
    if within_data(path):
        raise ValueError("Mount the bridge key outside /data")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise ValueError("Use a private regular file (mode 0600) for the bridge key")
            key = stream.read(67).removesuffix(b"\n")
    except OSError:
        raise ValueError("Cannot read the bridge key file") from None
    if not re.fullmatch(rb"[0-9a-f]{64}", key):
        raise ValueError("Generate a 32-byte bridge key with openssl rand -hex 32")
    return key


def _allowed(conn: HTTPConnection) -> bool:
    from s1ops.web.app import _local_authority

    if not _local_authority(conn) or conn.scope.get("root_path"):
        return False
    headers = conn.headers
    origin = headers.getlist("origin")
    site = headers.getlist("sec-fetch-site")
    expected = [f"{conn.scope['scheme']}://{headers['host']}"]
    if conn.scope["method"] not in ("GET", "HEAD"):
        # A cached browser login alone cannot authorize a cross-origin write.
        return origin == expected and site in ([], ["same-origin"])
    return origin in ([], expected) and site in ([], ["none"], ["same-origin"])


class BridgeAuth:
    """Gate all pages and APIs, including loopback callers inside the container."""

    def __init__(self, app: ASGIApp, key: bytes) -> None:
        self.app = app
        self._expected = base64.b64encode(b"s1ops:" + key)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return

        async def private(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "private, no-store"
            await send(message)

        if not _allowed(HTTPConnection(scope)):
            await JSONResponse({"detail": "Local origin required"}, 403)(scope, receive, private)
            return
        headers = scope["headers"]
        values = [v for k, v in headers if k.lower() == b"authorization"]
        scheme, _, value = values[0].partition(b" ") if len(values) == 1 else (b"", b"", b"")
        if scheme.lower() != b"basic" or not hmac.compare_digest(value, self._expected):
            await JSONResponse({"detail": "Sign in to this Workbench"}, 401, headers={
                "WWW-Authenticate": 'Basic realm="s1ops local Workbench"',
            })(scope, receive, private)
            return
        clean = [(k, v) for k, v in headers if k.lower() != b"authorization"]
        await self.app({**scope, "s1ops.bridge": _AUTHENTICATED, "headers": clean}, receive, private)
