"""The response headers every workbench answer carries, and the page's own content security policy.

Every response (a JSON answer, a refusal, a 500) says: do not sniff another type (`nosniff`), send no
`Referer` from the page, keep the page out of other sites' frames and windows, and, for anything that
is not the page, run nothing (`default-src 'none'`). The page's policy (`page_csp`) runs exactly the
one inline script it was built with, by its SHA-256, and talks to its own origin only, so a string a
view forgot to escape cannot run script or send what it reads anywhere: a second line of defence
behind `esc()`, never a reason to skip it. Styles stay `'unsafe-inline'` because views write `style`
attributes; images allow `blob:` and `data:` for the chart PNG download.

The policy is computed from the page as served, on each read, so it cannot drift from the script.
"""

from __future__ import annotations

import base64
import hashlib
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

API_CSP = "default-src 'none'; frame-ancestors 'none'"
"""The policy of every response but the page: nothing in it is a document that runs."""

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"content-security-policy", API_CSP.encode()),
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
)
"""On every response, in this order; a response that already names one (the page's own policy) keeps its own."""



class PageScriptError(ValueError):
    pass


def page_csp(html: str) -> str:
    """The page's policy: its one inline script by hash, its own origin for requests, nothing else.

    The page is one document with one inline `<script>` (`scripts/build_page.py`); anything else is a
    build error, refused here rather than served with a policy that would block it."""
    # Not an HTML parser: a page the browser could read another way is refused instead. The one
    # `<script>` opens and closes exactly so; no other `<script` appears anywhere (in any case, in SVG or
    # `<style>` text or a comment); the script holds no `<!--`, which changes how a browser finds its end;
    # and no comment is open where it starts. A false refusal is a build error, never a page whose hash
    # differs from the script the browser runs, or that runs a second one. (A lone script that does not run
    # at all, inside `<style>` text say, gets a policy naming it and is a broken page the e2e suite shows.)
    lower = html.lower()
    start, end = lower.find("<script"), lower.find("</script")
    if lower.count("<script") != 1 or lower.count("</script") != 1 or html[start : start + 8] != "<script>" or html[end : end + 9] != "</script>" or end < start:
        raise PageScriptError("the page must hold exactly one <script>...</script>, written so, and no other <script")
    script = html[start + 8 : end]
    before = html[:start]
    if "<!--" in script or before.rfind("<!--") > before.rfind("-->"):
        raise PageScriptError("the page's <script> must not hold a comment marker or start inside a comment")
    digest = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")
    return "; ".join([
        "default-src 'none'",
        f"script-src 'sha256-{digest}'",
        "style-src 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ])


def page_headers(html: str) -> dict[str, str]:
    """The headers the page's response sets itself; the rest are added on the way out."""
    return {"Content-Security-Policy": page_csp(html)}


def with_security_headers(headers: list[tuple[bytes, bytes]] | tuple[tuple[bytes, bytes], ...]) -> list[tuple[bytes, bytes]]:
    """`headers` and every one of `SECURITY_HEADERS` they do not already name, so applying it twice
    (the workspace app inside `s1 web --db`'s wrapper) adds nothing the second time."""
    out = list(headers)
    named = {k.lower() for k, _ in out}
    out.extend((k, v) for k, v in SECURITY_HEADERS if k not in named)
    return out


LOCAL_ONLY = (
    "s1 web answers only requests addressed to 127.0.0.1 or localhost: open it at http://127.0.0.1:PORT/, "
    "with the port you started or published, and without a proxy in between"
)


class LocalAuthority:
    """An ASGI wrapper that answers only a request addressed to this computer: one `Host` of
    `127.0.0.1` or `localhost` and no proxy header (`app._local_authority`), else 403 before the app
    reads anything. The workspace app has no sign-in, and under Docker it listens on every
    interface, so without this a page whose name was rebound to 127.0.0.1 could read the records'
    ids, labels and paths. The client's address is not checked: Docker's bridge changes it.
    It goes inside `SecurityHeaders`, so a refusal carries those headers too."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        from s1ops.web.app import _local_authority

        if scope["type"] == "http" and not _local_authority(HTTPConnection(scope)):
            await JSONResponse({"detail": LOCAL_ONLY}, 403, headers={"Cache-Control": "no-store"})(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await self.app(scope, receive, send)


class SecurityHeaders:
    """An ASGI wrapper that puts `SECURITY_HEADERS` on every HTTP response it passes. As the outermost
    callable it covers a 500 too; as a middleware of the app it covers every answer a route writes."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def secured(message: Message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": with_security_headers(message.get("headers", ()))}
            await send(message)

        await self.app(scope, receive, secured)
