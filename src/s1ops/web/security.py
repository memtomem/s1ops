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
from html.parser import HTMLParser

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



class _Scripts(HTMLParser):
    """Every `<script>` element of a page, its attributes and its text as written. The standard parser
    knows the contexts a pattern does not: a comment, an attribute value, `<style>` text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.found: list[tuple[list[tuple[str, str | None]], list[str]]] = []
        self._open: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script":
            self._open = []
            self.found.append((attrs, self._open))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script":
            self.found.append((attrs, []))

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._open = None

    def handle_data(self, data: str) -> None:
        if self._open is not None:
            self._open.append(data)


class PageScriptError(ValueError):
    pass


def page_csp(html: str) -> str:
    """The page's policy: its one inline script by hash, its own origin for requests, nothing else.

    The page is one document with one inline `<script>` (`scripts/build_page.py`); anything else is a
    build error, refused here rather than served with a policy that would block it."""
    parser = _Scripts()
    parser.feed(html)
    parser.close()
    if len(parser.found) != 1 or parser.found[0][0]:
        raise PageScriptError(f"the page must hold exactly one inline <script> with no attributes, found {len(parser.found)}")
    script = "".join(parser.found[0][1])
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
