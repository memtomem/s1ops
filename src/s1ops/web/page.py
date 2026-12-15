"""The workbench page as served: one strong ETag per encoding, revalidated on every load, and gzip.

The page is one file of a few hundred kilobytes that changes only with the package, so a browser keeps
it and asks each time whether it is still current (`Cache-Control: no-cache`); the answer is a 304 with
no body while the file is the same. A client that accepts gzip gets the page compressed (about a sixth
of its size). The API's responses are not touched: they are small, and each is computed per request.
"""

from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from starlette.responses import Response

from s1ops.web.security import page_headers

CACHE_CONTROL = "no-cache"


@dataclass(frozen=True)
class _Page:
    body: bytes
    gzipped: bytes
    tag: str
    headers: dict[str, str] = field(hash=False)


@lru_cache(maxsize=4)
def _load(path: str, mtime_ns: int, size: int, sharing: bool = False) -> _Page:
    """The page at `path` as it is now: read once per version of the file (its mtime and size)."""
    body = Path(path).read_bytes()
    if sharing:
        body = body.replace(b"<body>", b'<body data-sharing="enabled">', 1)
    # The policy hashes the script as the browser receives it: these bytes, decoded, no newline
    # translation.
    headers = page_headers(body.decode("utf-8"))
    # mtime=0: the same page compresses to the same bytes, so its ETag says the same thing.
    return _Page(body, gzip.compress(body, 9, mtime=0), hashlib.sha256(body).hexdigest()[:32], headers)


def accepts_gzip(accept_encoding: str | None) -> bool:
    """Whether an `Accept-Encoding` value takes gzip: named (or `*`) without `q=0`."""
    if not accept_encoding:
        return False
    wildcard = False
    for part in accept_encoding.split(","):
        name, _, params = part.strip().partition(";")
        name = name.strip().lower()
        if name not in ("gzip", "*"):
            continue
        q = 1.0
        for param in params.split(";"):
            key, _, value = param.strip().partition("=")
            if key.strip().lower() == "q":
                try:
                    q = float(value)
                except ValueError:
                    q = 0.0
        # A named coding takes precedence over the wildcard in either order.
        if name == "gzip":
            return 0.0 < q <= 1.0
        wildcard = 0.0 < q <= 1.0
    return wildcard


def _matches(if_none_match: str | None, etag: str) -> bool:
    """Whether an `If-None-Match` value names `etag` (weakly compared, as RFC 9110 has it here) or `*`."""
    if not if_none_match:
        return False
    for candidate in if_none_match.split(","):
        candidate = candidate.strip()
        if candidate == "*" or candidate.removeprefix("W/") == etag:
            return True
    return False


def page_response(path: Path, accept_encoding: str | None, if_none_match: str | None, *, sharing: bool = False) -> Response:
    """The page's response to one GET: 304 when the client holds this encoding of this version."""
    st = path.stat()
    page = _load(str(path), st.st_mtime_ns, st.st_size, sharing)
    gz = accepts_gzip(accept_encoding)
    etag = f'"{page.tag}-gz"' if gz else f'"{page.tag}"'
    # A browser merges 304 headers into its cached page. Preserve the page's script
    # hash here too, before the middleware supplies the API policy for other responses.
    headers = {**page.headers, "ETag": etag, "Cache-Control": CACHE_CONTROL, "Vary": "Accept-Encoding"}
    if _matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    if gz:
        headers["Content-Encoding"] = "gzip"
    return Response(page.gzipped if gz else page.body, media_type="text/html; charset=utf-8", headers=headers)
