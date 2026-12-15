"""The page as served (`web/page.py`): a strong ETag per encoding, `no-cache` revalidation with a 304,
and gzip for a client that takes it, in both apps; the API is left as it was."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from s1ops import registry
from s1ops.demo import generate_workspace
from s1ops.web.app import STATIC_DIR, create_app
from s1ops.web.page import accepts_gzip, page_response
from s1ops.web.projects import create_projects_app

PAGE = (STATIC_DIR / "index.html").read_bytes()
LOCAL = {"Host": "127.0.0.1"}


@pytest.fixture()
def clients(tmp_path: Path):
    ws = tmp_path / "ws"
    generate_workspace(ws)
    db = str(tmp_path / "projects.db")
    registry.init_registry(db)
    registry.add_project(db, "demo", str(ws))
    workspace = TestClient(create_app(ws), base_url="http://127.0.0.1")
    projects = TestClient(create_projects_app(db), base_url="http://127.0.0.1", client=("127.0.0.1", 5000))
    return [(workspace, "/"), (projects, "/p/"), (projects, "/p/1/")]


def _get(client, path, **headers):
    # httpx would decode gzip itself: ask for the raw bytes.
    with client.stream("GET", path, headers={**LOCAL, **headers}) as r:
        return r, b"".join(r.iter_raw())


def test_the_page_is_gzipped_for_a_client_that_takes_it_and_plain_otherwise(clients) -> None:
    for client, path in clients:
        r, raw = _get(client, path, **{"Accept-Encoding": "gzip"})
        assert r.status_code == 200 and r.headers["content-encoding"] == "gzip"
        assert gzip.decompress(raw) == PAGE and len(raw) < len(PAGE) / 3
        plain, body = _get(client, path, **{"Accept-Encoding": "identity"})
        assert "content-encoding" not in plain.headers and body == PAGE
        refused, body = _get(client, path, **{"Accept-Encoding": "*, gzip;q=0", "If-None-Match": r.headers["etag"]})
        assert refused.status_code == 200 and "content-encoding" not in refused.headers and body == PAGE
        assert refused.headers["etag"] == plain.headers["etag"]
        for resp in (r, plain):
            assert resp.headers["cache-control"] == "no-cache"
            assert resp.headers["vary"] == "Accept-Encoding"
            assert resp.headers["content-type"] == "text/html; charset=utf-8"
            # The page's own policy and the rest of the security headers are still there.
            assert "script-src 'sha256-" in resp.headers["content-security-policy"]
            assert resp.headers["x-frame-options"] == "DENY"
        # One version, one tag per encoding.
        assert r.headers["etag"] == plain.headers["etag"][:-1] + '-gz"'


def test_a_client_holding_the_page_gets_a_304_without_a_body(clients) -> None:
    for client, path in clients:
        first, _ = _get(client, path, **{"Accept-Encoding": "gzip"})
        tag = first.headers["etag"]
        for sent in (tag, "W/" + tag, '"other", ' + tag, "*"):
            again, body = _get(client, path, **{"Accept-Encoding": "gzip", "If-None-Match": sent})
            assert again.status_code == 304 and body == b"", sent
            assert again.headers["etag"] == tag and again.headers["cache-control"] == "no-cache"
            assert "content-encoding" not in again.headers
        # The gzip tag does not stand for the plain page, nor another version's for this one.
        for sent, enc in ((tag, "identity"), ('"0123"', "gzip")):
            other, body = _get(client, path, **{"Accept-Encoding": enc, "If-None-Match": sent})
            assert other.status_code == 200 and body


@pytest.mark.parametrize("encoding", ["gzip", "identity"])
def test_revalidation_keeps_the_script_policy_of_the_cached_page(clients, encoding) -> None:
    for client, path in clients:
        first, _ = _get(client, path, **{"Accept-Encoding": encoding})
        again, body = _get(client, path, **{"Accept-Encoding": encoding, "If-None-Match": first.headers["etag"]})
        assert again.status_code == 304 and not body
        assert "script-src 'sha256-" in first.headers["content-security-policy"]
        for header in ("content-security-policy", "x-frame-options", "vary", "etag", "cache-control"):
            assert again.headers.get_list(header) == first.headers.get_list(header), (path, header)


def test_a_new_page_file_gets_a_new_tag(tmp_path: Path) -> None:
    page = tmp_path / "index.html"
    page.write_bytes(PAGE)
    before = page_response(page, None, None).headers["etag"]
    page.write_bytes(PAGE.replace(b"<title>", b"<title>x", 1))
    after = page_response(page, None, None)
    assert after.headers["etag"] != before and after.body.startswith(PAGE[:20])
    assert page_response(page, None, before).status_code == 200


@pytest.mark.parametrize(
    "value, takes",
    [
        (None, False), ("", False), ("gzip", True), ("GZIP", True), ("deflate, gzip;q=0.5", True),
        ("gzip;q=0", False), ("gzip; q=0.0", False), ("br", False), ("*", True), ("*;q=0", False),
        ("*;q=1, gzip;q=0", False), ("gzip;q=0, *", False),
        ("*;q=0, gzip;q=0.5", True), ("gzip;q=2", False),
        ("gzip;q=bogus", False), ("x-gzip", False),
    ],
)
def test_accept_encoding_is_read_with_its_weights(value, takes) -> None:
    assert accepts_gzip(value) is takes


def test_the_api_is_not_compressed_or_cached(clients) -> None:
    client, _ = clients[0]
    r = client.get("/api/overview", headers={**LOCAL, "Accept-Encoding": "gzip"})
    assert r.status_code == 200
    assert "content-encoding" not in r.headers and "etag" not in r.headers
