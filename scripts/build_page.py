"""Assemble the web UI pages from their modular sources in web/.

Usage:
    python scripts/build_page.py            # build index.html, monitor.html, and demo/index.html
    python scripts/build_page.py --check    # exit 1 if any committed page or digest differs

The sources of each page are slices of the one document, concatenated byte for byte in the order its
parts.txt lists them, so each served file stays one self-contained document with one inline script.
Building syncs demo/index.html's inline script CSP hash, while REVIEWED_HTML in
scripts/pages_artifact.py remains a manual review gate checked by --check. Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "web" / "page"
MONITOR_SOURCES = ROOT / "web" / "monitor"
DEMO_SOURCES = ROOT / "web" / "demo"
MANIFEST_NAME = "parts.txt"
PAGE = ROOT / "src" / "s1ops" / "web" / "static" / "index.html"
MONITOR_PAGE = ROOT / "src" / "s1ops" / "web" / "static" / "monitor.html"
DEMO_PAGE = ROOT / "demo" / "index.html"
PAGES_ARTIFACT = ROOT / "scripts" / "pages_artifact.py"
TARGETS: tuple[tuple[Path, Path], ...] = (
    (SOURCES, PAGE),
    (MONITOR_SOURCES, MONITOR_PAGE),
    (DEMO_SOURCES, DEMO_PAGE),
)
# A part's name: `/`-separated segments of letters, digits, `.`, `_` and `-`, none of them `.` or
# `..`, so a name means one file under the sources on every platform (no `\`, drive or `./`).
SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
CSP_SHA_RE = re.compile(r"(script-src 'sha256-)([A-Za-z0-9+/=]+)(')")
REVIEWED_RE = re.compile(r'^(REVIEWED_HTML = ")([0-9a-f]{64})(")$', re.M)


class BuildError(Exception):
    pass


def _decode_utf8(data: bytes, where: Path) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise BuildError(f"{where}: not UTF-8 ({e.reason} at byte {e.start})") from None


def part_names(manifest: Path) -> list[str]:
    """The parts in page order: one relative path a line; blank lines and `#` comments are skipped."""
    text = _decode_utf8(manifest.read_bytes(), manifest)
    names = []
    for number, line in enumerate(text.splitlines(), start=1):
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        if not all(SEGMENT.fullmatch(s) and s not in (".", "..") for s in name.split("/")):
            raise BuildError(f"{manifest}: line {number}: a part is a path inside {manifest.parent} "
                             "of `/`-separated names (letters, digits, `.`, `_`, `-`)")
        if name in names:
            raise BuildError(f"{manifest}: line {number}: {name} is listed twice")
        names.append(name)
    return names


def _files(sources: Path) -> set[str]:
    """Every entry under the sources that is not a directory, links included, by its part name."""
    found = set()
    for p in sources.rglob("*"):
        if p.is_symlink() or not p.is_dir():
            found.add(p.relative_to(sources).as_posix())
    return found - {MANIFEST_NAME}


def assemble(sources: Path = SOURCES) -> bytes:
    """The page: every listed part's bytes, in order. Each part but the last ends with a newline."""
    names = part_names(sources / MANIFEST_NAME)
    unlisted = sorted(_files(sources) - set(names))
    if unlisted:
        raise BuildError(f"{sources}: not in {MANIFEST_NAME}: {', '.join(unlisted)}")
    chunks = []
    for i, name in enumerate(names):
        path = sources / name
        if path.is_symlink() or not path.is_file():
            raise BuildError(f"{path}: listed in {MANIFEST_NAME} but not a regular file")
        data = path.read_bytes()
        _decode_utf8(data, path)
        if i + 1 < len(names) and not data.endswith(b"\n"):
            raise BuildError(f"{path}: must end with a newline")
        chunks.append(data)
    return b"".join(chunks)


def _inline_script_sha256(html_bytes: bytes, where: Path) -> str:
    """Hash the page's one `<script>...</script>` using the same non-regex rule as `web.security.page_csp`."""
    html = _decode_utf8(html_bytes, where)
    lower = html.lower()
    start, end = lower.find("<script"), lower.find("</script")
    if (
        lower.count("<script") != 1
        or lower.count("</script") != 1
        or html[start : start + 8] != "<script>"
        or html[end : end + 9] != "</script>"
        or end < start
    ):
        raise BuildError(f"{where}: expected exactly one <script>...</script>, written so, and no other <script")
    script = html[start + 8 : end]
    before = html[:start]
    if "<!--" in script or before.rfind("<!--") > before.rfind("-->"):
        raise BuildError(f"{where}: <script> must not hold a comment marker or start inside a comment")
    return base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")


def sync_demo_csp(sources: Path = DEMO_SOURCES) -> bytes:
    """Ensure head.html carries the exact SHA-256 of the assembled demo inline script."""
    raw = assemble(sources)
    digest = _inline_script_sha256(raw, sources)
    head_path = sources / "head.html"
    head = _decode_utf8(head_path.read_bytes(), head_path)
    if not CSP_SHA_RE.search(head):
        raise BuildError(f"{head_path}: missing script-src 'sha256-...' in Content-Security-Policy")
    updated = CSP_SHA_RE.sub(rf"\g<1>{digest}\g<3>", head, count=1)
    if updated != head:
        head_path.write_bytes(updated.encode("utf-8"))
        raw = assemble(sources)
    return raw


def check(sources: Path = SOURCES, page: Path = PAGE) -> None:
    if assemble(sources) != page.read_bytes():
        raise BuildError(f"{page} differs from its sources in {sources}: run `python scripts/build_page.py`")


def _demo_review_stale(data: bytes, artifact_script: Path | None = None) -> bool:
    target = PAGES_ARTIFACT if artifact_script is None else artifact_script
    if not target.is_file():
        return False
    m = REVIEWED_RE.search(_decode_utf8(target.read_bytes(), target))
    return bool(m and m.group(2) != hashlib.sha256(data).hexdigest())


def check_demo_integrity(demo_page: Path | None = None, artifact_script: Path | None = None) -> None:
    target_page = DEMO_PAGE if demo_page is None else demo_page
    target_artifact = PAGES_ARTIFACT if artifact_script is None else artifact_script
    raw = target_page.read_bytes()
    digest = _inline_script_sha256(raw, target_page)
    html = _decode_utf8(raw, target_page)
    if f"script-src 'sha256-{digest}';" not in html:
        raise BuildError(f"{target_page}: Content-Security-Policy script hash differs from inline <script>")
    m = REVIEWED_RE.search(_decode_utf8(target_artifact.read_bytes(), target_artifact))
    if not m:
        raise BuildError(f"{target_artifact}: missing REVIEWED_HTML declaration")
    actual = hashlib.sha256(raw).hexdigest()
    if m.group(2) != actual:
        raise BuildError(
            f"{target_artifact}: REVIEWED_HTML differs from {target_page}; "
            "review the complete demo/index.html, then update REVIEWED_HTML manually"
        )


def main(argv: list[str] | None = None, targets: tuple[tuple[Path, Path], ...] = TARGETS) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare committed pages with their sources; write nothing")
    args = parser.parse_args(argv)
    try:
        for src, dst in targets:
            if args.check:
                check(src, dst)
                if dst == DEMO_PAGE:
                    check_demo_integrity(dst)
                rel_dst = dst.relative_to(ROOT) if dst.is_relative_to(ROOT) else dst
                rel_src = src.relative_to(ROOT) if src.is_relative_to(ROOT) else src
                print(f"{rel_dst} matches {rel_src}/")
            else:
                data = sync_demo_csp(src) if dst == DEMO_PAGE else assemble(src)
                dst.write_bytes(data)
                rel_dst = dst.relative_to(ROOT) if dst.is_relative_to(ROOT) else dst
                print(f"wrote {rel_dst}")
                if dst == DEMO_PAGE and _demo_review_stale(data):
                    rel_art = PAGES_ARTIFACT.relative_to(ROOT) if PAGES_ARTIFACT.is_relative_to(ROOT) else PAGES_ARTIFACT
                    print(f"note: review {rel_dst} and update REVIEWED_HTML in {rel_art} before --check")
    except (BuildError, OSError) as e:
        print(f"build_page: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
