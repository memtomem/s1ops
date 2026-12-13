"""Assemble the web workbench page from its sources in web/page/.

Usage:
    python scripts/build_page.py            # write src/s1ops/web/static/index.html
    python scripts/build_page.py --check    # exit 1 if the committed page differs from its sources

The sources are slices of the one page, concatenated byte for byte in the order web/page/parts.txt
lists them, so the served file stays one document with one inline script (the server serves only
`/` and `/api/*`, and the tests load the script whole). Edit a part, then run this script and
commit both. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "web" / "page"
MANIFEST_NAME = "parts.txt"
PAGE = ROOT / "src" / "s1ops" / "web" / "static" / "index.html"
# A part's name: `/`-separated segments of letters, digits, `.`, `_` and `-`, none of them `.` or
# `..`, so a name means one file under the sources on every platform (no `\`, drive or `./`).
SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


class BuildError(Exception):
    pass


def part_names(manifest: Path) -> list[str]:
    """The parts in page order: one relative path a line; blank lines and `#` comments are skipped."""
    try:
        text = manifest.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise BuildError(f"{manifest}: not UTF-8 ({e.reason} at byte {e.start})") from None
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
        if i + 1 < len(names) and not data.endswith(b"\n"):
            raise BuildError(f"{path}: must end with a newline")
        chunks.append(data)
    return b"".join(chunks)


def check(sources: Path = SOURCES, page: Path = PAGE) -> None:
    if assemble(sources) != page.read_bytes():
        raise BuildError(f"{page} differs from its sources in {sources}: run `python scripts/build_page.py`")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the committed page with its sources; write nothing")
    args = parser.parse_args(argv)
    try:
        if args.check:
            check()
            print(f"{PAGE.relative_to(ROOT)} matches web/page/")
        else:
            PAGE.write_bytes(assemble())
            print(f"wrote {PAGE.relative_to(ROOT)}")
    except (BuildError, OSError) as e:
        print(f"build_page: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
