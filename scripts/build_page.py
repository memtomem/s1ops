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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "web" / "page"
MANIFEST = SOURCES / "parts.txt"
PAGE = ROOT / "src" / "s1ops" / "web" / "static" / "index.html"


class BuildError(Exception):
    pass


def part_names(manifest: Path = MANIFEST) -> list[str]:
    """The parts in page order: one relative path a line; blank lines and `#` comments are skipped."""
    names = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise BuildError(f"{manifest}: line {number}: a part must be a path inside {manifest.parent}")
        names.append(name)
    if len(set(names)) != len(names):
        raise BuildError(f"{manifest}: a part is listed twice")
    return names


def assemble(sources: Path = SOURCES) -> bytes:
    """The page: every listed part's bytes, in order. Each part but the last ends with a newline."""
    names = part_names(sources / "parts.txt")
    listed = {Path(n) for n in names}
    on_disk = {p.relative_to(sources) for p in sources.rglob("*") if p.is_file() and p.name != "parts.txt"}
    unlisted = sorted(str(p) for p in on_disk - listed)
    if unlisted:
        raise BuildError(f"{sources}: not in parts.txt: {', '.join(unlisted)}")
    chunks = []
    for i, name in enumerate(names):
        path = sources / name
        if not path.is_file():
            raise BuildError(f"{path}: listed in parts.txt but not a file")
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
