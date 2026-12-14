"""Create a GitHub Pages tar from the reviewed Community demo only."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import stat
import sys
import tarfile


# Review every byte, including markup and comments outside the CSP-pinned script.
REVIEWED_HTML = "3c20860a55d3198a8852d8b8190c0ec1d21bfd6da3bfaa180787eab105272609"


def reviewed_files(root: Path) -> dict[str, bytes]:
    directory = root / "demo"
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != {"index.html"}:
        raise ValueError("Expected an isolated demo directory containing only index.html")
    source = directory / "index.html"
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Demo must be a regular file without links")
    html = source.read_bytes()
    if hashlib.sha256(html).hexdigest() != REVIEWED_HTML:
        raise ValueError("Review the entire demo before updating its SHA-256")
    return {"index.html": html, ".nojekyll": b""}


def verify(archive: Path, expected: dict[str, bytes]) -> None:
    with tarfile.open(archive, "r:") as bundle:
        if sorted(bundle.getnames()) != sorted(expected):
            raise ValueError("Unexpected Pages archive inventory")
        for member in bundle:
            content = expected[member.name]
            if not member.isfile() or member.size != len(content):
                raise ValueError("Invalid Pages file type or size")
            if bundle.extractfile(member).read() != content:
                raise ValueError("Pages content mismatch")


def build(root: Path, archive: Path) -> None:
    files = reviewed_files(root)
    # Never recurse, follow links, copy a workspace, or consume another job's files.
    with tarfile.open(archive, "x:", format=tarfile.USTAR_FORMAT) as bundle:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    verify(archive, files)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1], Path(sys.argv[1]))
    print(f"digest={REVIEWED_HTML}")
