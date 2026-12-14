"""Tests for the same two-file archive used by the production Pages job."""
import io
from pathlib import Path
import tarfile

import pytest

from scripts import pages_artifact as pages


ROOT = Path(__file__).resolve().parents[1]


def test_pages_archive_matches_public_demo(tmp_path):
    archive = tmp_path / "artifact.tar"
    pages.build(ROOT, archive)
    with tarfile.open(archive, "r:") as bundle:
        assert sorted(bundle.getnames()) == [".nojekyll", "index.html"]
        assert all(entry.isfile() for entry in bundle)
        assert bundle.extractfile("index.html").read() == (ROOT / "demo/index.html").read_bytes()
        assert bundle.extractfile(".nojekyll").read() == b""
    with pytest.raises(FileExistsError):
        pages.build(ROOT, archive)


@pytest.mark.parametrize("case", ["hidden", "nested", "directory-link", "file-link", "hardlink", "comment"])
def test_pages_rejects_unreviewed_input(tmp_path, case):
    source = tmp_path / "demo"
    source.mkdir()
    original = (ROOT / "demo/index.html").read_bytes()
    index = source / "index.html"
    index.write_bytes(original)
    if case == "hidden":
        (source / ".draft").write_text("unpublished")
    elif case == "nested":
        (source / "docs").mkdir()
    elif case == "directory-link":
        source.rename(tmp_path / "elsewhere")
        source.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    elif case == "file-link":
        index.rename(tmp_path / "elsewhere")
        index.symlink_to(tmp_path / "elsewhere")
    elif case == "hardlink":
        (tmp_path / "other").hardlink_to(index)
    else:
        index.write_bytes(original + b"<!-- unpublished note -->")
    with pytest.raises(ValueError):
        pages.build(tmp_path, tmp_path / "artifact.tar")


@pytest.mark.parametrize("case", ["extra", "duplicate", "link", "modified", "traversal"])
def test_pages_rejects_malformed_archive(tmp_path, case):
    archive = tmp_path / "bad.tar"
    files = pages.reviewed_files(ROOT)
    with tarfile.open(archive, "w:") as bundle:
        for name, data in files.items():
            item = tarfile.TarInfo(name)
            if name == "index.html" and case == "modified":
                data = b"x" * len(data)
            if name == ".nojekyll" and case == "link":
                item.type = tarfile.SYMTYPE
                item.linkname = "index.html"
            item.size = len(data)
            bundle.addfile(item, io.BytesIO(data))
        extra = {"extra": "notes.md", "duplicate": "index.html", "traversal": "../index.html"}
        if case in extra:
            bundle.addfile(tarfile.TarInfo(extra[case]))
    with pytest.raises(ValueError):
        pages.verify(archive, files)
