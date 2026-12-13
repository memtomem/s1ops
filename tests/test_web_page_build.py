"""The served page is web/page/'s parts concatenated: the committed index.html must equal them."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_page import PAGE, SOURCES, BuildError, assemble, check, main


def _sources(tmp_path: Path, parts: dict[str, bytes], manifest: str | None = None) -> Path:
    root = tmp_path / "page"
    for name, data in parts.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (root / "parts.txt").write_text(manifest if manifest is not None else "".join(n + "\n" for n in parts))
    return root


def test_the_committed_page_is_its_sources_assembled() -> None:
    assert assemble() == PAGE.read_bytes()
    check()


def test_check_mode_exits_zero_on_the_committed_page(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--check"]) == 0
    assert "matches" in capsys.readouterr().out


def test_every_part_is_listed_once_and_exists() -> None:
    names = (SOURCES / "parts.txt").read_text(encoding="utf-8").split()
    assert len(names) == len(set(names))
    assert all((SOURCES / n).is_file() for n in names)


def test_parts_concatenate_in_manifest_order(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"b.html": b"second\n", "a.css": b"first\n"}, manifest="a.css\n\n# note\nb.html\n")
    assert assemble(root) == b"first\nsecond\n"


def test_a_part_must_end_with_a_newline(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"a.css": b"no newline", "b.html": b"x\n"})
    with pytest.raises(BuildError, match="must end with a newline"):
        assemble(root)


def test_an_unlisted_file_is_refused(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"a.css": b"x\n"})
    (root / "stray.js").write_bytes(b"y\n")
    with pytest.raises(BuildError, match="not in parts.txt: stray.js"):
        assemble(root)


def test_a_missing_or_repeated_or_escaping_part_is_refused(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"a.css": b"x\n"}, manifest="a.css\nmissing.js\n")
    with pytest.raises(BuildError, match="not a file"):
        assemble(root)
    (root / "parts.txt").write_text("a.css\na.css\n")
    with pytest.raises(BuildError, match="listed twice"):
        assemble(root)
    (root / "parts.txt").write_text("../a.css\n")
    with pytest.raises(BuildError, match="inside"):
        assemble(root)


def test_check_names_the_command_when_the_page_differs(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"a.css": b"x\n"})
    page = tmp_path / "index.html"
    page.write_bytes(b"y\n")
    with pytest.raises(BuildError, match="run `python scripts/build_page.py`"):
        check(root, page)
