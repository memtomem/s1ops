"""Check navigation in the checkout and the examples packaged with the source."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT = "https://github.com/memtomem/s1ops/blob/main/"


def test_guides_with_executable_examples_are_present():
    for name in ("CLI", "TRAINING"):
        assert (ROOT / "docs" / f"{name}.md").is_file()


def test_documentation_navigation():
    if not (ROOT / ".git").exists():
        pytest.skip("Full documentation is only available in the repository")
    docs = ROOT / "docs"
    pages = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "SECURITY.md", *docs.glob("*.md")]
    index = (docs / "README.md").read_text(encoding="utf-8")
    for page in docs.glob("*.md"):
        if page.name != "README.md":
            assert re.search(r"\]\(" + re.escape(page.name) + r"(?:#|\))", index), f"Unlisted guide: {page.name}"
    for page in pages:
        source = page.read_text(encoding="utf-8")
        assert len(re.findall(r"^```", source, re.M)) % 2 == 0, page
        prose = re.sub(r"^```.*?^```", "", source, flags=re.M | re.S)
        for link in re.findall(r"\]\(([^)\s]+)\)", prose):
            if page == ROOT / "README.md":
                # A public link to loopback sends readers to their own computer.
                assert urlsplit(link).hostname not in {"localhost", "127.0.0.1", "::1"}, link
            if link.startswith(PUBLIC_ROOT):
                link = link[len(PUBLIC_ROOT):]
                base = ROOT
            elif ":" in link:
                continue
            else:
                base = page.parent
            name, _, fragment = unquote(link).partition("#")
            target = (base / name).resolve() if name else page
            assert target.is_relative_to(ROOT) and target.is_file(), (page, link)
            if fragment and target.suffix == ".md":
                headings = re.findall(r"^#{1,6} +(.+)$", target.read_text(encoding="utf-8"), re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert fragment in anchors, (page, link)
