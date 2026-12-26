"""Each served page (index.html, monitor.html, demo/index.html) equals its modular sources in web/, with demo CSP and REVIEWED_HTML enforced."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_page import (
    DEMO_PAGE,
    DEMO_SOURCES,
    MONITOR_PAGE,
    MONITOR_SOURCES,
    PAGE,
    SOURCES,
    TARGETS,
    BuildError,
    assemble,
    check,
    check_demo_integrity,
    main,
    part_names,
    sync_demo_csp,
)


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
    names = part_names(SOURCES / "parts.txt")
    assert names and len(names) == len(set(names))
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
    with pytest.raises(BuildError, match="not a regular file"):
        assemble(root)
    (root / "parts.txt").write_text("a.css\na.css\n")
    with pytest.raises(BuildError, match="listed twice"):
        assemble(root)
    for name in ("../a.css", "./a.css", "/a.css", "sub//a.css", "sub\\a.css", "D:a.css", "a.css/"):
        (root / "parts.txt").write_text(name + "\n")
        with pytest.raises(BuildError, match="inside"):
            assemble(root)


def test_links_and_a_nested_manifest_name_are_not_parts_unless_listed(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"a.css": b"x\n"})
    (root / "sub").mkdir()
    (root / "sub" / "parts.txt").write_bytes(b"y\n")
    with pytest.raises(BuildError, match="not in parts.txt: sub/parts.txt"):
        assemble(root)
    (root / "sub" / "parts.txt").unlink()
    (root / "gone.js").symlink_to(tmp_path / "missing")
    with pytest.raises(BuildError, match="not in parts.txt: gone.js"):
        assemble(root)
    (root / "gone.js").unlink()
    outside = tmp_path / "outside.js"
    outside.write_bytes(b"z\n")
    (root / "out.js").symlink_to(outside)
    (root / "parts.txt").write_text("a.css\nout.js\n")
    with pytest.raises(BuildError, match="not a regular file"):
        assemble(root)


def test_a_manifest_that_is_not_utf8_is_a_build_error(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"a.css": b"x\n"})
    (root / "parts.txt").write_bytes(b"a.css\n\xff\n")
    with pytest.raises(BuildError, match="not UTF-8"):
        assemble(root)


def test_check_names_the_command_when_the_page_differs(tmp_path: Path) -> None:
    root = _sources(tmp_path, {"a.css": b"x\n"})
    page = tmp_path / "index.html"
    page.write_bytes(b"y\n")
    with pytest.raises(BuildError, match="run `python scripts/build_page.py`"):
        check(root, page)


@pytest.mark.parametrize(("sources", "page"), [
    (SOURCES, PAGE),
    (MONITOR_SOURCES, MONITOR_PAGE),
    (DEMO_SOURCES, DEMO_PAGE),
])
def test_every_surface_matches_its_modular_sources(sources: Path, page: Path) -> None:
    assert (sources, page) in TARGETS
    names = part_names(sources / "parts.txt")
    assert names and len(names) == len(set(names))
    assert all((sources / n).is_file() for n in names)
    assert assemble(sources) == page.read_bytes()
    check(sources, page)
    if page == DEMO_PAGE:
        check_demo_integrity(page)


def test_design_tokens_share_unified_surface_and_text_palette() -> None:
    import re

    def extract(path: Path) -> dict[str, list[str]]:
        text = path.read_text(encoding="utf-8")
        out: dict[str, list[str]] = {}
        for k, v in re.findall(r"--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\b", text):
            out.setdefault(k, [])
            if v.lower() not in out[k]:
                out[k].append(v.lower())
        return out

    wb = extract(SOURCES / "css" / "tokens.css")
    mon = extract(MONITOR_SOURCES / "css" / "tokens.css")
    dem = extract(DEMO_SOURCES / "css" / "tokens.css")
    assert wb["bg"] == mon["bg"] == dem["bg"]
    assert wb["bg-subtle"] == mon["bg-subtle"] == dem["bg-subtle"]
    assert wb["panel"] == mon["card"] == dem["card"]
    assert wb["text"] == mon["fg"] == dem["ink"]
    assert wb["muted"] == mon["muted"] == dem["muted"]
    assert wb["border"] == mon["line"] == dem["line"]
    assert wb["accent"] == mon["blue"] == dem["accent"]


def test_sync_demo_csp_updates_stale_hash_and_rejects_invalid_markup(tmp_path: Path) -> None:
    import base64
    import hashlib

    head = (
        '<!doctype html><head><meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; script-src 'sha256-AAAA';\"></head>\n"
    ).encode()
    body = b"<body><script>const x = 1;\n</script></body>\n"
    root = _sources(tmp_path, {"head.html": head, "body.html": body}, manifest="head.html\nbody.html\n")

    built = sync_demo_csp(root)
    want = base64.b64encode(hashlib.sha256(b"const x = 1;\n").digest()).decode("ascii")
    assert f"script-src 'sha256-{want}';".encode() in built
    assert (root / "head.html").read_bytes().count(want.encode()) == 1
    # A second run with no script change leaves head.html untouched.
    assert sync_demo_csp(root) == built

    # Missing CSP script-src hash token is refused.
    (root / "head.html").write_bytes(b"<!doctype html><head></head>\n")
    with pytest.raises(BuildError, match="missing script-src"):
        sync_demo_csp(root)

    # Zero, multiple, uppercase, or comment-ambiguous <script> blocks are refused.
    (root / "head.html").write_bytes(head)
    for bad_body in (
        b"<body>no script</body>\n",
        b"<body><script>a()</script><script>b()</script></body>\n",
        b"<body><SCRIPT>a()</SCRIPT></body>\n",
        b"<body><!--<script>a()</script>--></body>\n",
        b"<body><script><!-- a()</script></body>\n",
    ):
        (root / "body.html").write_bytes(bad_body)
        with pytest.raises(BuildError, match=r"expected exactly one <script>|<script> must not hold"):
            sync_demo_csp(root)


def test_check_demo_integrity_enforces_csp_and_manual_reviewed_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import base64
    import hashlib
    import scripts.build_page as bp

    script = b"const ok = true;\n"
    sha_b64 = base64.b64encode(hashlib.sha256(script).digest()).decode("ascii")
    head = (
        '<!doctype html><head><meta http-equiv="Content-Security-Policy" '
        f"content=\"default-src 'none'; script-src 'sha256-{sha_b64}';\"></head>\n"
    ).encode()
    body = b"<body><script>" + script + b"</script></body>\n"
    demo_src = _sources(tmp_path, {"head.html": head, "body.html": body}, manifest="head.html\nbody.html\n")
    demo_out = tmp_path / "demo_index.html"
    artifact_py = tmp_path / "pages_artifact.py"

    # Build writes demo_out without touching REVIEWED_HTML, printing a manual-review reminder.
    stale_digest = "0" * 64
    artifact_py.write_text(f'REVIEWED_HTML = "{stale_digest}"\n', encoding="utf-8")
    monkeypatch.setattr(bp, "DEMO_PAGE", demo_out)
    monkeypatch.setattr(bp, "PAGES_ARTIFACT", artifact_py)
    assert main([], targets=((demo_src, demo_out),)) == 0
    assert "note: review" in capsys.readouterr().out
    assert f'REVIEWED_HTML = "{stale_digest}"' in artifact_py.read_text(encoding="utf-8")

    # --check fails until REVIEWED_HTML is manually updated to match the reviewed output.
    with pytest.raises(BuildError, match="REVIEWED_HTML differs"):
        check_demo_integrity(demo_out, artifact_py)
    assert main(["--check"], targets=((demo_src, demo_out),)) == 1

    # Missing REVIEWED_HTML declaration (or missing artifact script) still reminds during build and fails --check.
    artifact_py.write_text("# no digest here\n", encoding="utf-8")
    assert main([], targets=((demo_src, demo_out),)) == 0
    assert "note: review" in capsys.readouterr().out
    with pytest.raises(BuildError, match="missing REVIEWED_HTML"):
        check_demo_integrity(demo_out, artifact_py)
    artifact_py.unlink()
    assert main([], targets=((demo_src, demo_out),)) == 0
    assert "note: review" in capsys.readouterr().out

    # Matching REVIEWED_HTML prints no reminder on build, passes --check, and a tampered CSP hash fails.
    reviewed = hashlib.sha256(demo_out.read_bytes()).hexdigest()
    artifact_py.write_text(f'REVIEWED_HTML = "{reviewed}"\n', encoding="utf-8")
    assert main([], targets=((demo_src, demo_out),)) == 0
    assert "note: review" not in capsys.readouterr().out
    check_demo_integrity(demo_out, artifact_py)
    assert main(["--check"], targets=((demo_src, demo_out),)) == 0

    tampered = demo_out.read_text(encoding="utf-8").replace(sha_b64, "AAAA")
    demo_out.write_text(tampered, encoding="utf-8")
    artifact_py.write_text(f'REVIEWED_HTML = "{hashlib.sha256(demo_out.read_bytes()).hexdigest()}"\n', encoding="utf-8")
    with pytest.raises(BuildError, match="Content-Security-Policy script hash differs"):
        check_demo_integrity(demo_out, artifact_py)


def test_missing_manifest_is_not_silently_skipped_by_main(tmp_path: Path) -> None:
    missing_src = tmp_path / "missing_surface"
    missing_src.mkdir()
    out = tmp_path / "out.html"
    out.write_bytes(b"")
    assert main(["--check"], targets=((missing_src, out),)) == 1
    assert main([], targets=((missing_src, out),)) == 1


def test_non_utf8_part_or_demo_file_is_a_build_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _sources(tmp_path, {"head.html": b"<head></head>\n", "body.html": b"<body>\xff</body>\n"})
    out = tmp_path / "demo.html"
    with pytest.raises(BuildError, match=r"body\.html: not UTF-8"):
        sync_demo_csp(root)
    assert main([], targets=((root, out),)) == 1
    assert "body.html: not UTF-8" in capsys.readouterr().err

    bad_demo = tmp_path / "bad_demo.html"
    bad_demo.write_bytes(b"<html>\xfe</html>\n")
    with pytest.raises(BuildError, match=r"bad_demo\.html: not UTF-8"):
        check_demo_integrity(bad_demo, tmp_path / "unused.py")
