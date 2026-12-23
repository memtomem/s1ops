"""Regression tests use synthetic blobs and never contact a remote."""
import io
import subprocess
import tarfile
import zipfile

import pytest

from scripts import community_guard as guard, release_check


def test_checks_side_history_even_after_removal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", *args],
            text=True,
        ).strip()

    git("init", "-q")
    source = tmp_path / "example.py"
    source.write_text("ok")
    git("add", ".")
    git("commit", "-qm", "baseline")
    monkeypatch.setattr(guard, "BASE", git("rev-parse", "HEAD"))
    source.write_text("reviewed change")
    git("commit", "-qam", "public")
    guard.inspect("HEAD")
    other = tmp_path / "unexpected.txt"
    other.write_text("data")
    git("add", ".")
    git("commit", "-qm", "unexpected addition")
    git("rm", "-q", other.name)
    git("commit", "-qm", "removed")
    with pytest.raises(guard.Blocked, match="inventory in commit .*'unexpected.txt'.*ADDITIONS"):
        guard.inspect("HEAD")
    # Content is named by file, commit, word and line, even when a later commit removed it.
    git("reset", "-q", "--hard", "HEAD~2")
    source.write_bytes(b"one\ntwo 1.0+" + b"private")
    git("commit", "-qam", "marker")
    source.write_text("clean")
    git("commit", "-qam", "clean")
    with pytest.raises(guard.Blocked, match=r"'example.py' in commit \w{7}: .*private' on line 2"):
        guard.inspect("HEAD")


@pytest.mark.parametrize("data", [b"1.2.3+" + b"private", b"Private :: " + b"Do Not Upload"])
def test_rejects_private_markers(data):
    with pytest.raises(guard.Blocked):
        guard.check_content(data)


@pytest.mark.parametrize("path", [
    "src/s1ops/cli.py", "src/s1ops/demo.py", "src/s1ops/registry.py",
    "src/s1ops/web/static/index.html", "scripts/container_demo.py", "bench/run.py",
])
def test_sdk_rejects_application_even_if_added_to_manifest(tmp_path, path):
    with pytest.raises(release_check.CheckError, match="Application files"):
        release_check.check_payloads(tmp_path / "test.whl", tmp_path / "test.tar.gz", "1.0.0", {path})


@pytest.mark.parametrize("variant", ["ok", "extra", "changed", "sdist", "metadata", "scripts"])
def test_payload_bytes_and_inventory(tmp_path, monkeypatch, variant):
    monkeypatch.setattr(release_check, "ROOT", tmp_path)
    source = "src/s1ops/example.py"
    path = tmp_path / source
    path.parent.mkdir(parents=True)
    path.write_bytes(b"public")
    wheel, sdist = tmp_path / "test.whl", tmp_path / "test.tar.gz"
    with zipfile.ZipFile(wheel, "w") as z:
        for name in ("METADATA", "WHEEL", "RECORD", "licenses/LICENSE"):
            data = b"Private :: " + b"Do Not Upload" if variant == "metadata" else b""
            z.writestr(f"s1ops-1.0.0.dist-info/{name}", data)
        z.writestr(source[4:], b"changed" if variant == "changed" else b"public")
        if variant == "scripts":
            z.writestr("s1ops-1.0.0.dist-info/entry_points.txt", "[console_scripts]\ns1 = s1ops.cli:main")
        if variant == "extra":
            z.writestr("s1ops/unreviewed.py", b"")
    with tarfile.open(sdist, "w:gz") as archive:
        entry = tarfile.TarInfo(f"s1ops-1.0.0/{source}")
        data = b"extra" if variant == "sdist" else b"public"
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
    args = wheel, sdist, "1.0.0", {source}
    if variant == "ok":
        release_check.check_payloads(*args)
    else:
        with pytest.raises(release_check.CheckError):
            release_check.check_payloads(*args)
