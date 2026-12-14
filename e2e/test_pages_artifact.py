"""Tests for the same two-file archive used by the production Pages job."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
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


@pytest.mark.parametrize("case", [
    "current", "superseded", "private", "other-repo", "missing-tip",
    "bad-tip", "bad-run", "repo-api-error", "ref-api-error",
])
def test_pages_publication_gate(tmp_path, case):
    """Exercise the actual shared Bash step with local JSON in place of GitHub."""
    if not shutil.which("bash") or not shutil.which("jq"):
        pytest.skip("The Pages runner uses Bash and jq")
    workflow = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    gate = workflow.split("run: &check_tip |\n", 1)[1].split("\n      - ", 1)[0]
    assert "run: *check_tip" in workflow
    assert "if: needs.prepare.outputs.current == 'true'" in workflow
    assert "if: steps.tip.outputs.current == 'true'\n        id: publish" in workflow
    assert "if: steps.publish.outcome == 'success'" in workflow

    sha = "1" * 40
    tip = {"superseded": "2" * 40, "missing-tip": None, "bad-tip": "invalid"}.get(case, sha)
    repo = {"id": 999 if case == "other-repo" else 1432832980,
            "private": case == "private", "visibility": "private" if case == "private" else "public"}
    (tmp_path / "repo.json").write_text(json.dumps(repo))
    (tmp_path / "ref.json").write_text(json.dumps({"object": {"sha": tip}}))
    # Return valid-looking data even on error to ensure the command exit status is checked.
    stub = """
    gh() {
      [[ "$1" == api && "$3" == --jq ]] || return 2
      case "$2" in
        repos/memtomem/s1ops) file=repo ;;
        repos/memtomem/s1ops/git/ref/heads/main) file=ref ;;
        *) return 2 ;;
      esac
      jq -r "$4" "$file.json"
      [[ "$CASE" != "$file-api-error" ]]
    }
    """
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", stub + gate],
        cwd=tmp_path, capture_output=True, text=True,
        env={"PATH": os.environ["PATH"], "CASE": case, "GITHUB_SHA": "" if case == "bad-run" else sha,
             "GITHUB_OUTPUT": "output", "GITHUB_STEP_SUMMARY": "summary"},
    )
    output = tmp_path / "output"
    summary = tmp_path / "summary"
    if case in {"current", "superseded"}:
        assert result.returncode == 0, result.stderr
        assert output.read_text().strip() == ("current=true" if case == "current" else "current=false")
        if case == "superseded":
            assert sha in summary.read_text() and tip in summary.read_text()
        else:
            assert not summary.exists()
    else:
        assert result.returncode != 0
        assert not output.exists() and not summary.exists()
