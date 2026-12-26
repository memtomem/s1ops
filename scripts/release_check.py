"""Release checks run by CI: version agreement, sdist manifest, installed-artifact smoke.

Usage:
    python scripts/release_check.py version [--ref refs/tags/vX.Y.Z]
    python scripts/release_check.py dist DIST_DIR

Standard library only, so it runs before the project's dependencies are installed.
Needs ``git`` and ``uv`` on PATH for ``dist``.
"""

from __future__ import annotations

import argparse
import ast
import re
import stat
import subprocess
import zipfile
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

if __package__:
    from .community_guard import Blocked, check_content
else:
    from community_guard import Blocked, check_content

ROOT = Path(__file__).resolve().parent.parent
TAG_REF = re.compile(r"refs/tags/v(\d+\.\d+\.\d+)")
# Hatch adds these to every sdist on top of the configured include list.
HATCH_FORCED = {".gitignore", "PKG-INFO"}
PACKAGE_DATA = ("s1ops/py.typed", "s1/py.typed")


class CheckError(Exception):
    pass


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _module_version() -> str:
    tree = ast.parse((ROOT / "src/s1ops/__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
            and isinstance(node.value, ast.Constant)
        ):
            return node.value.value
    raise CheckError("src/s1ops/__init__.py defines no literal __version__")


def check_version(ref: str | None) -> str:
    """Return the project version after checking pyproject, ``__version__`` and the tag agree."""
    version = _pyproject()["project"]["version"]
    module = _module_version()
    if module != version:
        raise CheckError(f"pyproject.toml version {version} != s1ops.__version__ {module}")
    if ref is not None:
        match = TAG_REF.fullmatch(ref)
        if match is None:
            raise CheckError(f"release must be dispatched on a tag ref refs/tags/vX.Y.Z, got {ref!r}")
        if match.group(1) != version:
            raise CheckError(f"tag {ref} does not match project version {version}")
    return version


def expected_sdist_files() -> set[str]:
    """Tracked files under the pyproject sdist include list, plus Hatch's forced files."""
    build = _pyproject().get("tool", {}).get("hatch", {}).get("build", {})
    include = build.get("targets", {}).get("sdist", {}).get("include")
    if not include:
        raise CheckError("pyproject.toml has no [tool.hatch.build.targets.sdist] include list")
    listed = _run(["git", "ls-files", "-z", "--", *include], ROOT)
    return set(filter(None, listed.split("\0"))) | HATCH_FORCED


def check_sdist_manifest(sdist: Path, version: str, expected: set[str]) -> None:
    """The sdist must hold exactly the expected files, as regular files under one prefix.

    Names are compared verbatim, so ``src/../CLAUDE.md`` is unexpected rather than
    normalised into the ``src`` tree.
    """
    prefix = f"s1ops-{version}/"
    names = set()
    with tarfile.open(sdist) as tar:
        for member in tar.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise CheckError(f"{sdist.name}: {member.name} is not a regular file")
            if not member.name.startswith(prefix):
                raise CheckError(f"{sdist.name}: member outside {prefix}: {member.name}")
            name = member.name[len(prefix):]
            if name in names:
                raise CheckError("Duplicate sdist entry")
            names.add(name)
    unexpected = sorted(names - expected)
    if unexpected:
        raise CheckError(f"{sdist.name}: unexpected files {unexpected}")
    missing = sorted(expected - names)
    if missing:
        raise CheckError(f"{sdist.name}: missing files {missing}")


def _run(cmd: list[str], cwd: Path) -> str:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise CheckError(f"{' '.join(cmd)} exited {result.returncode}:\n{result.stderr.strip()}")
    return result.stdout.strip()


_PROBE = """
import importlib.metadata, importlib.resources, importlib.util, s1, s1ops
for module in ("sklearn", "s1ops.web", "s1ops.cli", "s1ops.demo", "s1ops.registry", "fastapi", "uvicorn"):
    assert importlib.util.find_spec(module) is None, module
assert not importlib.metadata.distribution("s1ops").entry_points
assert s1.question_id(s1.NoulQuestion(instructions="Is this a request?")).startswith("q-")
assert s1.__version__ == s1ops.__version__ and s1.DecisionGate is s1ops.DecisionGate
row = s1.build_record(item_id="sample", question_id="q", primitive="noul", model_requested="m",
                      model_served="m", answer=dict(p=.7))
assert s1.sync_records("records.jsonl", [row, row]) == s1ops.SyncResult(1, 0, 1, 1)
assert s1ops.sync_records("records.jsonl", [dict(row, label=False)]).labels_filled == 1
assert s1.read_records("records.jsonl")[0].label is False
store = s1ops.DecisionStore("local")
assert store.import_file("records.jsonl").inserted == 1
assert store.report()["groups"][0]["accuracy"] == 0
ident = store.datasets()["items"][0]["id"]
call = store.logs(ident)["rows"][0]
assert store.trace(ident, call["id"])["total"] == 1
snapshot = s1ops.DecisionStore.backup("local", "copies")
assert s1ops.DecisionStore.verify_backup(snapshot)["attempted"] == 1
s1ops.DecisionStore.restore(snapshot, "restored")
assert s1ops.DecisionStore("restored").report() == store.report()
print(importlib.metadata.version("s1ops"))
print(s1ops.__file__)
for path in {data!r}:
    package, _, resource = path.partition("/")
    print(importlib.resources.files(package).joinpath(resource).is_file())
"""


def check_install(artifact: Path, version: str) -> None:
    """Install one built artifact into a fresh venv outside the checkout and probe it."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        venv = work / "venv"
        _run(["uv", "venv", "--quiet", "--python", sys.executable, str(venv)], work)
        python = venv / "bin" / "python"
        _run(["uv", "pip", "install", "--quiet", "--python", str(python), str(artifact)], work)
        for name in ("s1", "s1ops"):
            if (python.parent / name).exists():
                raise CheckError(f"{artifact.name}: unexpected CLI {name}")
        meta, location, *present = _run(
            [str(python), "-c", _PROBE.format(data=PACKAGE_DATA)], work
        ).splitlines()
        if meta != version:
            raise CheckError(f"{artifact.name}: installed metadata version {meta}")
        if not Path(location).resolve().is_relative_to(venv.resolve()):
            raise CheckError(f"{artifact.name}: s1ops imported from {location}, not the venv")
        absent = [p for p, ok in zip(PACKAGE_DATA, present) if ok != "True"]
        if absent:
            raise CheckError(f"{artifact.name}: installed package lacks {absent}")


def check_payloads(wheel: Path, sdist: Path, version: str, sources: set[str]) -> None:
    """The wheel and sdist must contain only the reviewed source bytes and build metadata."""
    prefix = f"s1ops-{version}.dist-info/"
    metadata = {prefix + name for name in (
        "METADATA", "WHEEL", "RECORD", "licenses/LICENSE",
    )}
    for source in sources:
        if source in {"src/s1ops/cli.py", "src/s1ops/registry.py", "src/s1ops/demo.py"} or source.startswith(
            ("src/s1ops/web/", "web/", "scripts/", "tests/", "e2e/", "demo/", "bench/")
        ):
            raise CheckError("Application files are not part of the SDK")
    files = {path[4:]: path for path in sources if path.startswith(("src/s1/", "src/s1ops/"))}

    def verify(data: bytes, path: str | None) -> None:
        try:
            check_content(data)
        except Blocked as exc:
            raise CheckError("Unexpected distribution content") from exc
        if path is not None and data != (ROOT / path).read_bytes():
            raise CheckError("Distribution content differs from checkout")

    with zipfile.ZipFile(wheel) as archive:
        entries = archive.infolist()
        if len(entries) != len(set(archive.namelist())) or set(archive.namelist()) != files.keys() | metadata:
            raise CheckError("Unexpected wheel inventory")
        for entry in entries:
            if stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG):
                raise CheckError("Wheel contains a non-regular entry")
            verify(archive.read(entry), files.get(entry.filename))
    with tarfile.open(sdist) as archive:
        for entry in archive.getmembers():
            if entry.isfile():
                name = entry.name.split("/", 1)[1]
                verify(archive.extractfile(entry).read(), None if name == "PKG-INFO" else name)


def check_dist(dist: Path) -> str:
    version = check_version(None)
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    expected = ([f"s1ops-{version}-py3-none-any.whl"], [f"s1ops-{version}.tar.gz"])
    if ([w.name for w in wheels], [s.name for s in sdists]) != expected:
        raise CheckError(f"{dist}: expected {expected}, found {[p.name for p in wheels + sdists]}")
    for entry in dist.iterdir():
        if entry.is_symlink() or not entry.is_file() or (entry not in wheels + sdists and entry.name != ".gitignore"):
            raise CheckError("Unexpected distribution directory entry")
    sources = expected_sdist_files()
    check_sdist_manifest(sdists[0], version, sources)
    check_payloads(wheels[0], sdists[0], version, sources)
    for artifact in (wheels[0], sdists[0]):
        check_install(artifact.resolve(), version)
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    version_cmd = sub.add_parser("version", help="check that the version declarations agree")
    version_cmd.add_argument("--ref", help="git ref the release was dispatched on")
    dist_cmd = sub.add_parser("dist", help="check built distributions")
    dist_cmd.add_argument("dist_dir", type=Path, help="directory holding the wheel and sdist")
    args = parser.parse_args(argv)
    try:
        if args.command == "version":
            version = check_version(args.ref)
        else:
            version = check_dist(args.dist_dir)
    except (CheckError, zipfile.BadZipFile, tarfile.TarError) as exc:
        print(f"release_check: {exc}", file=sys.stderr)
        return 1
    print(f"release_check: {args.command} ok ({version})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
