#!/usr/bin/env python3
"""Review additions against the public tree, before transfer or packaging."""
from __future__ import annotations

import re
import subprocess
import sys


BASE = "72d95b806315d6fc269d4cdf2b66aafd5a31817b"
# Extend only after a source and distribution review. Never auto-discover new roots.
ADDITIONS = {
    "docs/USE_CASES_KO.md",
    "docs/TUTORIAL_LLM_ROUTING_KO.md",
    "docs/TUTORIAL_CERTIFY_KO.md",
    "docs/TUTORIAL_LIVE_REVIEW_KO.md",
    "docs/TUTORIAL_MODEL_SWAP_KO.md",
    "docs/TUTORIAL_COMPILE_SAVINGS_KO.md",
    "tests/test_tutorials.py",
    "src/s1ops/bridges/logprobs.py",
    "examples/from_logprobs.py",
    "tests/test_logprobs.py",
    "tests/test_sheet_review_id.py",
}
REMOTES = {
    "git@github.com:memtomem/s1ops.git",
    "https://github.com/memtomem/s1ops.git",
}
RESTRICTED = re.compile(
    rb"\b[T]eam\b|[+]private\b|Private :: Do Not [U]pload|"
    rb"\b(?:from|import)\s+[h]osted\b|[h]osted/|[/]api/team\b|[/]team\.js\b"
)


class Blocked(Exception):
    pass


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def tree(ref: str) -> dict[str, str]:
    result = {}
    for entry in git("ls-tree", "-rz", ref).split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            mode, kind, oid = meta.split()
            if mode not in (b"100644", b"100755") or kind != b"blob":
                raise Blocked("Only regular source files are eligible")
            result[path.decode()] = oid.decode()
    return result


def check_content(data: bytes) -> None:
    found = RESTRICTED.search(data)
    if found:
        line = data.count(b"\n", 0, found.start()) + 1
        raise Blocked(f"Non-Community content detected: {found.group().decode()!r} on line {line}")


def inspect(tip: str) -> None:
    commit = git("rev-parse", "--verify", f"{tip}^{{commit}}").strip().decode()
    git("merge-base", "--is-ancestor", BASE, commit)
    approved = set(tree(BASE)) | ADDITIONS
    seen = set()
    # Check side parents and deleted files too. Do not trust remote tracking refs.
    for rev in git("rev-list", commit, "--not", BASE).splitlines():
        files = tree(rev.decode())
        extra = sorted(files.keys() - approved)
        if extra:
            raise Blocked(
                f"Path outside the approved Community inventory in commit {rev.decode()[:7]}: {', '.join(map(repr, extra))}. "
                "Add a new public file to ADDITIONS in scripts/community_guard.py"
            )
        pending = set(files.values()) - seen
        path_of = {oid: path for path, oid in files.items()}
        if not pending:
            continue
        response = subprocess.run(
            ["git", "--no-replace-objects", "cat-file", "--batch"],
            input="".join(oid + "\n" for oid in sorted(pending)).encode(),
            capture_output=True, check=True,
        ).stdout
        pos = 0
        for oid in sorted(pending):
            end = response.index(b"\n", pos)
            name, kind, size = response[pos:end].split()
            if kind != b"blob" or name.decode() != oid:
                raise Blocked("Missing source object")
            pos = end + 1
            try:
                check_content(response[pos:pos + int(size)])
            except Blocked as err:
                raise Blocked(f"{path_of[oid]!r} in commit {rev.decode()[:7]}: {err}. Every commit is checked, so amend it out of the history") from None
            pos += int(size) + 1
        seen.update(pending)


def main() -> None:
    if len(sys.argv) == 1:
        inspect("HEAD")
        if git("status", "--porcelain", "--untracked-files=normal"):
            raise Blocked("Build from a clean checkout")
        return
    if len(sys.argv) != 3 or sys.argv[2] not in REMOTES:
        raise Blocked("Unrecognized repository")
    for line in sys.stdin:
        _, oid, _, _ = line.split()
        if oid.strip("0"):
            inspect(oid)


if __name__ == "__main__":
    try:
        main()
    except (Blocked, subprocess.CalledProcessError, ValueError) as err:
        sys.exit(f"Community check failed: {err}")
