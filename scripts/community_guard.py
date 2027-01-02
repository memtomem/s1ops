#!/usr/bin/env python3
"""Review additions against the public tree, before transfer or packaging."""
from __future__ import annotations

import re
import subprocess
import sys


BASE = "579625b6f67faa3b1bc0266af7302decf2b63fc9"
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
    # The typed dictionaries the SDK reports are.
    "tests/test_report_types.py",
    "tests/test_web_bidi.py",
    ".github/CODEOWNERS",
    "src/s1ops/runtime/combined.py",
    "src/s1ops/improve/combiner.py",
    "tests/test_combine.py",
    "tests/test_combine_cli.py",
    "docs/COMBINE.md",
    "docs/CI.md",
    "src/s1ops/runtime/compiled.py",
    "src/s1ops/improve/compiler.py",
    "src/s1ops/improve/recipe.py",
    "tests/test_compiled.py",
    "tests/test_compiler.py",
    "tests/test_compile_cli.py",
    "docs/COMPILE.md",
    "tests/test_training_overlap.py",
    "tests/test_output_over_input.py",
    "tests/test_web_tune_python.py",
    "tests/test_records_from_rows.py",
    "src/s1ops/improve/tune.py",
    "tests/test_tune_policy.py",
    "tests/test_policy_validity.py",
    "CHANGELOG.md",
    ".github/workflows/container.yml",
    "scripts/monitor_soak.py",
    "tests/test_monitor_datasets.py",
    "src/s1ops/contracts/store.py",
    "src/s1ops/contracts/snapshots.py",
    "tests/test_store_recovery.py",
    "tests/test_store_sides.py",
    "src/s1ops/web/monitor.py",
    "src/s1ops/web/static/monitor.html",
    "tests/test_decision_store.py",
    "tests/test_monitor.py",
    "e2e/test_monitor_ui.py",
    "docs/MONITOR.md",
    "src/s1ops/contracts/collection.py",
    "tests/test_sync_records.py",
    "e2e/test_first_data.py",
    "src/s1ops/web/sharing.py",
    "web/page/js/sharing.js",
    "web/page/css/sharing.css",
    "tests/test_web_sharing.py",
    "e2e/test_sharing_ui.py",
    "src/s1ops/bridges/sharing.py",
    "tests/test_sharing.py",
    "docs/SHARING.md",
    "examples/collect.py",
    "examples/from_csv.py",
    "docs/YOUR_DATA_KO.md",
    "docs/YOUR_DATA.md",
    "src/s1ops/web/bridge.py",
    "tests/test_web_bridge.py",
    "Dockerfile",
    ".dockerignore",
    "scripts/s1",
    "scripts/container_demo.py",
    "scripts/container_smoke.py",
    "scripts/community-requirements.txt",
    "scripts/community_guard.py",
    "tests/test_community_guard.py",
    "docs/COMMUNITY_RELEASE.md",
    # v0.19.0 web A1 (PR #240): the workbench's security headers.
    "src/s1ops/web/security.py",
    "tests/test_web_security_headers.py",
    # v0.19.0 web A2: the page's failure banner, icon and version.
    "tests/test_web_page_failure.py",
    "tests/test_web_unread_policy.py",
    "tests/test_web_unread_fits.py",
    "tests/test_web_unread_slices_lint.py",
    "tests/test_web_unread_compare.py",
    "tests/test_web_unread_checkpoints.py",
    "docs/README.md",
    "docs/CERTIFY_COUNT.md",
    "docs/CLI.md",
    "docs/CONCEPTS.md",
    "docs/PROBES.md",
    "docs/PYTHON.md",
    "docs/REFERENCE.md",
    "docs/TRAINING.md",
    "docs/WORKBENCH.md",
    "docs/GETTING_STARTED_KO.md",
    "tests/test_documentation.py",
    "demo/index.html",
    "e2e/test_browser_demo.py",
    ".github/workflows/pages.yml",
    "scripts/pages_artifact.py",
    "e2e/test_pages_artifact.py",
    # v0.19.0 web A3: the workbench in narrow windows.
    "e2e/test_responsive.py",
    # v0.19.0 web D4: the page served with an ETag, 304 revalidation and gzip.
    "src/s1ops/web/page.py",
    "tests/test_web_page_cache.py",
    # `s1 policy check`: a compiled policy on held-out records.
    "src/s1ops/improve/holdout.py",
    "tests/test_policy_check.py",
    "scripts/measure_cp_selection.py",
    "tests/test_measure_cp_selection.py",
    "tests/test_issues_292_294.py",
    # Certified thresholds.
    "tests/test_certified_threshold.py",
    # `s1 policy sample` / `estimate`: the error of live automatic decisions, from a reviewed sample.
    "src/s1ops/improve/livecheck.py",
    "tests/test_policy_sample.py",
    # The label ranking's score rule and order.
    "tests/test_labelaudit_score.py",
    # The SDK on another platform, with NumPy outputs, and other first-use mistakes.
    "tests/test_sdk_first_hour.py",
    "src/s1/py.typed",
    # Repository operations: issue forms, the CLA check, dependency updates and the weekly run.
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/pull_request_template.md",
    ".github/dependabot.yml",
    ".github/cla-check.py",
    ".github/workflows/cla.yml",
    ".github/workflows/weekly.yml",
    "tests/test_cla_check.py",
    # The rules that /code-review follows in this repository.
    "REVIEW.md",
    # `s1 drift`'s Kolmogorov-Smirnov warning.
    "tests/test_drift_ks.py",
    # Exceptions that survive a worker process.
    "tests/test_error_pickling.py",
    # Messages in the words of who reads them.
    "tests/test_message_words.py",
    # The benchmark against other tools: outside the package, the sdist and the image.
    "bench/README.md",
    "bench/PROTOCOL.md",
    "bench/RESULTS.md",
    "bench/common.py",
    "bench/run.py",
    "bench/parts/accuracy.py",
    "bench/parts/drift.py",
    "bench/parts/labels.py",
    "bench/parts/thresholds.py",
    "bench/requirements-evidently.txt",
    "bench/requirements-main.txt",
    "bench/requirements-nannyml.txt",
    "tests/test_bench_smoke.py",
    # `s1 drift --calibrated`'s expected accuracy.
    "tests/test_drift_expected_accuracy.py",
    # `s1 drift`'s accuracy drop, from the reference side's labels.
    "src/s1ops/monitor/accuracy_drop.py",
    "tests/test_drift_accuracy_drop.py",
    # Isotonic fits and quadratic kappa without scikit-learn.
    "tests/test_isotonic_fit.py",
    # What `DecisionStore` raises.
    "tests/test_store_errors.py",
    # Modular web design system and multi-surface page sources (Workbench, Monitor, Demo).
    "web/page/css/tokens.css",
    "web/page/css/components.css",
    "web/monitor/parts.txt",
    "web/monitor/head.html",
    "web/monitor/css/tokens.css",
    "web/monitor/css/monitor.css",
    "web/monitor/body.html",
    "web/monitor/js/i18n.js",
    "web/monitor/js/monitor.js",
    "web/monitor/tail.html",
    "web/demo/parts.txt",
    "web/demo/head.html",
    "web/demo/css/tokens.css",
    "web/demo/css/demo.css",
    "web/demo/body.html",
    "web/demo/js/i18n.js",
    "web/demo/js/demo.js",
    "web/demo/tail.html",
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
