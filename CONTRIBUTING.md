# Contributing to s1ops

Thank you for your interest in contributing to s1ops!

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development Setup

```bash
# Fork the repository on GitHub, then clone your fork with its full history (the source check reads it)
git clone https://github.com/YOUR-NAME/s1ops.git
cd s1ops
git switch -c my-change

# Install (requires Python 3.11+ and uv; Node.js too, or the web page's renderer tests are skipped)
uv sync --all-extras

# Run tests: fully offline, no API keys (a few backend tests talk to an HTTP server on 127.0.0.1)
uv run pytest

# The linter CI runs: unused and undefined names, no style rules
uvx ruff@0.17.8 check

# The type checker CI runs, over the environment `uv sync` made
uvx mypy@2.5.0 --python-executable .venv/bin/python

# A seeded demo workspace to try the CLI and the web workbench on
uv run scripts/s1 demo examples/data
uv run scripts/s1 web --workspace examples/data --host 127.0.0.1 --port 8765
```

The suite needs macOS, Linux or WSL2. The type checker's settings are in
`pyproject.toml`, with the modules that do not pass yet: take a module off that list when you make it
pass, and add none. On a pull request CI
runs the source check described below, the linter, the type checker, the locked suite on Python 3.11–3.15, the browser tests, the
Docker image on AMD64 and ARM64, and `scripts/release_check.py` on the built wheel and sdist. A first
pull request may wait for a maintainer to approve its CI run.

## Adding a file

`scripts/community_guard.py` compares every commit of a pull request with a reviewed list of public
files, so CI fails on any new path until your branch lists it, best in the same commit. Add yours, and check:

| You add | Also change |
| --- | --- |
| Any file | `ADDITIONS` in `scripts/community_guard.py` |
| A document | A link in [the documentation index](docs/README.md) |
| A module in a new package folder | `include` for the sdist in `pyproject.toml`, and `.dockerignore` |
| A public name of the SDK | `_LAZY`, `__all__` and the `TYPE_CHECKING` block of `src/s1ops/__init__.py` |
| A part of a web page (`web/page/`, `web/monitor/`, `web/demo/`) | The surface's `parts.txt` |
| A dependency | `uv.lock`, and `scripts/community-requirements.txt` as [release checks](docs/COMMUNITY_RELEASE.md#sdk-and-docker-checks) export it |

Run `python3 -I scripts/community_guard.py` after you commit. It also refuses a few words that name
products outside this repository, and says which word, file and commit. It reads every commit, so
amend the commit rather than add another on top. `tests/test_public_tree.py`, part of the suite,
refuses local home directory paths in the files as they are now.

## Documentation

Start with the [documentation index](docs/README.md). Keep installation and the first demo in the root README.
Maintain CLI examples in [the walkthrough](docs/CLI.md) and the checkpoint recipe in [the training guide](docs/TRAINING.md).
After adding a document, follow [Adding a file](#adding-a-file).

## Workbench development

The web pages are single self-contained HTML files assembled from their modular parts under `web/`:
- `web/page/` (`web/page/parts.txt`) → `src/s1ops/web/static/index.html` (the workbench: shared design tokens, shell and component stylesheets, markup, core/view-state/chart/table/shell scripts, and one script file per view)
- `web/monitor/` (`web/monitor/parts.txt`) → `src/s1ops/web/static/monitor.html` (the local `DecisionStore` monitor)
- `web/demo/` (`web/demo/parts.txt`) → `demo/index.html` (the standalone Community demo; building updates `web/demo/head.html`'s inline `<script>` SHA-256 CSP hash, while `REVIEWED_HTML` in `scripts/pages_artifact.py` is updated manually after reviewing the assembled `demo/index.html`, as [release checks](docs/COMMUNITY_RELEASE.md#changing-the-demo) explain)

All three pages are in English and Korean: text goes through `uiText("English", "한국어")` in the
Workbench, and through the `korean` dictionary in the monitor and the demo. If you do not
write Korean, repeat the English and say so in the pull request, and a maintainer translates it. Edit the source part under `web/`, rebuild the pages, and commit both; `tests/test_web_page_build.py` fails when any assembled page differs from its sources:

```bash
python scripts/build_page.py           # write index.html, monitor.html, and demo/index.html
python scripts/build_page.py --check   # compare pages, demo CSP hash, and REVIEWED_HTML
```

The web workbench also has browser tests in `e2e/` (each view loads without script errors, the nav walks every tab by keyboard, a simulator request a newer one replaced is aborted, a promotion report shows under its checkpoint, and axe-core finds no serious accessibility issue in the light or dark theme). They need Playwright and axe-core, which the offline suite does not install, and run in their own CI workflow (`.github/workflows/e2e.yml`), which a release does not wait for:

```bash
uv sync --all-extras --group e2e
uv run playwright install chromium        # or S1_E2E_CHANNEL=chrome with Chrome installed
(cd e2e && npm ci)
uv run pytest e2e
```

That workflow also compares each view, in both themes, with a reference picture in `e2e/baseline/` (`e2e/test_visual.py`; the time a view loaded and the workspace's temporary folder are covered first). A picture depends on the fonts and browser that drew it, so the references are taken on that workflow's Linux runner and compared only there (`S1_E2E_VISUAL`); a local run skips them. After a change to how the page looks, run the E2E workflow by hand on the branch with `update_baseline` checked, download its `e2e-baseline` artifact, and commit its files into `e2e/baseline/`. Running that workflow needs write access: from a fork, leave
the pictures alone, say in the pull request that the change is visible, and a maintainer retakes them.

## Project Structure

- `src/s1ops/` — the package; `src/s1/` only re-exports it so `import s1` works.
- `src/s1ops/contracts/` — the data contracts every other module reads (questions, records, policies).
- `src/s1ops/cli.py` — every `s1` subcommand, in one argparse file.
- `src/s1ops/web/` — the local web workbench and monitor (`s1 web`); served pages are `web/static/index.html` and `web/static/monitor.html`, assembled from `web/page/` and `web/monitor/`.
- `tests/` — the suite; fixtures build their workspace with `s1ops.demo.generate_workspace` into `tmp_path`.
- [`docs/`](docs/README.md) — usage guides, release checks and design history.

## Pull Request Guidelines

1. Create a feature branch from `main`.
2. Keep changes focused: one feature or fix per pull request.
3. Add tests for new behavior. A new CLI argument needs `help=`; a user-facing failure is one
   `s1: <message>` line with the exit code listed in [CLI exit codes](docs/REFERENCE.md#cli-exit-codes).
4. Make sure `uv run pytest` passes.
5. Write a commit message that says why. `feat(web): ...` or `fix(registry): ...` is welcome.
   Put the note for users in the pull request: the changelog is written from it at release.
6. Sign the CLA on your first pull request (see below).

Features marked **beta** in [the stability policy](docs/REFERENCE.md#stability) can still change shape; if your change
touches one, say so in the pull request.

## Contributor License Agreement (CLA)

Before we can merge your first pull request, you need to sign the
[Contributor License Agreement](CLA.md). A bot asks on the pull request, and records your signature
when you reply with this sentence alone:

> I have read the CLA Document and I hereby sign the CLA

You only need to sign once per GitHub account. Every commit's author email has to belong to a GitHub
account, or the check cannot tell who signed.

The CLA is adapted from the Apache Software Foundation Individual Contributor License Agreement
with one additional section covering future licensing rights. This preserves DAPADA Inc.'s
ability to adopt different license terms for the Work in the future (for example, a
dual-licensing arrangement) without needing to re-collect consent from every contributor. The
CLA does not change the current license of the Work, which remains Apache License 2.0.

For questions about the CLA, contact contact@dapada.co.kr.

## Reporting Issues

Open an issue at https://github.com/memtomem/s1ops/issues with:
- Steps to reproduce
- Expected vs actual behavior
- Environment (OS, Python version, s1ops version)

Never paste item `state` text, API keys or a server's raw responses into an issue, and check any
record or metadata you attach for text copied from an item: s1ops identifies items without their
state text, and a bug report should too. A failing record can be described by its
`(dataset, item_id)` and `state_sha256`.

Security issues go to [SECURITY.md](SECURITY.md), not to a public issue.
