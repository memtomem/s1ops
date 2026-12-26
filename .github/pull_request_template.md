## What and why

<!-- What changes, and why. If it fixes an issue, add "Closes #N". -->

## Release note

<!-- One or two sentences for users, or "none". Name anything that breaks an existing file, command or import. -->

## Checks

- [ ] `uv run pytest` passes, and new behavior has a test that fails without the change
- [ ] New files are listed in `scripts/community_guard.py` ([why](https://github.com/memtomem/s1ops/blob/main/CONTRIBUTING.md#adding-a-file))
- [ ] Edited `web/page/`, `web/monitor/` or `web/demo/`? Ran `python scripts/build_page.py`, committed the assembled page (and for `web/demo/`, reviewed `demo/index.html` and updated `REVIEWED_HTML` in `scripts/pages_artifact.py`), and checked `python scripts/build_page.py --check`
- [ ] First pull request here? Reply with the sentence the CLA bot gives you
