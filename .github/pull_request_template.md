## What and why

<!-- What changes, and why. If it fixes an issue, add "Closes #N". -->

## Release note

<!-- One or two sentences for users, or "none". Name anything that breaks an existing file, command or import. -->

## Checks

- [ ] `uv run pytest` passes, and new behavior has a test that fails without the change
- [ ] New files are listed in `scripts/community_guard.py` ([why](https://github.com/memtomem/s1ops/blob/main/CONTRIBUTING.md#adding-a-file))
- [ ] Edited `web/page/`? Ran `python scripts/build_page.py` and committed the page
- [ ] First pull request here? Reply with the sentence the CLA bot gives you
