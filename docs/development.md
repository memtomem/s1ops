# Development

From a source checkout (the sdist includes the test suite), all tests run without API keys or calls to external services (a few backend tests talk to an HTTP server on `127.0.0.1`):

```bash
uv sync --all-extras
uv run pytest -v
```

The web workbench is one served file, `src/s1ops/web/static/index.html`, assembled from its parts in `web/page/` (the stylesheets, the markup, the shared script files (core, view state, chart and table kits, shell) and one script file per view, in the order `web/page/parts.txt` lists them). Edit a part, then rebuild the page and commit both; `tests/test_web_page_build.py` fails when the two differ:

```bash
python scripts/build_page.py           # write index.html from web/page/
python scripts/build_page.py --check   # compare only
```

The web workbench also has browser tests in `e2e/` (each view loads without script errors, the nav walks every tab by keyboard, a simulator request a newer one replaced is aborted, a promotion report shows under its checkpoint, and axe-core finds no serious accessibility issue in the light or dark theme). They need Playwright and axe-core, which the offline suite does not install, and run in their own CI workflow (`.github/workflows/e2e.yml`), which a release does not wait for:

```bash
uv sync --all-extras --group e2e
uv run playwright install chromium        # or S1_E2E_CHANNEL=chrome with Chrome installed
(cd e2e && npm ci)
uv run pytest e2e
```

That workflow also compares each view, in both themes, with a reference picture in `e2e/baseline/` (`e2e/test_visual.py`; the time a view loaded and the workspace's temporary folder are covered first). A picture depends on the fonts and browser that drew it, so the references are taken on that workflow's Linux runner and compared only there (`S1_E2E_VISUAL`); a local run skips them. After a change to how the page looks, run the E2E workflow by hand on the branch with `update_baseline` checked, download its `e2e-baseline` artifact, and commit its files into `e2e/baseline/`.
