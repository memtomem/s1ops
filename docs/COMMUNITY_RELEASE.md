# Community release checks

[Documentation](README.md) · [Contributing](../CONTRIBUTING.md)

Work from a fresh clone of the public repository. Keep development archives and local build outputs outside that checkout. Never copy a Git object store between products.

## Before pushing

Install the reviewed source check with `install -m 700 scripts/community_guard.py .git/hooks/pre-push` in a fresh standalone clone. Preserve any existing hook and integrate the check manually if needed. The hook checks every proposed commit since the reviewed public baseline, including side parents, deleted paths and tagged commits. It allows only the configured public destination. New file paths require a reviewed inventory update, including updating the installed hook. Use `python3 -I scripts/community_guard.py` on a clean checkout to run the check directly.

This is a local safety check. New clones do not inherit it, and CI cannot prevent an already completed push. Review all staged content, including changes in previously approved paths. Automated checks cannot classify arbitrary new business logic.

## Before publication

The manual release workflow is limited to this public repository and tags on commits already in main. Build from a clean checkout and a fresh dist directory. Run `uv build` and `uv run --no-project python scripts/release_check.py dist dist`. The checks compare the archive inventory and source bytes, then install and test both artifacts in temporary environments. Only the checked wheel and source archive enter the publication job. No registry credentials are needed to perform these checks.

## Browser demo

The [demo](https://memtomem.github.io/s1ops/) uses a separate GitHub Pages branch, `gh-pages`.
It contains only `index.html` (byte-for-byte from [demo/index.html](../demo/index.html)) and an empty
`.nojekyll`. Publish those two files from a reviewed Community commit with no source branch ancestry.
A package release or a push to `main` does not update the demo.

When changing JavaScript, update the SHA-256 in the HTML content security policy to match the exact
UTF-8 bytes between the script tags, including line breaks. Run `pytest e2e/test_browser_demo.py`
with the browser dependencies installed. Review the two-file inventory and compare the served HTML
with the source after deployment.
