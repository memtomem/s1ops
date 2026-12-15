# Community release checks

[Documentation](README.md) · [Contributing](../CONTRIBUTING.md)

Work from a fresh clone of the public repository. Keep development archives and local build outputs outside that checkout. Never copy a Git object store between products.

## Before pushing

Install the reviewed source check with `install -m 700 scripts/community_guard.py .git/hooks/pre-push` in a fresh standalone clone. Preserve any existing hook and integrate the check manually if needed. The hook checks every proposed commit since the reviewed public baseline, including side parents, deleted paths and tagged commits. It allows only the configured public destination. New file paths require a reviewed inventory update, including updating the installed hook. Use `python3 -I scripts/community_guard.py` on a clean checkout to run the check directly.

This is a local safety check. New clones do not inherit it, and CI cannot prevent an already completed push. Review all staged content, including changes in previously approved paths. Automated checks cannot classify arbitrary new business logic.

## Before publication

The manual release workflow is limited to this public repository and tags on commits already in main. Build from a clean checkout and a fresh dist directory. Run `uv build` and `uv run --no-project python scripts/release_check.py dist dist`. The checks compare the archive inventory and source bytes, then install and test both artifacts in temporary environments. Only the checked wheel and source archive enter the publication job. No registry credentials are needed to perform these checks.

### SDK and Docker checks

The Python wheel and source distribution contain the SDK. The fresh-install check rejects
application modules, CLI entry points and server dependencies. Keep the Docker build in a
clean checkout. CI verifies the dependency export, builds the image, compares its source
files with the checkout and starts the synthetic demo on an ephemeral local port.
The smoke test also imports a synthetic CSV into an authenticated monitor, restarts it
and checks the persisted report. No Docker image is pushed by this workflow.

```bash
uv export --locked --no-default-groups --group workbench --no-emit-project --no-annotate --no-header --format requirements-txt -o scripts/community-requirements.txt
docker build -t s1ops-community:ci .
uv run --no-project python scripts/container_smoke.py s1ops-community:ci
```

## Browser demo

[Community Pages](../.github/workflows/pages.yml) runs the existing CI and browser suites on
each push to `main`. Both must pass on the same commit before packaging. Pull requests run the
checks without deploying. Package releases keep their own workflow.

The [live demo](https://memtomem.github.io/s1ops/) uses the GitHub Actions publishing source.
The `github-pages` environment allows only the `main` branch. The old `gh-pages` branch is inactive.
A fresh read-only job checks the public history and creates a tar containing exactly the reviewed
[demo HTML](../demo/index.html) as `index.html` and an empty `.nojekyll`. The deployment job has
no checkout. It checks that the commit is still current, publishes the artifact from that run,
and compares the live response with the reviewed SHA-256.

The workflow checks the public repository identity and the current `main` commit before
packaging and again after waiting for the deployment lock. If `main` has advanced, the
older run skips publication and records both commits in its summary. Check the run for the
newer commit to confirm deployment. A failed API call, invalid commit ID or repository
visibility change still fails the job.

### Changing the demo

1. Review all HTML, comments, styles and scripts for public use. Keep synthetic data in the page.
   Do not add external resources, network calls or additional files to `demo/`.
2. If JavaScript changes, update the CSP script hash using the exact UTF-8 bytes between the
   script tags, including line breaks. After reviewing the complete file, run
   `shasum -a 256 demo/index.html` and update `REVIEWED_HTML` in
   [the packager](../scripts/pages_artifact.py) in the same PR.
3. Run `uv run --locked --group e2e pytest e2e/test_pages_artifact.py e2e/test_browser_demo.py`
   with the browser dependencies installed. Confirm the deployed digest in the workflow log.

If a run fails before publication, the previous site stays in place. For a transient failure,
rerun the workflow for the current main commit. If the live comparison fails, check the published
site and the deployment log. To restore a known version, revert the demo and its digest together
through a reviewed PR.

### Publish the Docker images on GHCR

The manual [container workflow](../.github/workflows/container.yml) promotes the two
reviewed Docker archives from a published GitHub Release. For each version, review
the release commit and the SHA-256 of both files independently, update the three
pins and the version, and merge the workflow through a pull request. Dispatch it
on main. It loads the archives without running them, pushes architecture-specific
tags and checks the combined version tag. It does not move a floating tag.

For the first release, check visibility in the package settings. Verify both
platforms with an unauthenticated client before advertising the pull command.
