# Community release checks

[Documentation](README.md) · [Contributing](../CONTRIBUTING.md)

This page is for maintainers. CI runs the source check on every pull request. The hook below runs it
before a push from a maintainer's clone, and refuses to push to a fork.

## Release in this order

Readers follow the guides on `main`, so the guides name a version only once it can be installed and
pulled. `tests/test_documentation.py` holds them to one version, at or below the one in
`container.yml`, which is at or below the package's.

1. **Bump.** In a pull request, change `pyproject.toml`, `s1ops.__version__` and `uv.lock`, and write
   the [changelog](../CHANGELOG.md) entry from the merged pull requests' notes. Leave the version in the
   README, the guides and `container.yml` as it is. Merge when CI passes.
2. **Tag** the merge commit: `git tag -a vX.Y.Z -m "vX.Y.Z"`. It must be an annotated tag, since the
   container workflow checks the tag object. Push it.
3. **TestPyPI, then PyPI:** `gh workflow run release.yml --ref vX.Y.Z -f index=testpypi`, compare the
   hashes of both files with the workflow's `dist` artifact, and repeat with `index=pypi`.
4. **Docker archives.** From a clean clone of the tag, build each platform under the tag and with the
   labels the container workflow checks, and smoke-test both:

   ```bash
   (
   set -euo pipefail
   mkdir ../images  # a new folder: the command stops if it exists
   for arch in amd64 arm64; do
     docker buildx build --platform linux/$arch --provenance=false --sbom=false --load \
       --label org.opencontainers.image.source=https://github.com/memtomem/s1ops \
       --label org.opencontainers.image.version=X.Y.Z \
       --label org.opencontainers.image.revision="$(git rev-parse HEAD)" \
       -t s1ops-community:X.Y.Z-$arch .
     uv run --no-project python scripts/container_smoke.py s1ops-community:X.Y.Z-$arch
     docker save s1ops-community:X.Y.Z-$arch | gzip -n > ../images/s1ops-community-X.Y.Z-linux-$arch.tar.gz
   done
   cd ../images
   shasum -a 256 s1ops-community-X.Y.Z-linux-{amd64,arm64}.tar.gz > SHA256SUMS
   )
   ```

   Keep these files: a second build has other checksums.
5. **GitHub Release** `vX.Y.Z`, with both archives and `SHA256SUMS`.
6. **Pin the archives.** In a pull request, set `VERSION`, `RELEASE_TAG` (the tag object,
   `git rev-parse vX.Y.Z`), `RELEASE_COMMIT` (`git rev-parse 'vX.Y.Z^{commit}'`) and both checksum lines
   in `container.yml`. Merge it and run the workflow on `main`.
7. **Guides.** When its verify jobs pass, change the version in the README and the guides, and the
   digest in the README to the one in the workflow's summary, in one pull request. The changelog and
   notes on earlier versions keep theirs. The README's link to the installation and upgrade guide is
   to `main`, as its other links to the guides are: the guide of the tagged commit names the
   version before.

   `test_guides_name_one_published_version` holds four spellings in the README and `docs/` to one
   version (`s1ops-community:X.Y.Z`, `s1ops==X.Y.Z`, a `/s1ops/` link to `vX.Y.Z` and `` `s1 X.Y.Z` ``),
   and no test reads the rest. So read every line that
   `git grep -nF 0.30.0 -- README.md SECURITY.md docs ':!docs/COMMUNITY_RELEASE.md'` finds, with the
   sentence around it and in both languages, instead of replacing the number. 0.30.0 is the version
   the guides leave: at a later release, search for that one and rewrite this list for it.
   - A label of the current release takes the new number: the README's release link and
     "What's new", the archive file names of its offline commands, the tag in the links to
     `examples/` on `raw.githubusercontent.com`, and the version `GETTING_STARTED_KO.md` says it
     is written for.
   - `WORKBENCH.md`, "Upgrading from" and its Korean paragraph: add the version the guides leave to
     the versions upgraded from, and say whether the new one changes the monitor's store.
   - "Since 0.30.0" (in Korean, "0.30.0부터"), "New in 0.30.0", "0.29.0 or later", "0.28.0 and earlier", "Up to 0.27.0",
     "Up to 0.26.0", "0.25.0 and earlier" (or "or earlier") and "in 0.25.0 and after" say what a version did, and
     stay. So do both versions of a measured comparison ("0.26.0 → 0.27.0" in `REFERENCE.md`).
   - A sentence added since about what comes after 0.30.0 ("After 0.30.0") names the new version
     instead ("Since X.Y.Z"), and a note on what the 0.30.0 image shows or lists goes.

PyPI shows the README of the tagged commit. Its install command names no version, and its Docker
commands name the previous image, which stays available.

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

1. Edit the modular sources in `web/demo/` (never `demo/index.html` directly, which the build
   overwrites) and run `python scripts/build_page.py`. Review all assembled HTML, comments, styles
   and scripts in `demo/index.html` for public use. Keep synthetic data in the page. Do not add
   external resources, network calls or additional files to `demo/`.
2. `python scripts/build_page.py` updates `web/demo/head.html`'s CSP script hash from the exact
   UTF-8 bytes between the script tags, including line breaks, and leaves `REVIEWED_HTML` untouched.
   After reviewing the complete `demo/index.html`, run `shasum -a 256 demo/index.html`, update
   `REVIEWED_HTML` in [the packager](../scripts/pages_artifact.py) in the same PR, and verify with
   `python scripts/build_page.py --check`.
3. Run `uv run --locked --group e2e pytest e2e/test_pages_artifact.py e2e/test_browser_demo.py`
   with the browser dependencies installed. Confirm the deployed digest in the workflow log.

If a run fails before publication, the previous site stays in place. For a transient failure,
rerun the workflow for the current main commit. If the live comparison fails, check the published
site and the deployment log. To restore a known version, revert the demo and its digest together
through a reviewed PR.

### Publish the Docker images on GHCR

The manual [container workflow](../.github/workflows/container.yml) promotes the two
reviewed Docker archives from a published GitHub Release. For each version, review
the release commit and the SHA-256 of both files independently, update the values
listed in step 6 above, and merge the workflow through a pull request. Dispatch it
on main. It loads the archives without running them, pushes architecture-specific
tags and checks the combined version tag. It does not move a floating tag. A version
that is already published is not pushed again: the workflow then only verifies it, so
a run whose verification failed can be repeated.

For the first release, check visibility in the package settings. Verify both
platforms with an unauthenticated client before advertising the pull command.
