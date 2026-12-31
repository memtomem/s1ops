# Run the checks in CI

[Documentation](README.md) / [Repository](../README.md)

Two commands turn a report into an exit code, so a build can stop and a scheduled job can tell you:

| Command | Fails with | When |
| --- | --- | --- |
| `s1 policy check ... --require-budget` | `5` | a policy is not shown to keep its error budget on held-out labels |
| `s1 drift ... --fail-on-critical` | `4` | a question both files hold is `CRITICAL`: its answers moved far, its failure rate jumped, or its model changed. A higher escalation rate alone does not fail |

`--require-budget` is newer than 0.28.0. Both print the whole JSON report first. Any other
nonzero code is a check that could not run: [the exit codes](REFERENCE.md#cli-exit-codes) say why.

The report goes to the job's log, with question ids and model names, and an error can name an item. Anyone can
read the log of a public repository, so run these in a private one if those names are not public.

## Before a policy ships

Keep the policy, the records it was tuned on, the fit and a labeled held-out file in the
repository, or fetch them in a step before this one. s1ops writes no input text into records, but
option names, ids and fields your own program added are kept as they are, so read a file before you commit it.
This is a GitHub Actions job; the same `docker run` works in any CI. Write a release after 0.28.0 in place of `VERSION`.

```yaml
name: policy
on: pull_request
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - name: The policy keeps its error budget
        run: |
          docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/s1:/data:ro" ghcr.io/memtomem/s1ops-community:VERSION \
            s1 policy check holdout.jsonl --policy policy.json --tuned-on tuned_on.jsonl \
            --fit fits.json --require-budget
```

Leave out `--fit` for a policy tuned without `--use-calib`. The check compares the upper bound of
the error rate with the budget, not the rate itself, so a small file fails even when it holds few
errors: with a budget of 0.10, 29 accepted records without one error are the fewest that pass.

A pull request that can edit the held-out file or the policy's budget can also make this check
pass. Have a code owner review those files, or fetch the held-out file from a place the pull
request cannot write.

Do not tune again on the held-out file until it passes. It is then no longer held out.

## While the policy is live

Run drift on a schedule, with the records you tuned on as the reference and the recent ones
beside them. A failed scheduled workflow notifies through GitHub. The last step also posts to a
webhook you choose, such as a Slack one. It sends one fixed sentence and the link to the run, and
s1ops itself sends nothing.

```yaml
name: drift
on:
  schedule:
    - cron: "17 6 * * *"
permissions:
  contents: read
jobs:
  drift:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      # Put the recent records in s1/current.jsonl here.
      - name: Compare with the reference
        shell: bash  # so that a failure before the pipe counts
        run: |
          docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/s1:/data:ro" ghcr.io/memtomem/s1ops-community:0.28.0 \
            s1 drift reference.jsonl current.jsonl --fail-on-critical | tee drift.json
          jq -e '.summary.n_questions > 0' drift.json  # nothing to compare is not a pass
      - name: Tell the team
        if: failure()
        env:
          WEBHOOK: ${{ secrets.ALERT_WEBHOOK }}
          RUN: ${{ github.server_url }}/${{ github.repository }}/actions/runs/${{ github.run_id }}
        run: |
          curl --fail --silent --show-error -H 'Content-Type: application/json' \
            -d "{\"text\": \"The s1ops drift check failed: $RUN\"}" "$WEBHOOK"
```

Drift needs no labels, so it shows that the answers changed and not that they are wrong. To
measure the error of live decisions, [review a random sample](CLI.md#measure-the-error-of-live-decisions).
