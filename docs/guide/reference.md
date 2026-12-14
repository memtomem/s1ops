# Reference

## CLI Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Usage error, missing or malformed input, no matching groups, `lint check --strict` findings, policy fingerprint mismatch, ledger error, `s1 demo` target not new or empty |
| `2` | In-sample refusal: `s1 apply`, or `s1 drift` or `s1 export` with `--fit`, on an item the fit used (override with `--allow-in-sample`), or `--training-manifest` on an item the checkpoint trained on, or `s1 trainset record` on a data item its manifest does not list |
| `3` | `model_served` mismatch against the fit or policy (`s1 apply` without `--pass-through-unfitted`, `s1 gate`) |
| `4` | `s1 drift --fail-on-critical` found a `CRITICAL` question |

`s1 promote` exits with the code of the step that refused (`2` for a trained item or for calibrating on the evaluation fold, `3` for a `model_served` mismatch), and names the step. Errors print a single `s1: <message>` line on stderr; non-printable characters in it (a newline or an escape sequence inside an id or a path) are written escaped, as `\n` or `\x1b`, while printable text, non-ASCII included, is kept. When an input that another command produces is missing, the message names that command (for example `run \`s1 fit\` first`). Set `S1_DEBUG=1` to re-raise errors raised by the library, with their traceback; checks the CLI makes itself (a missing input file, an empty grades file) still print one line. A missing input path is an error everywhere, including `s1 ledger status`, except `s1 lint check`, which reports an unreadable questions file as a `JL000` finding in its normal (`--format json`) report.

## Stability

s1ops is beta (`0.x`). The CLI pipeline of [Getting Started](getting-started.md), the Python SDK and `DecisionGate`, and the formats of records, `fits.json` and `policy.json` change with a note: a change that breaks compatibility, or a file an older reader refuses, is named in the release notes of the version that makes it (the version bump's pull request).

These are **beta**: their commands, output and files can still change without such a note.

- **Project registry**: `s1 project`, its SQLite file, and `s1 web --db`, which serves every registered project from one workbench and adds, renames and removes projects from its list.
- **Fine-tuning helpers**: `s1 trainset export` / `record`, the training manifest and training-run record files, `--training-run`, and the workbench's Checkpoints view. `s1 policy tune --training-run` writes `trainrun_id` into each policy whose model a run record names, and a reader at 0.11.1 or earlier refuses a `policy.json` holding that field.
- **Langfuse label pull**: `s1 labelaudit pull`.
- **The web workbench**: `s1 web`, its views, and the `/api/*` routes they read.
