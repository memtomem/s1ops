# Security Policy

## Reporting Vulnerabilities

Please report security issues via [GitHub private advisory](https://github.com/memtomem/s1ops/security/advisories/new)
or by email to **contact@dapada.co.kr**. Do NOT open public issues for vulnerabilities. We aim to
acknowledge security reports within 2 business days.

Tell us which version and which part (SDK, CLI, Workbench, monitor or image) is affected and how to
reproduce it, with synthetic data. We agree on a disclosure date with you and publish the advisory
with the fix. Reports about this repository, the `s1ops` package on PyPI, the
`s1ops-community` image and the browser demo are in scope. A model provider, Langfuse, or a service
that receives quality reports is not; report those to whoever runs them.

## Supported Versions

s1ops is beta (`0.x`). Only the latest published minor version receives security fixes, so upgrade
before reporting if you can. The [changelog](CHANGELOG.md) names it.

## Security Measures

### Item state text (`safe-v1`)

- The records, ledger entries, probe output and exports s1ops writes identify an item by
  `(dataset, item_id)` (records and exports also by `state_sha256`); s1ops adds no state text of
  its own to them. What a backend answers with, such as the model name it reports, is written as
  the backend sent it, so a server that echoes its input there puts that text in the record.
- Commands that copy input rows (`s1 apply`, `s1 labelaudit patch`) drop the row's top-level
  `state` key only: text you put under another key, or nested in metadata, is copied as it is. The
  ledger refuses a top-level `state` metadata key.
- A local states file is read by three commands only: `s1 probe` sends each state to the selected
  backend, and `s1 labelaudit sheet` and `s1 policy sample` write the reviewed items' state text
  into a review sheet, which is meant for a human reviewer.
- Backend errors carry an error code, never the server's text (a server may echo the state).

### Web workbench (`s1 web`)

Who can read what depends on how it was started:

| Mode | Sign-in | Answers | Can write |
| --- | --- | --- | --- |
| `s1 web`, `s1 web --demo` | none | since 0.26.0, requests addressed to `127.0.0.1` or `localhost`; up to 0.25.0, any request that reaches the port, but for the review sheet (below) | nothing |
| `s1 web --db` | none | in 0.25.0 and after, requests addressed to `127.0.0.1` or `localhost` from a loopback client | the project registry |
| `--bridge-key-file` | the bridge password | requests addressed to `127.0.0.1` or `localhost` that carry it | what the served app can: the registry with `--db`, and approved reports with `--sharing-config` |
| `--monitor` (needs the bridge) | the bridge password | the same | imports into the decision store |

- The default mode has no authentication. Since 0.26.0 it answers only a request whose one `Host` is `127.0.0.1` or
  `localhost` and that carries no proxy header, so a web page whose name was rebound to this computer
  cannot read a workspace. Another program on this computer, or a container that can reach the port,
  can still name `127.0.0.1` itself: keep Docker port mappings on 127.0.0.1, and use the authenticated
  bridge where other containers share the network.
- [Authenticated bridge mode](docs/WORKBENCH.md#authenticated-docker-bridge) requires a private
  random key for every request and a matching Origin on writes. Use only on a trusted local
  host and network. HTTP Basic has no transport encryption. Only mount reviewed directories.
- [Quality reports](docs/SHARING.md) are opt-in, scoped to one aggregate and destination.
  Keep the recipient access token separate from Docker login credentials.
- Outside authenticated bridge mode, `GET /api/sheet` (under `s1 web --sheet`), which carries state text, answers
  only a loopback client that names `127.0.0.1` or `localhost` as its `Host` and sends no proxy
  header (`Forwarded`, `Via`, `X-Real-IP`, `X-Forwarded-*`); `--sheet` refuses any other `--host`.
- Every server-derived string is escaped before it reaches the page's markup.

### Network

Explicit report delivery uses HTTPS. Plain HTTP is limited to 127.0.0.1 for local tests.

By default the SDK, the CLI and the Workbench send nothing: no telemetry and no update check. Two
features contact another computer.

- **Sharing**, once you configure a recipient. A preview is local. Sending, checking status, revoking,
  and in the Workbench reviewing the recipient's policy or your history, each contact the recipient when
  you ask for it. A schedule you approved in a Workbench started with `--sharing-config` then sends
  without asking again, after a restart too, until it expires or you revoke it.
- **A live probe**: `s1 probe` (`--backend systemone` / `openai`), or `run_batch` with a live backend, sends each
  item's state through that backend's SDK to the endpoint configured by `--base-url`, else `TYPESAFE_BASE_URL` /
  `OPENAI_BASE_URL`, else the SDK's own hosted default. The SDK's HTTP client may follow a redirect
  the server answers with. `s1 labelaudit pull` reads a Langfuse response you fetched yourself.
- Spend on a live backend is reserved before each request and settled after it, under a file lock;
  a measured cost above its reservation halts the run.

### Data handling

- No pickle, no YAML, no `eval`/`exec`, no subprocess.
- The CLI's error line escapes every non-printable character, so a path or id in it cannot move the
  terminal's cursor or reorder its text.

## Best Practices

- Keep states files, review sheets and their secret keys out of version control and out of issues.
- `s1 probe` takes no API key option: the live backends read the SDKs' environment variables
  (`TYPESAFE_API_KEY`, `OPENAI_API_KEY`). Keep them out of committed files.
- Review a sheet with `s1 web --sheet` on the machine that holds it; do not put the workbench
  behind a proxy.
