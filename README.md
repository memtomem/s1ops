# s1ops

[공식 웹사이트 (한국어)](https://memtomem.com/ko/s1ops/) · [Official website (English)](https://memtomem.com/s1ops/)

[Python SDK 문서 (한국어)](https://memtomem.com/ko/developers/s1ops/) · [Python SDK docs (English)](https://memtomem.com/developers/s1ops/)

[PyPI](https://pypi.org/project/s1ops/) · [Documentation](https://github.com/memtomem/s1ops/blob/main/docs/README.md) · [Contributing](https://github.com/memtomem/s1ops/blob/main/CONTRIBUTING.md) · [Apache 2.0](https://github.com/memtomem/s1ops/blob/main/LICENSE)

**s1ops is an LLMOps toolkit for System 1 models.** It helps you decide which
predictions to automate and which to send for a second look.

| Role | What it does | Example from a support inbox |
| --- | --- | --- |
| **System 1** | Makes a fast prediction with a confidence score. | Suggests a queue for each ticket. |
| **System 2** | Examines uncertain cases in more depth. | A reasoning model checks the conversation and order history, or a person reviews the ticket. |

For binary decisions, multiple choices and ordered ratings, s1ops compares
confidence with accuracy, tests routing rules on labeled examples and tracks drift. Your application uses the SDK's `DecisionGate` result
to act on the prediction or call System 2. You choose the reviewer.

**[Try the interactive Community demo](https://memtomem.github.io/s1ops/)** · English or Korean · No install or sign-in.

Switch from **Balanced** to **Strict**. On 1,200 synthetic tickets, automatic routing
errors drop from **71 to 4**, while **551 more tickets** need review.
[Walk through the trade-off](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md#compare-two-routing-policies)
or [learn how System 1 and System 2 work together](https://github.com/memtomem/s1ops/blob/main/docs/CONCEPTS.md#system-1-and-system-2).

Full workbench screenshots · [Overview](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/overview-light.png) · [Calibration](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/calib-light.png) · [Drift](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/drift-light.png)

## Quickstart

Choose the [browser demo](https://memtomem.github.io/s1ops/) for a preview,
run the full Workbench below, or [analyze an SDK batch](#from-sdk-to-first-analysis).
Neither local walkthrough requires a repository checkout or an API key.

### Workbench and CLI in Docker

Start a temporary workspace with Docker. The public [Community 0.25.0 release](https://github.com/memtomem/s1ops/releases/tag/v0.25.0) runs on Linux AMD64 and ARM64. Docker selects the matching image automatically. No sign-in is required.

아래 명령으로 로그인 없이 Workbench를 실행하세요. Docker가 AMD64 또는 ARM64 이미지를 자동으로 선택합니다. 같은 컴퓨터에서 `http://127.0.0.1:28765/?lang=ko`를 열면 한국어로 시작합니다.

```bash
docker run --rm -p 127.0.0.1:28765:8765 ghcr.io/memtomem/s1ops-community:0.25.0
```

[What's new in 0.25.0](https://github.com/memtomem/s1ops/blob/main/CHANGELOG.md) · [한국어 설치 및 업그레이드](https://github.com/memtomem/s1ops/blob/v0.25.0/docs/WORKBENCH.md#install-0250)

Once the server starts, open `http://127.0.0.1:28765/` on the same computer.
The container logs show its internal port 8765. If the host port is busy, change 28765 in both the command and the URL.
Explore **Calibration**, **Simulator**, **Drift** and **Blind review** with
synthetic data. Practice answers reset on reload. Press Ctrl+C to stop.
Keep the port bound to loopback because this demo has no sign-in.

To check the CLI version, run
`docker run --rm ghcr.io/memtomem/s1ops-community:0.25.0 s1 --version`.
It should print `s1 0.25.0`.

For a reproducible deployment on either platform, replace the tagged image in the command above with
`ghcr.io/memtomem/s1ops-community@sha256:940d3cf156c3b309bcde97f7cc84187c223fcc903d494e049502932998efe235`.

For offline use, download the [AMD64 or ARM64 archive and SHA256SUMS](https://github.com/memtomem/s1ops/releases/tag/v0.25.0)
into one folder. Check the archive, load it and give it the name the guides use. On an ARM64 computer such as an Apple silicon Mac:

```bash
grep arm64 SHA256SUMS | shasum -a 256 -c - &&
  docker load -i s1ops-community-0.25.0-linux-arm64.tar.gz &&
  docker tag s1ops-community:0.25.0-arm64 ghcr.io/memtomem/s1ops-community:0.25.0
```

On an AMD64 computer, write `amd64` in place of `arm64`.

### From SDK to first analysis

Run these steps in the same terminal in a fresh directory on macOS or Linux.
Python 3.11+ is enough to collect decisions (check `python3 --version`: the one that comes with macOS is older). Start Docker for step 3.
On Windows, use a WSL2 terminal: `sync_records` needs a POSIX filesystem. Without Docker you can still
run the browser demo and steps 1 and 2; the Workbench and the `s1` commands are in the image only.

**1. Install the Python SDK from PyPI.**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install s1ops==0.25.0
```

Starting with 0.20.0, pip installs the SDK only. Both `import s1` and
`import s1ops` work. Run the `s1` and `s1ops` commands through Docker.

**2. Write 300 synthetic refund predictions and their known labels.**

```bash
python - <<'PY'
import random
from pathlib import Path
import s1ops as s1

workspace = Path("s1-data/refunds")
workspace.mkdir(parents=True, exist_ok=True)
question = s1.NoulQuestion(instructions="Does the customer ask for a refund?")
rng = random.Random(6)
rows = []
for i in range(300):
    confidence = round(0.5 + 0.49 * rng.random() ** 0.35, 2)  # most answers are confident
    correct = rng.random() < confidence ** 2                # right less often than it claims
    says_yes = rng.random() < 0.5
    rows.append(s1.build_record(
        dataset="refunds", item_id=f"ticket-{i}", question_id=s1.question_id(question),
        primitive="noul", model_requested="refund-v1", model_served="refund-v1",
        answer={"p": confidence if says_yes else round(1 - confidence, 2)},
        label=says_yes == correct, latency_ms=60 + i,
    ))
print(s1.sync_records(workspace / "records.jsonl", rows))
PY
```

The first run inserts 300 decisions. Run it again to confirm the same IDs leave
all 300 unchanged. The seed is fixed, so everyone gets the same records. In your application, use a stable ID for each decision and
[fill in labels later](https://github.com/memtomem/s1ops/blob/main/docs/PYTHON.md#sync-a-batch-and-add-labels-later)
when the outcome becomes known.

**3. Mount just the data directory read-only and start Workbench.**

```bash
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8775:8765 \
  -v "$PWD/s1-data/refunds:/data:ro" \
  ghcr.io/memtomem/s1ops-community:0.25.0 \
  s1 web --workspace /data --host 0.0.0.0 --port 8765
```

Open `http://127.0.0.1:8775/`. Under **Decision quality**, check for **300 answered**,
**0 awaiting labels** and **75.3%** raw accuracy. The model reports about 86% confidence
on average, so **Calibration** marks it **Miscalibrated (over-confident)**.
[Try three confidence thresholds](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md#test-the-refund-example)
to cut the wrong automatic answers from 74 to 13 by sending more cases to System 2. After adding new IDs, press **Refresh**. Ctrl+C
stops the server. Your records remain in `s1-data/refunds/records.jsonl`.

### Monitor a growing dataset

[Run the live quality monitor](https://github.com/memtomem/s1ops/blob/main/docs/MONITOR.md)
to import CSV or JSONL, track new decisions every two seconds and export a CSV or JSON
report. Use `s1ops.DecisionStore` from the matching SDK for large files and ongoing
batches. Open **Connect data**, choose a dataset and use **Analysis & logs** to
[compare periods](https://github.com/memtomem/s1ops/blob/main/docs/MONITOR.md#compare-periods-in-workbench)
and drill into confidence bands. [Explore logs and traces](https://github.com/memtomem/s1ops/blob/main/docs/MONITOR.md#investigate-one-dataset)
by dataset, error code and latency. The writable monitor requires an authenticated
local workspace. [Back up, verify and restore an existing monitor](https://github.com/memtomem/s1ops/blob/main/docs/MONITOR.md#upgrade-a-local-monitor).

### Keep a workspace

These commands use a dedicated data directory on macOS or Linux. Only mount data you
want the process to read. The CLI creates a new sample and the Workbench reads it.

```bash
mkdir -p s1-data
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/s1-data:/data" ghcr.io/memtomem/s1ops-community:0.25.0 s1 demo s1-demo
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:28765:8765 -v "$PWD/s1-data:/data:ro" ghcr.io/memtomem/s1ops-community:0.25.0 s1 web --workspace /data/s1-demo --host 0.0.0.0 --port 8765
```

Open `http://127.0.0.1:28765/`. The server listens on the container interface. Docker publishes the port only on the
host's loopback address. For real review sheets and project management, follow the
[authenticated Docker bridge guide](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md#authenticated-docker-bridge).
[Accumulate SDK records and preview optional sharing](https://github.com/memtomem/s1ops/blob/main/docs/SHARING.md).
Sharing defaults to off. In a configured Workbench, preview six counts and approve
one report or opt into scheduled updates. Revoke from Overview at any time.

## Where to go next

| Task | Guide |
| --- | --- |
| Follow a beginner guide in Korean (한국어 입문 가이드) | [Getting started](https://github.com/memtomem/s1ops/blob/main/docs/GETTING_STARTED_KO.md) |
| Fit a calibrator and test a routing policy | [CLI walkthrough](https://github.com/memtomem/s1ops/blob/main/docs/CLI.md) |
| Measure how often live automatic decisions are wrong | [Review a random sample](https://github.com/memtomem/s1ops/blob/main/docs/CLI.md#measure-the-error-of-live-decisions) |
| Look up Python SDK classes and methods | [API reference (English)](https://memtomem.com/developers/s1ops/api/) · [API 레퍼런스 (한국어)](https://memtomem.com/ko/developers/s1ops/api/) |
| Load my decisions and use `DecisionGate` | [Python SDK and record format](https://github.com/memtomem/s1ops/blob/main/docs/PYTHON.md) |
| Explore charts or switch between projects | [Workbench](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md) |
| Understand a refusal or exit code | [Safety and CLI reference](https://github.com/memtomem/s1ops/blob/main/docs/REFERENCE.md) |

See [all guides](https://github.com/memtomem/s1ops/blob/main/docs/README.md) for live probes, training and development.
Review the [security policy](https://github.com/memtomem/s1ops/blob/main/SECURITY.md) before using real data.
