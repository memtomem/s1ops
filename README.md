# s1ops

[PyPI](https://pypi.org/project/s1ops/) · [Documentation](https://github.com/memtomem/s1ops/blob/main/docs/README.md) · [Contributing](https://github.com/memtomem/s1ops/blob/main/CONTRIBUTING.md) · [Apache 2.0](https://github.com/memtomem/s1ops/blob/main/LICENSE)

s1ops helps you decide **which model predictions to trust and which to escalate**. Check whether
confidence matches accuracy, test a routing policy, and watch for drift after deployment.

It works with binary decisions (`noul`), multiple choices (`choice`) and ordered ratings (`score`).
The Python SDK and CLI run locally. The demo uses synthetic data and needs no account or API key.

**[Try the interactive Community demo](https://memtomem.github.io/s1ops/)** · No install or sign-in.
Switch from **Balanced** to **Strict** to see how many errors you avoid and how many more tickets
need review. Choose **After drift** to test the same policy on a different distribution.
The demo generates synthetic tickets and computes results in your browser.

Full workbench screenshots · [Overview](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/overview-light.png) · [Calibration](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/calib-light.png) · [Drift](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/drift-light.png)

## Quickstart

### Python SDK

Use Python 3.11 or newer in a virtual environment. Docker is optional for Python applications.

```bash
python -m pip install s1ops
python -c 'import s1ops as s1; print(s1.__version__, s1.question_id(s1.NoulQuestion(instructions="Is this a question?")))'
```

**Upgrading to 0.20.0** removes the `s1` and `s1ops` terminal commands from the Python
distribution. Python imports (`import s1` and `import s1ops`) still work. Update scripts that
run the CLI to use the Community image. Earlier Python packages include the old CLI.

### Workbench and CLI in Docker

From the root of a clean Community checkout, build the image locally. The build downloads
dependencies. The synthetic workspace needs no model, account, database or API key.

```bash
docker build -t s1ops-community:0.20.0 .
docker run --rm -p 127.0.0.1:8765:8765 s1ops-community:0.20.0
```

Open `http://127.0.0.1:8765/` on the same computer. Explore **Calibration**, **Simulator**,
**Drift** and **Blind review**. Practice answers reset on reload. Stop the temporary
workspace with Ctrl+C. Keep the port bound to 127.0.0.1. The app has no sign-in.

### From SDK to first analysis

For the 0.20.0 checkout, use the matching SDK. From the project root on macOS or Linux,
activate a virtual environment, build the image above and use a fresh data directory.

```bash
python -m pip install .
python examples/collect.py s1-data/refunds
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8775:8765 -v "$PWD/s1-data/refunds:/data:ro" s1ops-community:0.20.0 s1 web --workspace /data --host 0.0.0.0 --port 8765
```

Open `http://127.0.0.1:8775/`. In **Decision quality**, expect 40 labeled answers
and 80% raw accuracy. Open **Calibration** to inspect confidence. Run the example
again in another terminal with the same environment and directory, then press
**Refresh** to see 80 answers. Each example run generates fresh item IDs.

The temporary demo also offers **Connect a local SDK workspace**. Its copyable
sample uses fixed IDs so retries keep the same 40 decisions.
See [Sync a batch and add labels later](https://github.com/memtomem/s1ops/blob/main/docs/PYTHON.md#sync-a-batch-and-add-labels-later).

### Monitor a growing dataset

[Run the live quality monitor](https://github.com/memtomem/s1ops/blob/main/docs/MONITOR.md)
to import CSV or JSONL, track new decisions every two seconds and export a CSV or JSON
report. Use `s1ops.DecisionStore` from the matching SDK for large files and ongoing
batches. [Explore logs and traces](https://github.com/memtomem/s1ops/blob/main/docs/MONITOR.md#investigate-one-dataset)
by dataset, error code and latency. The writable monitor requires an authenticated
local workspace. [Back up, verify and restore an existing monitor](https://github.com/memtomem/s1ops/blob/main/docs/MONITOR.md#upgrade-a-local-monitor).

### Keep a workspace

These commands use a dedicated data directory on macOS or Linux. Only mount data you
want the process to read. The CLI creates a new sample and the Workbench reads it.

```bash
mkdir -p s1-data
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/s1-data:/data" s1ops-community:0.20.0 s1 demo s1-demo
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8765:8765 -v "$PWD/s1-data:/data:ro" s1ops-community:0.20.0 s1 web --workspace /data/s1-demo --host 0.0.0.0 --port 8765
```

The server listens on the container interface. Docker publishes the port only on the
host's loopback address. For real review sheets and project management, follow the
[authenticated Docker bridge guide](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md#authenticated-docker-bridge).
[Accumulate SDK records and preview optional sharing](https://github.com/memtomem/s1ops/blob/main/docs/SHARING.md).
Sharing defaults to off. In a configured Workbench, preview six counts and approve
one report or opt into scheduled updates. Revoke from Overview at any time.

## Where to go next

| Task | Guide |
| --- | --- |
| Fit a calibrator and test a routing policy | [CLI walkthrough](https://github.com/memtomem/s1ops/blob/main/docs/CLI.md) |
| Load my decisions and use `DecisionGate` | [Python SDK and record format](https://github.com/memtomem/s1ops/blob/main/docs/PYTHON.md) |
| Explore charts or switch between projects | [Workbench](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md) |
| Understand a refusal or exit code | [Safety and CLI reference](https://github.com/memtomem/s1ops/blob/main/docs/REFERENCE.md) |

See [all guides](https://github.com/memtomem/s1ops/blob/main/docs/README.md) for live probes, training and development.
Review the [security policy](https://github.com/memtomem/s1ops/blob/main/SECURITY.md) before using real data.
