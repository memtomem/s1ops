# s1ops

[PyPI](https://pypi.org/project/s1ops/) · [Documentation](https://github.com/memtomem/s1ops/blob/main/docs/README.md) · [Contributing](https://github.com/memtomem/s1ops/blob/main/CONTRIBUTING.md) · [Apache 2.0](https://github.com/memtomem/s1ops/blob/main/LICENSE)

s1ops helps you decide **which model predictions to trust and which to escalate**. Check whether
confidence matches accuracy, test a routing policy, and watch for drift after deployment.

It works with binary decisions (`noul`), multiple choices (`choice`) and ordered ratings (`score`).
The Python SDK and CLI run locally. The demo uses synthetic data and needs no account or API key.

**Preview the workbench without installing anything** — see screenshots of
[Overview](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/overview-light.png),
[Calibration](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/calib-light.png) and
[Drift](https://github.com/memtomem/s1ops/blob/main/e2e/baseline/drift-light.png).

## Quickstart

To interact with the demo, install s1ops and start the local server on your computer.
Use Python 3.11 or newer in a virtual environment. Choose an empty or new directory for the demo.

```bash
python -m pip install s1ops
s1 demo s1-demo
s1 web --workspace s1-demo --host 127.0.0.1 --port 8765
```

Leave `s1 web` running. On the **same computer**, paste `http://127.0.0.1:8765/` into your browser
once the terminal shows the server address. [Trouble opening the workbench?](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md#open-a-workspace)

Start in **Calibration** to compare confidence with observed accuracy. Then open **Drift** to see
the model change planted in the demo. Press Ctrl+C in the terminal to stop the server.
Keep the workbench on a trusted local machine.

## Where to go next

| Task | Guide |
| --- | --- |
| Fit a calibrator and test a routing policy | [CLI walkthrough](https://github.com/memtomem/s1ops/blob/main/docs/CLI.md) |
| Load my decisions and use `DecisionGate` | [Python SDK and record format](https://github.com/memtomem/s1ops/blob/main/docs/PYTHON.md) |
| Explore charts or switch between projects | [Workbench](https://github.com/memtomem/s1ops/blob/main/docs/WORKBENCH.md) |
| Understand a refusal or exit code | [Safety and CLI reference](https://github.com/memtomem/s1ops/blob/main/docs/REFERENCE.md) |

See [all guides](https://github.com/memtomem/s1ops/blob/main/docs/README.md) for live probes, training and development.
Review the [security policy](https://github.com/memtomem/s1ops/blob/main/SECURITY.md) before using real data.
