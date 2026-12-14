# `s1ops` — Dedicated System 1 LLMOps Platform & SDK

[![PyPI](https://img.shields.io/pypi/v/s1ops)](https://pypi.org/project/s1ops/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/memtomem/s1ops/blob/main/LICENSE)
[![Status: beta](https://img.shields.io/badge/status-beta-orange)](https://github.com/memtomem/s1ops/blob/main/docs/guide/reference.md#stability)

> **The dedicated System 1 LLMOps SDK for sub-100ms reflexive inference (`noul` / `choice` / `score`).**
>
> **Install**: `pip install s1ops` · **Python**: 3.11+, `import s1ops` / `import s1` · **CLI**: `s1` / `s1ops`

`s1ops` is an offline-first, vendor-neutral toolkit for **System 1 decision models**: models that answer with a probability distribution instead of text, as a yes/no probability (`noul`), a choice among K options (`choice`) or an ordinal level (`score`). It works with TypeSafe `/v1/systemone` (`jev-1.13.0`, `kev-1.0`, `laya`, `von`), OpenAI `/v1/decisions` (`gpt-6-luna`), and local classifier heads that emit normalized probabilities.

Text-oriented LLMOps tools such as Langfuse, Arize Phoenix and LangSmith are built around traces of generated text. `s1ops` covers what a decision model needs instead:

- **Question lint and probes**: static rules `JL000`–`JL060` (English and Korean), plus twin and inverse probes that check a question's answers agree with themselves.
- **Calibration**: temperature, Platt and isotonic fits, ECE against a Monte Carlo noise floor, and out-of-sample enforcement.
- **Routing policies**: tie-safe error-budget thresholds and System 1 → System 2 escalation bands, applied at runtime by `DecisionGate`.
- **Audits**: error slices with FDR control, blind label review, shadow model comparison (McNemar-Holm), judge agreement (weighted κ), and drift alerts backed by a permutation test.
- **Privacy by default (`safe-v1`)**: records, ledgers and exports never hold an item's raw `state` text. Exports to Langfuse and Phoenix are local files; `s1` uploads nothing.
- **A local web workbench** (`s1 web`) for all of the above.

Every result is kept per `(question_id, model_served, primitive)` group, never pooled across question wordings or models.

## Install

```bash
pip install s1ops                # or: uv add s1ops
pip install "s1ops[typesafe]"    # optional: live probes against /v1/systemone
pip install "s1ops[openai]"      # optional: live probes against OpenAI /v1/decisions
pip install "s1ops[langfuse]"    # optional: the Langfuse client, for uploading `s1 export` files yourself
```

## Quick Start

Generate a seeded, offline demo workspace, then calibrate, compile a routing policy and gate one answer:

```bash
s1 demo s1-demo                                   # a new or empty directory only
s1 lint check s1-demo/questions.json              # question lint findings (the demo plants some)
s1 fit s1-demo/records_train.jsonl -o s1-demo/fits.json --method temperature
s1 audit s1-demo/records.jsonl --fit s1-demo/fits.json
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy.json --error-budget 0.10 --use-calib
s1 gate s1-demo/policy.json --fit s1-demo/fits.json \
  --question q-30076be2728be682 --model jev-1.13.0 --p 0.52
s1 web --workspace s1-demo --host 127.0.0.1 --port 8765   # then open http://127.0.0.1:8765
```

The same from Python:

```python
import s1

gate = s1.DecisionGate.from_files("s1-demo/policy.json", "s1-demo/fits.json")
decision = gate.evaluate_noul(question_id="q-30076be2728be682", model_served="jev-1.13.0", p_raw=0.52)
print(decision.action)  # ALLOW, BLOCK or ESCALATE
```

The [Getting Started](https://github.com/memtomem/s1ops/blob/main/docs/guide/getting-started.md) guide walks through the whole pipeline: slices, blind label review, shadow compare, drift, probes and exports.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Getting Started](https://github.com/memtomem/s1ops/blob/main/docs/guide/getting-started.md) | The demo workspace, the end-to-end CLI pipeline, the web workbench, the project registry |
| [Concepts](https://github.com/memtomem/s1ops/blob/main/docs/guide/concepts.md) | Why System 1 models need their own tooling, the architecture, questions files and lint (Korean included) |
| [Probing](https://github.com/memtomem/s1ops/blob/main/docs/guide/probing.md) | Live backends and budgets, several questions per request, twin and inverse probes |
| [Label Review](https://github.com/memtomem/s1ops/blob/main/docs/guide/label-review.md) | Applying a blind review sheet, reviewing in a Langfuse annotation queue |
| [Python SDK](https://github.com/memtomem/s1ops/blob/main/docs/guide/sdk.md) | `import s1`, `DecisionGate`, writing your own records with `build_record` |
| [Safety & Statistical Guardrails](https://github.com/memtomem/s1ops/blob/main/docs/guide/guardrails.md) | Zero-state privacy, the routing rule, drift evidence, out-of-sample checks, fingerprints, strict inputs |
| [Fine-Tuning](https://github.com/memtomem/s1ops/blob/main/docs/guide/fine-tuning.md) | Training manifests, run records and the promotion check (`s1 promote`) around your own trainer |
| [Reference](https://github.com/memtomem/s1ops/blob/main/docs/guide/reference.md) | CLI exit codes and what is beta |

Contributors: see [Development](https://github.com/memtomem/s1ops/blob/main/docs/development.md) and [CONTRIBUTING](https://github.com/memtomem/s1ops/blob/main/CONTRIBUTING.md). The [docs index](https://github.com/memtomem/s1ops/blob/main/docs/index.md) also lists the design notes (in Korean).

## Stability

s1ops is beta (`0.x`). The CLI pipeline, the Python SDK and `DecisionGate`, and the formats of records, `fits.json` and `policy.json` change with a note in the release notes. The project registry, the fine-tuning helpers, the Langfuse label pull and the web workbench are beta and can still change without one; see [Stability](https://github.com/memtomem/s1ops/blob/main/docs/guide/reference.md#stability).

## License

[Apache License 2.0](https://github.com/memtomem/s1ops/blob/main/LICENSE). Contributions are accepted under the terms of the [Contributor License Agreement](https://github.com/memtomem/s1ops/blob/main/CLA.md); see [CONTRIBUTING](https://github.com/memtomem/s1ops/blob/main/CONTRIBUTING.md).
