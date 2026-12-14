# s1ops documentation

The [README](../README.md) has the install and a short quick start. Everything else is here.

## User guide

Read in this order if you are new:

1. [Getting Started](guide/getting-started.md): the demo workspace, the end-to-end CLI pipeline, the web workbench, the project registry.
2. [Concepts](guide/concepts.md): why System 1 models need their own tooling, the architecture, questions files and lint (Korean included).
3. [Safety & Statistical Guardrails](guide/guardrails.md): what each command refuses, and why.

Then by topic:

- [Probing](guide/probing.md): live backends and budgets, several questions per request, twin and inverse probes.
- [Label Review](guide/label-review.md): applying a blind review sheet, reviewing in a Langfuse annotation queue.
- [Python SDK](guide/sdk.md): `import s1`, `DecisionGate`, writing your own records with `build_record`.
- [Fine-Tuning Around an External Trainer](guide/fine-tuning.md): training manifests, run records and `s1 promote`.
- [Reference](guide/reference.md): CLI exit codes and what is beta.

## Contributing

- [Development](development.md): running the tests, rebuilding the web page, browser tests.
- [CONTRIBUTING](../CONTRIBUTING.md), [Community release checks](COMMUNITY_RELEASE.md).

## Design notes (in Korean)

- [ARCHITECTURE_AND_PLAN.md](ARCHITECTURE_AND_PLAN.md): data contracts, module map, phases 1-3.
- [NEXT_STEPS_PLAN.md](NEXT_STEPS_PLAN.md): phase 4 work and the release procedure.
- [REVIEW_AND_COMPARISON.md](REVIEW_AND_COMPARISON.md): how System 2 tools differ, the failure modes the guardrails encode, the naming decision.
