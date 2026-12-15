# s1ops documentation

[Project home](../README.md) · [Security](../SECURITY.md) · [Contributing](../CONTRIBUTING.md)

## Start with an example

1. [Run the local demo](../README.md#quickstart) and open the workbench.
2. [Inspect calibration and drift](WORKBENCH.md) using the generated workspace.
3. [Fit and evaluate a policy](CLI.md) on separate calibration and evaluation records.

## Work with your own data

[Import CSV or JSONL, monitor live quality and export reports](MONITOR.md)

[Accumulate SDK records and review optional sharing](SHARING.md) · [Authenticated Docker bridge](WORKBENCH.md#authenticated-docker-bridge)

| I want to… | Read |
| --- | --- |
| Choose a question type and understand how records are grouped | [Questions and data flow](CONCEPTS.md) |
| Write records, calibrate predictions and decide when to escalate | [Python SDK](PYTHON.md) |
| Check wording or compare live backends | [Probes and costs](PROBES.md) |
| Review disagreements and export results | [Review and export](CLI.md#review-and-export) |
| Evaluate an externally trained checkpoint | [Training and promotion](TRAINING.md) |
| Interpret exit codes or check which APIs can change | [Reference](REFERENCE.md) |

## Maintain the project

- [Development and browser tests](../CONTRIBUTING.md) and [release checks](COMMUNITY_RELEASE.md)
- Design history in Korean — [architecture](ARCHITECTURE_AND_PLAN.md), [design comparisons](REVIEW_AND_COMPARISON.md) and [planning notes](NEXT_STEPS_PLAN.md). These record earlier decisions. Use the guides above for current commands.
