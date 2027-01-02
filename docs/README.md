# s1ops documentation

[Project home](../README.md) · [Security](../SECURITY.md) · [Contributing](../CONTRIBUTING.md)

**처음이신가요?** [한국어 입문 가이드](GETTING_STARTED_KO.md)에서 설치부터 첫 분석까지 한 단계씩 따라 해 보세요.

**내 상황에 맞는 예제가 필요하다면** [활용 사례](USE_CASES_KO.md)에서 역할별 튜토리얼을 고르세요. 예:
[LLM 분류 답을 믿을지 사람에게 넘길지 정하기](TUTORIAL_LLM_ROUTING_KO.md),
[오류율을 근거 있게 약속하는 자동 처리 기준 정하기](TUTORIAL_CERTIFY_KO.md),
[자동 처리된 결정이 실제로 얼마나 틀렸는지 표본으로 확인하기](TUTORIAL_LIVE_REVIEW_KO.md),
[공급사가 모델 버전을 바꿀 때 안전하게 갈아타기](TUTORIAL_MODEL_SWAP_KO.md),
[LLM 호출 대부분을 작은 로컬 모델로 바꾸기](TUTORIAL_COMPILE_SAVINGS_KO.md).

## Project status

s1ops is a public beta (0.x). Commands, file formats and Python APIs can change between minor
releases; the [changelog](../CHANGELOG.md) lists each change, and [Reference](REFERENCE.md#stability)
says what is stable. The SDK, CLI, Workbench and live monitor run on your own machine and need no
account. The service that receives optional quality reports is not part of this repository.

## Start with a System 1 decision

s1ops is an LLMOps toolkit for System 1 models. Use these guides to decide
when to trust a prediction and when to ask System 2 for a second look.

1. [Understand the two roles](CONCEPTS.md#system-1-and-system-2) using a refund request.
2. [Compare two routing policies](WORKBENCH.md#compare-two-routing-policies) in the browser with no setup.
3. [Install the SDK and analyze 300 predictions in Docker](../README.md#from-sdk-to-first-analysis).
4. [Fit and evaluate a policy](CLI.md) on separate calibration and evaluation records.
5. [Handle the gate result in your application](PYTHON.md#handle-an-escalation).

## Work with your own data

[Import CSV or JSONL, monitor live quality and export reports](MONITOR.md)

[Turn your own model's answers into records](YOUR_DATA.md) · [내 데이터 넣기 (Korean)](YOUR_DATA_KO.md)

[Accumulate SDK records and review optional sharing](SHARING.md) · [Authenticated Docker bridge](WORKBENCH.md#authenticated-docker-bridge)

| I want to… | Read |
| --- | --- |
| Choose a question type and understand how records are grouped | [Questions and data flow](CONCEPTS.md) |
| Write records, calibrate predictions and decide when to escalate | [Python SDK](PYTHON.md) |
| Check wording or compare live backends | [Probes and costs](PROBES.md) |
| Review disagreements and export results | [Review and export](CLI.md#review-and-export) |
| Turn one question and its labels into a small offline model | [Compile a question](COMPILE.md) |
| Merge the answers of several models into one | [Combine models](COMBINE.md) |
| Evaluate an externally trained checkpoint | [Training and promotion](TRAINING.md) |
| Fail a build, or get a notice, when a policy or the live answers get worse | [Run the checks in CI](CI.md) |
| Interpret exit codes or check which APIs can change | [Reference](REFERENCE.md) |
| Read why a certified threshold keeps its promise | [Proof for `--certify-method count`](CERTIFY_COUNT.md) |

## Maintain the project

- [Development and browser tests](../CONTRIBUTING.md) and [release checks](COMMUNITY_RELEASE.md)
- [Review rules](../REVIEW.md) that `/code-review` follows on a change to this repository
- [Benchmark against other tools](../bench/README.md): its [protocol](../bench/PROTOCOL.md) and [results](../bench/RESULTS.md), losses included
- Design history in Korean — [architecture](ARCHITECTURE_AND_PLAN.md), [design comparisons](REVIEW_AND_COMPARISON.md) and [planning notes](NEXT_STEPS_PLAN.md). These record earlier decisions. Use the guides above for current commands.
