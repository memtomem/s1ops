# Community changelog

## 0.25.0

This release adds three ways to test whether a policy keeps its error budget: when you tune it, before you deploy it and once it is live.

- **When you tune.** `s1 policy tune --certify LEVEL` writes only a threshold whose true accepted error is shown to be within `--error-budget` at that confidence. When none is, the policy sends every case to System 2. A Noul question also needs `--noul-routing threshold`. `s1 promote` takes `--certify` too. [Certify a threshold](docs/REFERENCE.md#certify-a-threshold-before-automating)
- **Before you deploy (beta).** `s1 policy check` scores a policy on labeled records it was not tuned on, with an upper bound on its accepted error. It refuses records the policy was tuned on or its fit was fitted on. [Check a policy](docs/CLI.md#check-a-policy-on-held-out-records)
- **Once it is live (beta).** `s1 policy sample` draws a random sample of the automatic decisions, labeled or not, and writes a blind review sheet and a secret key. Give reviewers only the sheet: the key holds System 1's answers. `s1 policy estimate` reads the finished sheet with its key and bounds how many of all those decisions are wrong. [Review live decisions](docs/CLI.md#measure-the-error-of-live-decisions)
- `s1 policy sample` is the third command that takes `--states`, after `s1 probe` and `s1 labelaudit sheet`. It writes the state text only into the review sheet.
- The Clopper-Pearson bound is right for a very small `alpha`, and its last digits can change at an ordinary one. Tuning again with `--use-cp-upper` can therefore choose another threshold or false-pass cutoff, which gives the policy another fingerprint.
- When `--training-manifest` refuses an item the model trained on, the message names that item's line in the records file. One pipe given as two input files is refused instead of waiting forever.
- `s1 demo` also writes `records_holdout.jsonl`.
- The Python SDK adds `certify_threshold`, `check_policies`, `read_tuned_on`, `sample_accepted` and `estimate_accepted`, with their result and error types. `Group` gains `lines`, the line each record was read from. The new commands are in the Docker image. The monitor's store does not change. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

정책이 오류 예산을 지키는지 세 시점에서 확인할 수 있습니다.

- **정할 때.** `s1 policy tune --certify LEVEL`은 자동 처리한 건의 실제 오류율이 `--error-budget` 안이라고 그 신뢰수준에서 입증된 임계값만 씁니다. 그런 값이 없으면 모든 건을 System 2로 보냅니다. Noul 질문에는 `--noul-routing threshold`도 필요합니다. `s1 promote`에서도 `--certify`를 쓸 수 있습니다.
- **배포 전(베타).** `s1 policy check`는 튜닝에 쓰지 않은 정답 있는 기록으로, 자동 처리한 건의 오류율 상한을 계산합니다. 튜닝이나 보정에 쓴 기록은 거부합니다.
- **배포 뒤(베타).** `s1 policy sample`은 정답 유무와 관계없이 자동 처리한 결정에서 무작위 표본을 뽑아 블라인드 검토 시트와 비밀 키를 만듭니다. 키에는 System 1의 답이 들어 있으니 검토자에게는 시트만 주세요. `s1 policy estimate`는 검토를 마친 시트와 키로 전체 자동 처리 중 틀린 건수의 상한을 계산합니다.
- `s1 policy sample`은 `s1 probe`, `s1 labelaudit sheet`에 이어 `--states`를 받는 세 번째 명령입니다. 원문은 검토 시트에만 씁니다.
- 아주 작은 `alpha`에서 틀리던 Clopper-Pearson 상한을 고쳤고, 일반적인 `alpha`에서도 마지막 자릿수가 바뀔 수 있습니다. 그래서 `--use-cp-upper`로 다시 튜닝하면 임계값이나 오통과 기준이 달라지고 정책 지문도 바뀔 수 있습니다.
- 모델이 학습한 항목을 `--training-manifest`로 거부할 때 기록 파일에서 그 항목이 있는 줄을 알려 줍니다. 파이프 하나를 두 입력 파일로 주면 멈추지 않고 거부합니다.
- `s1 demo`는 `records_holdout.jsonl`도 만듭니다.
- Python SDK에 `certify_threshold`, `check_policies`, `read_tuned_on`, `sample_accepted`, `estimate_accepted`와 결과 및 오류 타입을 추가했습니다. `Group`에는 각 기록의 줄 번호인 `lines`가 생겼습니다. 새 명령은 Docker 이미지에 들어 있습니다. 모니터 저장소는 바뀌지 않습니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

## 0.24.0

- A Langfuse or Phoenix export no longer gives two of its items one id. Ids change only for items whose dataset or item id holds a `:`, or whose dataset is named `None`. Every other item keeps the ids it had under the same run name. (A question id with a `:`, which s1ops never makes, changes its observation and span ids too.)
- `s1 labelaudit pull` exits 1, and writes nothing, for a review on an id that names two items. Exports from 0.23.0 or earlier can hold such ids, and earlier versions could apply the review to the wrong item without a warning. Leave that score out, or export the items again with 0.24.0 under a new run name and review them there. Do not use the old scores with the new export: `pull` cannot tell that an old id once named two items. [Choose the run name as described](docs/CLI.md#review-in-langfuse).
- Both changes are in the Python SDK and in the Docker image. The monitor's store does not change. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

Langfuse나 Phoenix 내보내기 하나 안에서 서로 다른 두 항목이 같은 id를 받지 않습니다. 데이터셋이나 항목 id에 `:`가 있거나 데이터셋 이름이 `None`인 항목만 id가 바뀌고, 나머지는 같은 실행 이름이면 그대로입니다. (s1ops가 만들지 않는 `:`가 든 질문 id도 observation과 span id가 바뀝니다.) `s1 labelaudit pull`은 두 항목을 가리키는 id에 달린 검토를 만나면 아무것도 쓰지 않고 종료 코드 1로 끝납니다. 0.23.0 이하에서 만든 내보내기에 이런 id가 있을 수 있고, 이전 버전은 경고 없이 다른 항목의 라벨을 바꿀 수 있었습니다. 그 점수를 빼거나, 0.24.0에서 새 실행 이름으로 다시 내보내 검토하세요([실행 이름 정하는 법](docs/CLI.md#review-in-langfuse)). 이전 점수를 새 내보내기에 쓰지 마세요. 예전 id가 두 항목을 가리켰는지 `pull`은 알 수 없습니다. 두 변경은 Python SDK와 Docker 이미지에 모두 들어 있습니다. 모니터 저장소는 바뀌지 않습니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

## 0.23.0

- A first workspace with labeled records opens on **Start with these two views**: Calibration and the Simulator. Optional files read as optional, and the status of each view stays folded until a check runs.
- In the Docker Workbench, the Simulator's **Reproduce with the CLI** gives one `docker run` line to paste in the host folder mounted at `/data`. No command holding a control character is offered.
- `s1 web` says when a workspace has no `records.jsonl` and when it listens only on loopback inside a container. The Calibration figures say what ECE, the noise floor, Brier and LogLoss measure.
- New Korean guides for [getting started](docs/GETTING_STARTED_KO.md) and [your own data](docs/YOUR_DATA_KO.md), with a CSV import example (`examples/from_csv.py`). The README's first example now has 300 records whose confidence varies.

정답이 있는 기록만 있는 작업 공간은 개요에서 먼저 볼 두 화면(신뢰도 보정, 자동 분류 시뮬레이터)을 안내하고, 선택 파일은 선택 사항으로 표시하며, 화면별 상태는 검사 전까지 접어 둡니다. Docker Workbench의 시뮬레이터는 `/data`에 연결한 호스트 폴더에서 그대로 실행할 `docker run` 명령을 주고, 제어 문자가 섞인 명령은 내보내지 않습니다. `s1 web`은 `records.jsonl`이 없거나 컨테이너 안에서 루프백에만 열릴 때 알려 주고, 보정 화면은 ECE, 잡음 기준, Brier, LogLoss의 뜻을 설명합니다. 한국어 [시작 가이드](docs/GETTING_STARTED_KO.md)와 [내 데이터 가이드](docs/YOUR_DATA_KO.md), CSV 가져오기 예제를 추가했고, README의 첫 예제는 확신도가 다양한 300건 기록을 씁니다.

## 0.22.0

- Connect SDK or file data in the authenticated Live Workbench, compare adjacent ingestion periods and explore confidence bands in English or Korean.
- Follow new batches or freeze a filtered log page. SQLite computes bounded summaries and preserves earlier records in all-time results.
- Back up before opening a store. See [monitor upgrades](docs/MONITOR.md#upgrade-a-local-monitor).

실시간 Workbench에서 데이터 연결, 기간 비교, 자동 승인 기준 시뮬레이션과 호출 탐색을 지원합니다. [한국어 빠른 시작](docs/MONITOR.md#한국어-빠른-시작)

## 0.21.0

- Switch between English and Korean in the installed Workbench and live monitor. The Workbench keeps your current view and practice answers when you change language.
- Use `?lang=ko` or `?lang=en` before the view fragment to override the browser preference. Model names, raw records, commands and original diagnostics keep their source text.
- The SDK remains available through pip. Run the Workbench and CLI in Docker. Stop writers and back up the monitor before changing images. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

설치형 Workbench와 실시간 모니터에서 영어와 한국어를 선택할 수 있습니다. 화면 언어를 바꿔도 분석 중인 데이터와 검토 답변은 유지됩니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

## 0.20.0

The Python package became SDK-only. Community added local monitoring, CSV and JSONL import, report export, and SQLite backup and restore. See the [release notes](https://github.com/memtomem/s1ops/releases/tag/v0.20.0).
