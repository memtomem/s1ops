# Community changelog

## 0.26.0

This release prepares s1ops for a public beta: setup works from PyPI and the published image alone, the Python package can tune a policy itself, and drift, label review and certified thresholds find more. Read the first list before you upgrade.

**What changes for existing users**

- **The Workbench answers only at `127.0.0.1` or `localhost`.** A LAN address, another host name, or a proxy that adds its headers gets a 403. Before, a web page whose name was pointed at your computer could have read a workspace's ids, labels and paths. The authenticated bridge already had this rule. It checks what the request names, not who sent it: keep publishing the port on `127.0.0.1` only.
- **`s1 drift` can say `WARN` where it said `OK`.** A Kolmogorov-Smirnov test finds score shifts that PSI's ten bins hide. It never makes a question `CRITICAL`, so `--fail-on-critical` is unaffected. The report gains `ks_test`, `ks_statistic` and `ks_p_value`. [Drift alerts](docs/REFERENCE.md#drift-alerts-need-evidence-s1-drift)
- **`s1 labelaudit` scores a label the model disagrees with by `1 - p(label)`.** Do not compare scores with earlier versions; the new field `score_rule` tells them apart, and 0.18.0 to 0.25.0 refuse a Langfuse candidate that carries it. `--no-balance` orders by score alone, which helps when a question has many labels. Old sheet keys still work.
- **`--certify` can write another threshold than in 0.25.0, with the same guarantee.** On our labeled files it accepted more answers on average. A model whose confidence is never high can accept fewer, and records that certified a threshold before can now certify none. Do not run both versions and keep the better result: the guarantee does not cover that choice. [Certify a threshold](docs/REFERENCE.md#certify-a-threshold-before-automating)
- **`s1 compare` breaks a tie between score levels by the lowest level.** Before, `"10"` came before `"2"`, so flips, accuracies and `replaceable` can change for a question whose levels sort differently as text than as numbers. Levels padded on one side only (`"01"` and `"1"`) now count as the same, which changes the distances.
- **Score records with padded levels (`"01"`) need `s1 apply` again.** Their calibrated output could not be read back. Run it on the original file.
- **`s1 fit`, `apply`, `policy tune` and `export` refuse an `--output` that is one of their own inputs,** by the same name or a link. Before, they replaced that input. `s1 apply` onto its own records worked before and is refused too: give the output another name.
- **`s1 labelaudit sheet` never replaces a file.** Give `-o` and `-k` new names each time; before, a second run wrote over a finished review. Only their owner can read the two files.
- **`s1 promote` refuses a promotion that leaves a question out.** It exits 1 when a question in `--current` or `--eval` was not compared, or has no labeled answer in `--eval`; before, it could report `replaceable: true` without it. It also refuses an output directory that already holds one of its files, so give each run a new one.
- **A band given by hand records no error budget unless you give one.** `s1 policy tune --band` used to record 0.10. The command the Simulator shows for a band leaves the budget out at 0.10 too: add `--error-budget 0.10` to keep the verdict. Without a budget, `threshold` is null too and `s1 policy check` gives no budget verdict. Tuning again changes such a policy's `policy_sha256`; files you already have do not change.
- **A policy made in Python is checked before it is used.** `DecisionGate`, `save_policies`, `check_policies`, `sample_accepted`, `audit_drift` and both exporters raise `ValueError` for a `PolicyEntry` that cannot be routed with, such as a band with its bounds the wrong way round. `audit_drift` and the exporters also refuse two policies for one group. Policy files that load today still do.
- `save_policies` also refuses two policies for one group and a `NaN`, neither of which could be read back. A refusal leaves an existing file as it was.
- A ledger must be a regular file. A pipe or a device is refused at once; before, a pipe could wait forever.
- Some errors have another type. `question_id` raises `ValueError` for plain text, where it raised `AttributeError`. `compare_records` raises `CompareInputError`, a `ValueError`, for a record without an `item_id` or `question_id`, where it raised `KeyError`. `sync_records` raises `RecordError`, with the row's number, where it could raise the narrower `RecordBuildError`.
- `/api/simulate-policy` without a filter answers `{"group": null}` instead of a 404 when no answered record has a label.
- Quality report sharing (`s1 share`, `Sharing`) is now marked beta.

**What is new**

- **`tune_policy` compiles a policy from Python,** by the same code as `s1 policy tune`, so a pip install can go from labeled records to a routed decision without the CLI. `read_records_hashed` and `NoCutoffError` are exported with it. [Tune a policy](docs/PYTHON.md#tune-a-policy)
- The SDK functions that take records also take the rows `build_record` returns, with no file in between.
- The Simulator can show its policy as Python code as well as a command. When `policy.json` holds no policy for the group and you did not start the Workbench with `--policy`, Refresh compares with the file that command wrote. That file's name can now end in a hash, so read it from the command's `-o`. The command also works for a folder reached through a symbolic link and `..`, and `s1 policy tune` takes `--primitive`.
- When `--certify` finds no threshold but one came near, `certificate.nearest` estimates how many labeled records a new sample needs. A `note` says so when it takes over 10,000 accepted answers, too many to be practical.
- `import s1` and every export of the SDK load on Windows. Using the ledger, `DecisionStore` or `sync_records` still needs macOS, Linux or WSL2, and says so.
- `build_record` takes NumPy numbers. The SDK exports `Ledger` and seven more error types, and its exceptions keep their message and attributes when raised in a worker process. Type checkers now read the types of `import s1`.
- The Korean Workbench translates labels that were still in English, and an empty view says which files it reads.
- New guides: [your own data](docs/YOUR_DATA.md) in English, [using s1ops with pip alone](docs/PYTHON.md#what-pip-installs), and [what the gate raises](docs/PYTHON.md#when-the-gate-raises). The guides also show choice and score questions, drift, and a later check of a cutoff.
- The monitor's CSV import takes a `score` that is not a whole number, such as 1.6. A label is still a whole level.
- When a training-run record and a policy name different runs, `s1 export langfuse` asks for the record of the run that answered.
- The Docker image updates `opentelemetry-api` for CVE-2026-126360.

The monitor's store does not change. On Docker Desktop, write to one store from the host or from a container, never both at once: that can damage the database. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

공개 베타를 준비하는 릴리스입니다. PyPI와 공개 이미지만으로 설치부터 첫 분석까지 할 수 있고, Python 패키지만으로 정책을 튜닝할 수 있으며, 드리프트와 정답 검토, 기준 입증이 더 많은 것을 찾아냅니다. 업그레이드하기 전에 첫 목록을 읽어 주세요.

**기존 사용자에게 달라지는 점**

- **Workbench는 `127.0.0.1`이나 `localhost`로만 열립니다.** LAN 주소나 다른 호스트 이름, 헤더를 덧붙이는 프록시로 접속하면 403이 나옵니다. 이전에는 주소가 내 컴퓨터를 가리키도록 꾸민 웹 페이지가 작업 공간의 ID, 정답, 경로를 읽을 수 있었습니다. 인증 브리지에는 이미 이 규칙이 있었습니다. 요청에 적힌 주소를 확인할 뿐 누가 보냈는지는 확인하지 않으므로, 포트는 계속 `127.0.0.1`에만 공개하세요.
- **`s1 drift`가 `OK`이던 비교에 `WARN`을 낼 수 있습니다.** PSI의 구간 10개로는 보이지 않는 점수 변화를 콜모고로프-스미르노프 검정으로 찾습니다. 이 검정 때문에 `CRITICAL`이 되지는 않으므로 `--fail-on-critical`에는 영향이 없습니다. 보고서에 `ks_test`, `ks_statistic`, `ks_p_value`가 추가됩니다. [드리프트 경고](docs/REFERENCE.md#drift-alerts-need-evidence-s1-drift)
- **`s1 labelaudit`는 모델의 답과 다른 정답에 `1 - p(정답)`으로 점수를 매깁니다.** 이전 버전 점수와 비교하지 마세요. 새 필드 `score_rule`로 구분할 수 있고, 0.18.0부터 0.25.0까지는 이 필드가 있는 Langfuse 후보를 거부합니다. `--no-balance`는 점수순으로만 정렬하며 정답 종류가 많은 질문에 유용합니다. 이전 시트의 키는 그대로 쓸 수 있습니다.
- **`--certify`가 같은 보장으로 0.25.0과 다른 기준을 쓸 수 있습니다.** 정답이 있는 저희 파일에서는 자동 처리 비율이 평균적으로 늘었습니다. 확신도가 높지 않은 모델은 줄 수 있고, 전에는 기준이 입증되던 기록에서 이제 입증되지 않을 수도 있습니다. 두 버전을 모두 실행해 나은 결과를 고르지 마세요. 그런 선택은 보장에 포함되지 않습니다. [기준 입증](docs/REFERENCE.md#certify-a-threshold-before-automating)
- **`s1 compare`는 점수 등급이 동점이면 가장 낮은 등급을 고릅니다.** 이전에는 `"10"`이 `"2"`보다 앞섰으므로, 등급을 글자로 정렬한 순서와 숫자로 정렬한 순서가 다른 질문은 반전, 정확도, `replaceable`이 달라질 수 있습니다. 한쪽만 0을 채운 등급(`"01"`과 `"1"`)은 이제 같은 등급으로 보므로 거리 값이 달라집니다.
- **`"01"`처럼 0을 채운 등급의 기록은 `s1 apply`를 다시 실행해야 합니다.** 이전 버전이 쓴 보정 결과는 읽을 수 없었습니다. 원본 파일로 실행하세요.
- **`s1 fit`, `apply`, `policy tune`, `export`는 `--output`이 입력 파일과 같으면 거부합니다.** 이름이 같을 때도, 링크로 이어졌을 때도 마찬가지입니다. 이전에는 입력 파일을 덮어썼습니다. 기록 파일에 바로 쓰던 `s1 apply`도 이제 거부하므로, 출력에 다른 이름을 주세요.
- **`s1 labelaudit sheet`는 기존 파일을 덮어쓰지 않습니다.** `-o`와 `-k`에 매번 새 이름을 주세요. 이전에는 다시 실행하면 검토를 마친 시트를 덮어썼습니다. 두 파일은 소유자만 읽을 수 있습니다.
- **`s1 promote`는 빠진 질문이 있으면 거부합니다.** `--current`나 `--eval`에 있는 질문이 비교되지 않았거나 `--eval`에 정답이 있는 답변이 없으면 종료 코드 1로 끝납니다. 이전에는 그 질문을 빼고 `replaceable: true`를 보고할 수 있었습니다. 출력 폴더에 이 명령이 쓰는 파일이 이미 있어도 거부하므로, 실행할 때마다 새 폴더를 주세요.
- **직접 지정한 구간에는 따로 주지 않는 한 오류 예산을 기록하지 않습니다.** 이전에는 `s1 policy tune --band`가 0.10을 기록했습니다. 시뮬레이터가 구간에 대해 보여 주는 명령도 예산이 0.10이면 생략하므로, 판정을 계속 받으려면 `--error-budget 0.10`을 붙이세요. 예산이 없으면 `threshold`도 null이고, `s1 policy check`는 예산 충족 여부를 판정하지 않습니다. 다시 튜닝하면 이런 정책의 `policy_sha256`이 바뀝니다. 이미 만든 파일은 바뀌지 않습니다.
- **Python에서 만든 정책을 쓰기 전에 검사합니다.** 구간의 상한과 하한이 뒤바뀐 것처럼 판정에 쓸 수 없는 `PolicyEntry`를 넘기면 `DecisionGate`, `save_policies`, `check_policies`, `sample_accepted`, `audit_drift`와 두 내보내기 함수가 `ValueError`를 냅니다. `audit_drift`와 내보내기는 한 그룹에 정책이 두 개 있어도 거부합니다. 지금 읽히는 정책 파일은 그대로 읽힙니다.
- `save_policies`는 한 그룹의 정책 두 개와 `NaN`도 거부합니다. 둘 다 써도 다시 읽을 수 없던 파일입니다. 거부할 때는 기존 파일을 그대로 둡니다.
- 예산 원장은 일반 파일이어야 합니다. 파이프나 장치는 바로 거부합니다. 이전에는 파이프를 주면 끝없이 기다릴 수 있었습니다.
- 일부 오류의 타입이 바뀝니다. `question_id`에 일반 문자열을 넘기면 `AttributeError` 대신 `ValueError`가 납니다. `compare_records`는 `item_id`나 `question_id`가 없는 기록에 `KeyError` 대신 `ValueError`의 하위 타입인 `CompareInputError`를 냅니다. `sync_records`는 더 좁은 타입인 `RecordBuildError`를 내던 경우에도 행 번호와 함께 `RecordError`를 냅니다.
- 모델이 답했고 정답도 있는 기록이 없으면 필터 없는 `/api/simulate-policy`가 404 대신 `{"group": null}`을 답합니다.
- 품질 보고서 공유(`s1 share`, `Sharing`)는 이제 베타로 표시합니다.

**새로운 점**

- **`tune_policy`로 Python에서 정책을 튜닝할 수 있습니다.** `s1 policy tune`과 같은 코드를 쓰므로, pip 설치만으로 정답이 있는 기록에서 실제 판정까지 CLI 없이 갈 수 있습니다. `read_records_hashed`와 `NoCutoffError`도 함께 내보냅니다. [정책 튜닝](docs/PYTHON.md#tune-a-policy)
- 기록을 받는 SDK 함수가 `build_record`의 결과도 바로 받습니다. 중간에 파일로 저장할 필요가 없습니다.
- 시뮬레이터가 정책을 명령뿐 아니라 Python 코드로도 보여 줄 수 있습니다. `policy.json`에 그 그룹의 정책이 없고 Workbench를 `--policy` 없이 시작했다면, 새로고침할 때 그 명령이 쓴 파일과 비교합니다. 이 파일 이름 끝에 해시가 붙을 수 있으니 명령의 `-o`에서 확인하세요. 심볼릭 링크와 `..`를 거친 폴더에서도 명령이 동작하고, `s1 policy tune`에 `--primitive`가 생겼습니다.
- `--certify`가 기준을 찾지 못했지만 가까운 기준이 있으면 `certificate.nearest`가 새 표본에 정답이 있는 기록이 몇 건 필요한지 추정합니다. 자동 처리된 답이 10,000건 넘게 필요해 현실적이지 않으면 `note`로 알려 줍니다.
- Windows에서 `import s1`과 SDK의 모든 내보내기를 불러올 수 있습니다. 예산 원장, `DecisionStore`, `sync_records`는 여전히 macOS, Linux, WSL2가 필요하며 그 사실을 알려 줍니다.
- `build_record`가 NumPy 숫자를 받습니다. SDK가 `Ledger`와 오류 타입 7개를 더 내보내고, 작업 프로세스에서 난 예외도 메시지와 속성을 유지합니다. 타입 검사기가 `import s1`의 타입을 읽습니다.
- 한국어 Workbench에 섞여 있던 영어 문구를 정리했고, 빈 화면은 어떤 파일을 읽는지 알려 줍니다.
- 새 문서: 영어판 [내 데이터 가이드](docs/YOUR_DATA.md), [pip만으로 쓰는 방법](docs/PYTHON.md#what-pip-installs), [게이트가 내는 오류](docs/PYTHON.md#when-the-gate-raises). 선택형과 점수형 질문, 드리프트, 이후 기록으로 기준을 다시 확인하는 방법도 안내합니다.
- 모니터의 CSV 가져오기가 1.6처럼 정수가 아닌 `score`를 받습니다. 정답은 여전히 정수 등급이어야 합니다.
- 학습 실행 기록과 정책이 서로 다른 실행을 가리키면, `s1 export langfuse`는 실제로 답한 실행의 기록을 요청합니다.
- Docker 이미지의 `opentelemetry-api`를 CVE-2026-126360에 맞춰 업데이트했습니다.

모니터 저장소는 바뀌지 않습니다. Docker Desktop에서는 호스트와 컨테이너가 한 저장소에 동시에 쓰지 않게 하세요. 데이터베이스가 손상될 수 있습니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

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
