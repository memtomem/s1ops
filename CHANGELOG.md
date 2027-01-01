# Community changelog

## 0.30.0

This release gives the SDK's reports types that an editor and a type checker can read, and starts the Workbench, the Live Monitor and the browser demo in Korean for a Korean browser. It also fixes the Workbench's Drift view with many questions, and tables beside charts that lost rows after a sort. If you have code that calls s1ops, read the first list before you upgrade.

**What changes for existing users**

- **A type checker can report new errors in code that uses the SDK's reports.** When it runs, only `replaceable` changes, as the next list says. The functions in that list return a `TypedDict` where they were declared to return `dict` or `dict[str, Any]`. A variable or argument declared `dict[str, Any]` no longer takes the report, and a key of your own cannot be added to it. Declare the new type, or copy the report with `dict(report)`.
- **The Workbench, the Live Monitor and the browser demo start in Korean when your browser's first language is Korean.** A link with `?lang=en` or `?lang=ko` still decides. In the Workbench and the monitor, a language you chose before comes next; the demo keeps no choice.
- **Three refusals raise another exception,** which matters if your code catches the old one:
  - `store.import_file`: a missing or unreadable file without a `.csv` or `.jsonl` extension is a `ValueError` about the name, not an `OSError`.
  - `DecisionStore.verify_backup` and `restore`: an unreadable file without a backup's name is a `ValueError`, not an `OSError`. A missing file still is an `OSError`.
  - `combine_records`: a question of more than 4,096 answers is a `CombineError`, not a `CombinedModelError`.
- **In the questions table you export from the Drift view, `model_changed` can be empty** (`null` in JSON, an empty cell in CSV), when a side has no answered record. It was always `yes` or `no`. The report of `s1 drift` and `/api/drift` is as it was.
- On Python 3.11, s1ops now names `typing-extensions` as a dependency. pydantic already installed it.

**What is new**

- **The SDK's reports have types you can import from `s1ops`,** so an editor or a type checker knows their keys:
  - `audit_group`: `AuditReport`, or `FittedAuditReport` when you pass probabilities as `after`
  - `compare_records`: `CompareReport`; `check_policies`: `PolicyCheckReport`; `estimate_accepted`: `AcceptedEstimate`
  - `audit_drift`: `DriftAudit`; `DriftReport.as_dict`: `DriftReportDict`; `TrafficMonitor.as_dict`: `TrafficReport`
  - `DecisionStore`'s `report`, `datasets`, `analysis`, `logs`, `trace` and `verify_backup`: `StoreReport`, `StoreDatasets`, `StoreAnalysis`, `StoreLogs`, `StoreTrace` and `BackupDetails`. As before, `report(since=...)` returns `None` when nothing has changed
  - the decisions' `as_dict`: `GateDecisionDict`, `CompiledDecisionDict` and `CombinedDecisionDict`
  - `apply_fits(...).summary()`: `AppliedFitsSummary`; `select(...).as_dict()`: `SelectionCounts`; `certify_threshold(...).as_dict()`: `CertifiedThresholdDict`

  The dictionaries are the same as before, except that `replaceable` from `compare_records` is a plain `bool` also when a limit is a NumPy number.
- **The Korean Workbench shows the lint rules' titles and fixes in Korean.** Exports stay in English.

**What is fixed**

- **The Workbench's Drift view no longer blocks the page with hundreds of questions.** Past six questions it lists them and opens the one you choose, as Compare does. With 1,000 questions, the longest pause in Chrome fell from 2.8 seconds to under 0.05.
- **A table that holds a chart's values shows every row that matches, on one page, after a sort or a filter.** It went to pages of 50 rows, and the chart's other marks lost their row. The recorded steps of a training run did so even before a sort. Exports were not affected. When there is no chart to draw, such a table is now shown in pages from the start.
- **Checking or importing a file no longer drops the locks of a monitor store that your process is writing.** It could happen when `DecisionStore.verify_backup`, `DecisionStore.restore` or `store.import_file` was given the store's own database by mistake. They now check the file's name before they open it. A link with a `.csv` or `.jsonl` extension that leads to a store's database is still opened.
- **`s1 combine fit` and `combine_records` refuse a question of more than 4,096 answers before they learn from it,** with a message that names the limit. With 10,000 answers, the refusal took 4.3 GB of memory and now takes 0.15 GB.
- **The Workbench's tables, cards and charts show a directional control character as its escape,** such as `\u202e`, instead of letting it reorder the text around it. The group list and the status lines still hold the character itself. A table's filter finds such a name by either form. CSV and JSON exports keep the character; a chart's SVG or PNG shows what the page shows.
- When a side has no answered record, the model badge and the questions table of the Drift view no longer say that the models changed or stayed the same. The report's own alerts are as they were. The view also says why an escalation rate is missing.
- A question id or model name that holds a carriage return now opens its own question in the Workbench, and its tables can be sorted and filtered.
- In the Live Monitor, the filters kept for a dataset without a name are no longer lost when the language changes.

The monitor's database keeps its format. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

SDK가 돌려주는 보고서에 편집기와 타입 검사기가 읽을 수 있는 타입을 붙이고, 한국어 브라우저에서는 Workbench와 실시간 모니터, 브라우저 데모가 한국어로 시작하도록 한 릴리스입니다. 질문이 많을 때 Workbench의 드리프트 화면이 멈추던 문제와, 차트 옆의 표가 정렬한 뒤 행을 잃던 문제도 고쳤습니다. s1ops를 호출하는 코드가 있다면 업그레이드 전에 첫 목록을 읽어 주세요.

**기존 사용자에게 달라지는 점**

- **SDK 보고서를 쓰는 코드에서 타입 검사기가 새 오류를 낼 수 있습니다.** 실행할 때 달라지는 것은 다음 목록에 적은 `replaceable`뿐입니다. 그 목록의 함수들은 반환 타입이 `dict`나 `dict[str, Any]`에서 `TypedDict`로 바뀌었습니다. `dict[str, Any]`로 선언한 변수나 인자에는 이 보고서를 그대로 넣을 수 없고, 보고서에 직접 만든 키를 더할 수도 없습니다. 새 타입으로 선언하거나 `dict(report)`로 복사해서 쓰세요.
- **브라우저의 첫 번째 언어가 한국어면 Workbench와 실시간 모니터, 브라우저 데모가 한국어로 시작합니다.** 주소의 `?lang=en`이나 `?lang=ko`가 먼저입니다. Workbench와 모니터에서는 그다음으로 전에 고른 언어를 따르며, 데모는 고른 언어를 저장하지 않습니다.
- **세 가지 거부에서 발생하는 예외가 바뀝니다.** 전의 예외를 잡는 코드가 있다면 확인하세요.
  - `store.import_file`: 확장자가 `.csv`나 `.jsonl`이 아닌 파일이 없거나 읽을 수 없으면 `OSError`가 아니라 이름이 잘못됐다는 `ValueError`입니다.
  - `DecisionStore.verify_backup`과 `restore`: 백업 이름이 아닌 파일을 읽을 수 없으면 `OSError`가 아니라 `ValueError`입니다. 파일이 없으면 전과 같이 `OSError`입니다.
  - `combine_records`: 선택지가 4,096개를 넘는 질문은 `CombinedModelError`가 아니라 `CombineError`입니다.
- **드리프트 화면에서 내보낸 질문 표의 `model_changed`가 비어 있을 수 있습니다.** 한쪽에 답한 기록이 없을 때이며, JSON에서는 `null`, CSV에서는 빈 칸입니다. 전에는 늘 `yes`나 `no`였습니다. `s1 drift`와 `/api/drift`의 보고서는 그대로입니다.
- Python 3.11에서는 `typing-extensions`가 s1ops의 의존성으로 명시됩니다. pydantic이 이미 설치하던 패키지입니다.

**새로운 점**

- **SDK 보고서의 타입을 `s1ops`에서 가져올 수 있습니다.** 편집기와 타입 검사기가 보고서의 키를 알 수 있습니다.
  - `audit_group`: `AuditReport`, `after`에 확률을 넘기면 `FittedAuditReport`
  - `compare_records`: `CompareReport`, `check_policies`: `PolicyCheckReport`, `estimate_accepted`: `AcceptedEstimate`
  - `audit_drift`: `DriftAudit`, `DriftReport.as_dict`: `DriftReportDict`, `TrafficMonitor.as_dict`: `TrafficReport`
  - `DecisionStore`의 `report`, `datasets`, `analysis`, `logs`, `trace`, `verify_backup`: 차례로 `StoreReport`, `StoreDatasets`, `StoreAnalysis`, `StoreLogs`, `StoreTrace`, `BackupDetails`. 전과 같이 `report(since=...)`는 바뀐 것이 없으면 `None`을 돌려줍니다
  - 판단 결과의 `as_dict`: `GateDecisionDict`, `CompiledDecisionDict`, `CombinedDecisionDict`
  - `apply_fits(...).summary()`: `AppliedFitsSummary`, `select(...).as_dict()`: `SelectionCounts`, `certify_threshold(...).as_dict()`: `CertifiedThresholdDict`

  딕셔너리의 내용은 전과 같습니다. 다만 `compare_records`의 `replaceable`은 기준값을 NumPy 숫자로 넘겨도 항상 일반 `bool`입니다.
- **한국어 Workbench에서 질문 검사의 규칙 이름과 수정 방법을 한국어로 보여 줍니다.** 내보낸 파일은 영어 그대로입니다.

**고친 점**

- **질문이 수백 개여도 Workbench의 드리프트 화면이 멈추지 않습니다.** 질문이 여섯 개를 넘으면 비교 화면처럼 목록을 먼저 보여 주고, 고른 질문을 엽니다. 질문 1,000개일 때 Chrome에서 가장 길게 멈춘 시간이 2.8초에서 0.05초 미만으로 줄었습니다.
- **차트의 값을 담은 표가 정렬하거나 필터를 적용한 뒤에도 해당하는 행을 한 페이지에 모두 보여 줍니다.** 전에는 50행씩 페이지로 나뉘어 차트의 나머지 표시에 해당하는 행이 보이지 않았고, 학습 실행의 단계 기록은 정렬하기 전부터 그랬습니다. 내보낸 파일에는 영향이 없었습니다. 그릴 차트가 없을 때는 이런 표도 처음부터 페이지로 나눠 보여 줍니다.
- **파일을 확인하거나 가져올 때, 같은 프로세스가 기록 중인 모니터 저장소의 잠금이 풀리지 않습니다.** `DecisionStore.verify_backup`, `DecisionStore.restore`, `store.import_file`에 저장소의 데이터베이스 파일을 실수로 넘기면 생길 수 있던 문제입니다. 이제 파일을 열기 전에 이름부터 확인합니다. 확장자가 `.csv`나 `.jsonl`이면서 저장소의 데이터베이스를 가리키는 링크는 여전히 엽니다.
- **`s1 combine fit`과 `combine_records`가 선택지가 4,096개를 넘는 질문을 학습하기 전에 거부합니다.** 메시지에 한도를 적습니다. 선택지가 10,000개일 때 거부하기까지 메모리를 4.3GB 쓰던 것이 0.15GB로 줄었습니다.
- **Workbench의 표와 카드, 차트가 글자 방향 제어 문자를 `\u202e` 같은 이스케이프로 보여 줍니다.** 전에는 이 문자가 주변 글자의 순서를 바꿨습니다. 그룹 목록과 상태 줄에는 아직 문자가 그대로 들어갑니다. 표의 필터는 두 형태 모두로 찾습니다. CSV와 JSON으로 내보낸 파일에는 문자가 그대로 남고, 차트의 SVG와 PNG에는 화면에 보이는 대로 담깁니다.
- 한쪽에 답한 기록이 없을 때 드리프트 화면의 모델 배지와 질문 표가 모델이 바뀌었다거나 그대로라고 하지 않습니다. 보고서의 경보는 전과 같습니다. 이관율이 없는 이유도 알려 줍니다.
- 질문 ID나 모델 이름에 캐리지 리턴이 들어 있어도 Workbench에서 그 질문이 열리고, 표를 정렬하고 필터를 적용할 수 있습니다.
- 실시간 모니터에서 이름 없는 데이터셋에 적용한 필터가 언어를 바꿔도 사라지지 않습니다.

모니터 데이터베이스의 형식은 바뀌지 않습니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

## 0.29.0

This release fixes damage to the monitor's store on Docker Desktop: with 0.28.0 and earlier, a container that only watched a store could damage it while Python on the computer wrote. It also adds a beta estimate in `s1 drift` of whether accuracy has fallen, and an option that fails a build when a policy is not shown to keep its error budget. Upgrade the SDK and the image together, and read the first list before you upgrade.

**What changes for existing users**

- **Upgrade the SDK and the image together, with the monitor and every writer stopped.** A 0.28.0 container can still damage a store while a newer SDK writes it. What to do before and after is in the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade). [Upgrade a local monitor](docs/MONITOR.md#upgrade-a-local-monitor) has what is particular to this version: which side to open a store on first on Docker Desktop, and how to repair a store whose write was cut short. A store that 0.28.0 wrote needs no upgrade, and reading it makes no side its writer.
- **On Docker Desktop, one side writes a monitor store and the other only reads it.** The first side that tries to write or import keeps the store. After that, a write from the other side raises `StoreError` with the new `kind` `other_writer`. If Python on your computer is the writer, an import in the monitor's page is refused with a message that says where to import. Import files and make backups on the side that writes: if that is Python on your computer, use `store.import_file(...)` there. To change sides, stop every process that uses the store, on both sides and the monitor too, then call `DecisionStore.take_over(directory)` on the side that will write. The side is named in a new file, `decisions.sqlite3-writer`, next to the database. The name is macOS, Docker Desktop or the kernel's own, such as Linux, so two systems with the same name, such as two Linux virtual machines, are not kept apart. [Start locally](docs/MONITOR.md#start-locally)
- **The side that does not write reads with limits.** A read that a write lands in is repeated, and a store that is written without a pause can answer `busy` after 10 to 20 seconds. The monitor's page then says that it cannot refresh and keeps the last successful check. Try again when the writes pause. A write that is begun and undone during such a read is not noticed. It can spoil that one answer, never the file, so export where the store is written, or while nothing writes it, when an export has to be exact. An export from a side that is not the store's writer is written to a temporary file first: allow disk space for a large one. [Export a report](docs/MONITOR.md#export-a-report)
- **A store needs a file system with hard links,** as a backup already did. A new store is built under a scratch name and linked into place, and so is the file that names the writing side, at the first write to a store you already have.

**What is new**

- **`s1 drift` says whether accuracy seems to have fallen, when the reference records have labels (beta).** Each question of the report has a new field, `accuracy_drop`, with one entry per model that answered: a verdict, the estimated accuracy of both sides and the numbers behind it. The current records need no labels. It needs at least 300 labeled reference answers (more for a question with over 80 options) and 100 current ones of the same model, and says why when it does not run. In our final test (news categories, four models) it suspected a drop in 11.1% of comparisons where accuracy had fallen by less than 1 point or not at all, against alerts in 41.4% for Evidently's default test, and in 82.7% against 80.0% where it had fallen by 5 points or more. It misses many smaller falls, and its estimate of the drop is not the size of the fall. If another model answers under the same name, its verdict can be wrong in either direction. A change in what counts as right, with the same probabilities, cannot be seen without new labels. `status`, alerts, exit codes and `--fail-on-critical` do not change. [Accuracy drop](docs/REFERENCE.md#accuracy-drop-from-reference-labels-s1-drift)
- In Python, `audit_drift` returns the same field for each question. The report's new top-level `accuracy_drop` holds the limits the verdicts were made with.
- **`s1 policy check --require-budget` fails a build when a policy is not shown to keep its error budget.** It prints the same report and then exits `5` unless `meets_budget` is `true` for every policy in it, with one line that names each other policy and why. A `null` verdict fails too: a policy with no error budget, no labeled record or no accepted record is not shown to keep one. Without the option the command exits `0` whatever the verdict is, as before. [Held-out policy check](docs/REFERENCE.md#held-out-policy-check-s1-policy-check)
- **A new guide, [Run the checks in CI](docs/CI.md),** shows this check and `s1 drift --fail-on-critical` as GitHub Actions jobs, with an optional step that posts to a webhook you choose. s1ops itself sends nothing.

**What is fixed**

- **Watching a monitor store from a Docker Desktop container no longer damages it.** With 0.28.0 and earlier, a container that only read the store while Python on the computer wrote it took the write in progress for one that a crash had cut short, and undid it. In our test on macOS, with batches of 25,000 rows, the database was damaged in 3 of 3 runs. The 0.28.0 guide said that watching only reads, after a test in which the store had stayed intact. The side that does not write now opens the store read-only and waits while a write is in progress: in the same test the database stayed intact in 2 of 2 runs. A second side that tries to write, which damaged the database too, is now refused. With 0.28.0 or earlier, stop the monitor before you write from your computer.
- **The Workbench's Drift view shows N/A, not 0, for the PSI and JSD of a question with no answered record on a side,** in its table, its card and its exports (`null` in JSON, an empty cell in CSV). Sorted by PSI or JSD, such a question now comes last. The PSI and JSD that `s1 drift` and `/api/drift` report do not change.
- The Checkpoints view no longer says that weights differ when only the run ids differ. Its two notes now say that the weights may differ.

The monitor's database keeps its format. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

Docker Desktop에서 모니터 저장소가 손상되던 문제를 고친 릴리스입니다. 0.28.0까지는 내 컴퓨터의 Python이 기록하는 동안 컨테이너가 저장소를 지켜보기만 해도 손상될 수 있었습니다. `s1 drift`가 정확도 하락을 추정하는 베타 기능과, 정책이 오류 예산을 지킨다고 확인되지 않으면 빌드를 실패시키는 옵션도 추가했습니다. SDK와 이미지를 함께 업그레이드하고, 그 전에 첫 목록을 읽어 주세요.

**기존 사용자에게 달라지는 점**

- **모니터와 기록하는 프로그램을 모두 멈춘 뒤 SDK와 이미지를 함께 업그레이드하세요.** 새 SDK가 기록하는 동안 0.28.0 컨테이너가 읽으면 저장소가 손상될 수 있습니다. 업그레이드 전후에 할 일은 [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)에 있습니다. 이번 버전에서 따로 살필 점은 [모니터 업그레이드(영어)](docs/MONITOR.md#upgrade-a-local-monitor)에 있습니다. Docker Desktop에서 저장소를 어느 쪽에서 먼저 열지, 그리고 기록이 중간에 끊긴 저장소를 어떻게 복구하는지입니다. 0.28.0이 기록한 저장소는 업그레이드가 필요 없고, 읽기만 해서는 어느 쪽도 기록하는 쪽이 되지 않습니다.
- **Docker Desktop에서는 한쪽만 모니터 저장소에 기록하고, 다른 쪽은 읽기만 합니다.** 먼저 기록이나 파일 가져오기를 시도한 쪽이 계속 기록합니다. 그 뒤 다른 쪽에서 기록하면 `kind`가 새 값 `other_writer`인 `StoreError`가 발생합니다. 내 컴퓨터의 Python이 기록하는 쪽이라면 모니터 화면의 가져오기는 거부되며 어디서 가져와야 하는지 알려 줍니다. 파일 가져오기와 백업은 기록하는 쪽에서 하세요. 내 컴퓨터의 Python이 기록한다면 거기서 `store.import_file(...)`을 쓰면 됩니다. 기록하는 쪽을 바꾸려면 양쪽에서 이 저장소를 쓰는 프로그램을 모니터까지 모두 멈춘 뒤, 새로 기록할 쪽에서 `DecisionStore.take_over(directory)`를 호출하세요. 어느 쪽이 기록하는지는 데이터베이스 옆의 새 파일 `decisions.sqlite3-writer`에 남습니다. 이름은 macOS, Docker Desktop, 또는 Linux 같은 커널 이름이므로, Linux 가상 머신 두 대처럼 이름이 같은 두 곳 사이에서는 막아 주지 않습니다. [한국어 빠른 시작](docs/MONITOR.md#한국어-빠른-시작)
- **기록하지 않는 쪽의 읽기에는 한계가 있습니다.** 읽는 도중 기록이 들어오면 다시 읽으며, 쉬지 않고 기록하는 저장소에서는 10~20초 뒤 `busy`로 답할 수 있습니다. 이때 모니터 화면은 새로 고치지 못했다고 알리고 마지막으로 성공한 결과를 계속 보여 줍니다. 기록이 잠시 멈춘 뒤 다시 시도하세요. 읽는 도중 시작됐다가 취소된 기록은 알아채지 못합니다. 그 답 하나가 틀릴 수 있을 뿐 파일은 상하지 않으므로, 정확해야 하는 내보내기는 기록하는 쪽에서 하거나 기록이 없을 때 하세요. 저장소에 기록하는 쪽이 아닌 곳에서 내보내면 먼저 임시 파일에 쓰므로, 큰 내보내기에는 디스크 공간을 남겨 두세요. [보고서 내보내기(영어)](docs/MONITOR.md#export-a-report)
- **저장소에는 하드 링크를 지원하는 파일 시스템이 필요합니다.** 기존에도 백업에는 하드 링크가 필요했습니다. 새 저장소는 임시 이름으로 만든 뒤 제자리에 링크하고, 기록하는 쪽을 적는 파일도 이미 있는 저장소에 처음 기록할 때 같은 방식으로 만듭니다.

**새로운 점**

- **기준 기록에 정답이 있으면 `s1 drift`가 정확도가 떨어진 것으로 보이는지 알려 줍니다(베타).** 보고서의 질문마다 `accuracy_drop`이 새로 생겼습니다. 답한 모델별로 판정과 양쪽의 추정 정확도, 판정에 쓴 수치를 담습니다. 현재 기록에는 정답이 없어도 됩니다. 같은 모델의 답이 기준 기록에 정답과 함께 300건(선택지가 80개를 넘으면 더 많이), 현재 기록에 100건 있어야 하며, 모자라면 실행하지 않은 이유를 적습니다. 최종 시험(뉴스 분류, 모델 4개)에서 정확도가 떨어지지 않았거나 1점 미만으로 떨어진 비교에 하락을 의심한 비율은 11.1%(Evidently 기본 검정의 경보는 41.4%), 5점 이상 떨어진 비교에서는 82.7%(Evidently는 80.0%)였습니다. 더 작은 하락은 많이 놓치고, 추정한 하락 폭을 실제 크기로 보면 안 됩니다. 같은 이름으로 다른 모델이 답하면 판정이 어느 쪽으로든 틀릴 수 있습니다. 확률은 그대로인데 정답의 기준이 바뀐 경우는 새 정답 없이는 알 수 없습니다. `status`와 경고, 종료 코드, `--fail-on-critical`은 바뀌지 않습니다. [정확도 하락(영어)](docs/REFERENCE.md#accuracy-drop-from-reference-labels-s1-drift)
- Python에서는 `audit_drift`가 질문마다 같은 필드를 돌려줍니다. 보고서 최상위에 새로 생긴 `accuracy_drop`에는 판정에 쓴 기준값이 들어 있습니다.
- **`s1 policy check --require-budget`는 정책이 오류 예산을 지킨다고 확인되지 않으면 빌드를 실패시킵니다.** 같은 보고서를 출력한 뒤, 보고서의 정책 중 하나라도 `meets_budget`이 `true`가 아니면 종료 코드 `5`로 끝나고, 그런 정책과 이유를 한 줄로 알려 줍니다. `null` 판정도 실패입니다. 오류 예산이 없거나, 정답이 있는 기록이 없거나, 받아들인 기록이 없는 정책은 예산을 지킨다고 확인된 것이 아니기 때문입니다. 이 옵션이 없으면 지금처럼 판정과 상관없이 `0`으로 끝납니다. [보류 데이터로 정책 검사(영어)](docs/REFERENCE.md#held-out-policy-check-s1-policy-check)
- **새 안내서 [CI에서 검사 실행하기(영어)](docs/CI.md)**가 이 검사와 `s1 drift --fail-on-critical`을 GitHub Actions 작업으로 보여 줍니다. 원하는 웹훅으로 알리는 단계도 선택해서 넣을 수 있으며, s1ops가 직접 보내는 것은 없습니다.

**고친 점**

- **Docker Desktop 컨테이너에서 모니터 저장소를 지켜봐도 더 이상 손상되지 않습니다.** 0.28.0까지는 내 컴퓨터의 Python이 기록하는 동안 읽기만 하던 컨테이너가, 진행 중인 기록을 강제 종료로 끊긴 기록으로 잘못 보고 되돌렸습니다. macOS에서 25,000행씩 기록한 시험에서는 3번 중 3번 데이터베이스가 손상되었습니다. 0.28.0 안내서는 저장소가 온전했던 시험을 근거로, 지켜보는 것은 읽기만 한다고 안내했습니다. 이제 기록하지 않는 쪽은 저장소를 읽기 전용으로 열고 기록이 진행되는 동안 기다립니다. 같은 시험에서 데이터베이스는 2번 중 2번 온전했습니다. 두 번째로 기록을 시도하는 쪽도 손상의 원인이었는데, 이제 거부합니다. 0.28.0 이하에서는 내 컴퓨터에서 기록하기 전에 모니터를 멈추세요.
- **Workbench의 드리프트 화면이 한쪽에 답한 기록이 없는 질문의 PSI와 JSD를 0이 아니라 "해당 없음"(영어 화면에서는 N/A)으로 보여 줍니다.** 표와 카드, 내보낸 파일(JSON에서는 `null`, CSV에서는 빈 칸)이 모두 그렇습니다. PSI나 JSD로 정렬하면 이런 질문은 이제 맨 뒤에 옵니다. `s1 drift`와 `/api/drift`가 내는 PSI와 JSD 값은 바뀌지 않습니다.
- 체크포인트 화면이 실행 id만 다를 때 가중치가 다르다고 하던 것을 고쳤습니다. 두 안내문 모두 이제 가중치가 다를 수 있다고 설명합니다.

모니터 데이터베이스의 형식은 바뀌지 않습니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

## 0.28.0

This release adds two beta commands: `s1 compile` makes a small offline model from one question and your labels, and `s1 combine` merges the answers of several models. s1ops no longer installs scikit-learn, and a broken monitor database raises a new exception. Read the first list before you upgrade.

**What changes for existing users**

- **scikit-learn, and the packages only it needed (such as joblib), are no longer installed with s1ops.** If your program uses one of them and relied on s1ops to bring it in, add it to your own dependencies. SciPy 1.12 is now the oldest supported version (was 1.11). Isotonic fits from records and judge kappas came out the same on the versions we tested. An isotonic fit of a `Group` you build by hand with float32 probabilities is now computed in float64, which can change its calibration map.
- **`DecisionStore` raises `StoreError` when the database is busy or cannot be used,** where it raised SQLite's own errors. `StoreError` is a `sqlite3.OperationalError`, so code that catches that, `sqlite3.DatabaseError` or `sqlite3.Error` still works. If you retry on every `OperationalError`, you now also retry on a damaged file: retry only when `kind` is `"busy"`.
- **If you call the Workbench API yourself, a broken optional file may no longer be a 400.** `/api/compare` (shadow records, judge grades) and `/api/checkpoints` (training manifests, run records, promotion reports) now answer 200 and list the file in `unread_files`. In `/api/checkpoints`, a value the unread file could overturn is `null`, while a positive `n_trained_hits` stays and means "at least". Affected tables you export from Checkpoints then have a `files_not_read` column. Record files that `/api/checkpoints` reads, and the `records.jsonl` that `/api/compare` compares with the shadow records, are still a 400 when they cannot be read.
- **Error messages of the SDK name Python arguments instead of command-line options.** Exception types and attribute names have not changed, but code that compares the text of a message sees new words. The command line prints what it printed, except for lint rule JL002, below.
- **Two shortened options are now refused as ambiguous:** `--certify` cut short, such as `--cert`, because `--certify-method` now exists, and `s1 probe --c` for `--cap-usd`, because of `--compiled-model`. Write them out.

**What is new**

- **`s1 compile` turns one question and your labeled examples into a small model file (beta).** The file is at most 10 MB, answers on a CPU without a network, usually in under a millisecond, and holds the policy that says which answers to accept. The policy is certified on labels kept out of training, best a random draw of live texts (`--certify-states`); when that cannot be shown, it escalates everything, and the summary estimates how many labels to plan for or says why more labels alone may not be enough. It works from words and characters, so it suits topics, intents and pairs of records, not questions that need reasoning. This is the one place where s1ops trains a model. [Compile a question](docs/COMPILE.md)
- **`s1 probe --backend compiled --compiled-model FILE` answers with such a file,** at no cost. Add `--no-expand-probes` for a yes/no question. A text unlike the training texts gets no answer and the error code `unfamiliar_input`. The summary's `traffic` says when the batch as a whole no longer looks like the texts the policy was certified on.
- In Python: `compile_question`, `load_compiled`, `CompiledBackend` and `TrafficMonitor`, which raises an alarm when live texts no longer look like the certified ones. It can miss a small or slow change, and it does not see answers that became wrong while the texts look the same.
- **`s1 combine` merges the answers of several models to one question into one answer, with a policy of its own (beta).** `s1 combine fit` learns a weight for each model on a random 20% of your labeled items and certifies the policy on the rest, which the merge has not seen. Models that make different mistakes can so accept more answers at the same promise about errors. `s1 combine apply` writes the merged records, which `s1 policy check`, `s1 drift`, `s1 audit` and the exports read like any model's. An item that a model with a nonzero weight did not answer gets no merged answer and is escalated. [Combine models](docs/COMBINE.md)
- In Python: `combine_records`, `apply_combined` and `load_combined`, whose model merges and routes one item at a time.
- **`s1 policy tune --certify LEVEL --certify-method count` usually accepts more answers with the same promise.** It gains most with few labeled records. On 43 benchmark files it accepted 9.4% of answers on average, where the default accepted 6.8%. Over those files and eight more with yes/no questions, it accepted fewer in 6 of 408 settings (by more than 0.05 points). Choose the method before you see a result: trying both and keeping the better one is not covered by the promise. The policy's `certificate` then holds `"method": "count"`. `s1 promote` takes the option too. In Python: `tune_policy(group, certify=0.95, certify_method="count")` and `certify_threshold(confidence, correct, budget, method="count")`. As before, certifying a yes/no question with `s1 policy tune`, `s1 promote` or `tune_policy()` also needs `--noul-routing threshold` (`noul_routing="threshold"` in Python). [Proof](docs/CERTIFY_COUNT.md)
- **`check_training_overlap(groups, manifests)` brings the check of `--training-manifest` to Python.** It refuses groups that hold an item their model was trained on, by the manifests you pass; a model without one is not checked. Call it before `fit_group`, `audit_group` or `tune_policy`. `load_manifest_hashed`, `ManifestBuild` and `TrainingItem` can now be imported from `s1ops`. [From Python](docs/TRAINING.md#from-python)
- **The Workbench, the Live Monitor and the browser demo have a new look** with one set of light and dark colors. Keyboard focus and Windows high-contrast mode are easier to follow.

**What is fixed**

- **Compare and Checkpoints open when one of their optional files is broken.** A card names the file and the reason, and the rest is shown. While a training manifest is unread, no checkpoint is called held out.
- In the Live Monitor, a click on **More datasets** or **Previous datasets** is no longer lost when the page refreshes before the list arrives.
- Lint rule JL002 recommended `--reserved-slots`, an option that never existed. It now names `LintConfig(reserved_slots=...)`.
- The Korean upgrade guide now has two steps it left out: make the backup, and compare the data before you resume writes.

The monitor's store does not change. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

베타 명령 두 개가 추가된 릴리스입니다. `s1 compile`은 질문 하나와 정답으로 오프라인에서 쓰는 작은 모델을 만들고, `s1 combine`은 여러 모델의 답을 합칩니다. 이제 scikit-learn을 함께 설치하지 않으며, 모니터 데이터베이스에 문제가 있으면 새 예외가 발생합니다. 업그레이드하기 전에 첫 목록을 읽어 주세요.

**기존 사용자에게 달라지는 점**

- **s1ops를 설치해도 scikit-learn과 scikit-learn에만 필요하던 패키지(joblib 등)가 함께 설치되지 않습니다.** s1ops를 통해 설치된 이 패키지들을 쓰던 프로그램은 의존성에 직접 추가해야 합니다. 지원하는 가장 낮은 SciPy 버전은 1.12입니다(이전 1.11). 테스트한 버전에서는 기록으로 만든 isotonic 보정과 judge의 kappa가 이전과 같았습니다. float32 확률로 직접 만든 `Group`의 isotonic 보정은 이제 float64로 계산하므로 결과가 달라질 수 있습니다.
- **데이터베이스가 사용 중이거나 쓸 수 없는 상태이면 `DecisionStore`가 SQLite의 오류 대신 `StoreError`를 냅니다.** `StoreError`는 `sqlite3.OperationalError`의 하위 클래스이므로 이 예외나 `sqlite3.DatabaseError`, `sqlite3.Error`를 잡는 코드는 그대로 동작합니다. 모든 `OperationalError`에 재시도하는 코드라면 이제 손상된 파일에도 재시도하게 됩니다. `kind`가 `"busy"`일 때만 재시도하세요.
- **Workbench API를 직접 호출한다면, 선택 파일이 깨져도 400이 아닐 수 있습니다.** `/api/compare`(shadow 기록, judge grades)와 `/api/checkpoints`(학습 매니페스트, 학습 실행 기록, 승격 보고서)가 이제 200으로 답하고 그 파일을 `unread_files`에 적습니다. `/api/checkpoints`에서는 읽지 못한 파일 때문에 뒤집힐 수 있는 값이 `null`이 되고, 0보다 큰 `n_trained_hits`는 그대로 남아 "적어도 이만큼"을 뜻합니다. 이때 체크포인트 화면에서 내보낸 표 가운데 영향을 받는 표에는 `files_not_read` 열이 생깁니다. `/api/checkpoints`가 읽는 기록 파일이나 `/api/compare`가 shadow 기록과 비교할 `records.jsonl`을 읽을 수 없으면 여전히 400입니다.
- **SDK의 오류 메시지가 명령줄 옵션 대신 Python 인자를 알려 줍니다.** 예외 종류와 속성 이름은 그대로지만, 메시지 문구를 비교하는 코드에는 영향이 있습니다. 명령줄에 나오는 문구는 아래의 lint 규칙 JL002를 빼면 그대로입니다.
- **줄여 쓴 옵션 두 가지를 이제 거부합니다.** `--certify-method`가 생겨 `--cert`처럼 줄인 `--certify`를, `--compiled-model`이 생겨 `--cap-usd`를 줄인 `s1 probe --c`를 구분할 수 없기 때문입니다. 줄이지 말고 전부 적어 주세요.

**새로운 점**

- **`s1 compile`이 질문 하나와 정답이 달린 예시로 작은 모델 파일을 만듭니다(베타).** 파일은 최대 10MB이고, 네트워크 없이 CPU에서 대개 1밀리초 안에 답하며, 어떤 답을 받아들일지 정하는 정책도 담고 있습니다. 정책은 학습에 쓰지 않은 정답으로 검증하며, 실제로 들어오는 글에서 무작위로 뽑은 정답(`--certify-states`)을 쓰는 것이 가장 좋습니다. 기준을 충족한다고 보일 수 없으면 모든 답을 넘기고, 정답이 몇 개쯤 필요한지 또는 정답을 늘리는 것만으로 부족할 수 있는 이유를 요약에 알려 줍니다. 단어와 글자를 보고 답하므로 주제나 의도 분류, 두 기록의 비교에 맞고, 추론이 필요한 질문에는 맞지 않습니다. s1ops가 모델을 직접 학습시키는 유일한 기능입니다. [질문을 작은 모델로 만들기(영어)](docs/COMPILE.md)
- **`s1 probe --backend compiled --compiled-model FILE`로 이 파일의 답을 비용 없이 받을 수 있습니다.** 예/아니요 질문에는 `--no-expand-probes`를 함께 쓰세요. 학습한 글과 많이 다른 글에는 답하지 않고 오류 코드 `unfamiliar_input`을 남깁니다. 묶음 전체가 정책을 검증한 글과 달라졌으면 요약의 `traffic`이 알려 줍니다.
- Python에서는 `compile_question`, `load_compiled`, `CompiledBackend`와, 들어오는 글이 정책을 검증한 글과 달라 보이면 경보를 내는 `TrafficMonitor`를 쓸 수 있습니다. 작거나 느린 변화는 놓칠 수 있고, 글은 그대로인데 정답이 바뀐 경우는 알아채지 못합니다.
- **`s1 combine`이 한 질문에 대한 여러 모델의 답을 하나로 합치고, 합친 답에 쓸 정책도 만듭니다(베타).** `s1 combine fit`은 정답이 있는 항목의 20%를 무작위로 골라 모델마다 가중치를 정하고, 여기에 쓰지 않은 나머지 항목으로 정책을 검증합니다. 모델들이 서로 다른 곳에서 틀린다면, 오류에 대한 약속은 그대로 두고 더 많은 답을 받아들일 수 있습니다. `s1 combine apply`가 쓰는 합친 기록은 `s1 policy check`, `s1 drift`, `s1 audit`와 내보내기에서 다른 모델의 기록처럼 읽습니다. 가중치가 0이 아닌 모델 가운데 하나라도 답하지 않은 항목은 합친 답 없이 넘깁니다. [여러 모델 합치기(영어)](docs/COMBINE.md)
- Python에서는 `combine_records`, `apply_combined`와, 항목을 하나씩 합치고 정책까지 적용하는 모델을 읽는 `load_combined`를 쓸 수 있습니다.
- **`s1 policy tune --certify LEVEL --certify-method count`는 같은 약속을 지키면서 대개 더 많은 답을 받아들입니다.** 정답이 있는 기록이 적을 때 효과가 가장 큽니다. 벤치마크 파일 43개에서 받아들인 답이 평균 9.4%로, 기본 방식의 6.8%보다 많았습니다. 예/아니요 파일 8개를 더한 설정 408가지 중 6가지에서는 더 적었습니다(0.05%p 넘게 차이 난 경우). 방식은 결과를 보기 전에 정하세요. 둘 다 해 보고 더 나은 쪽을 고르면 약속이 성립하지 않습니다. 이 방식으로 만든 정책의 `certificate`에는 `"method": "count"`가 적힙니다. `s1 promote`에서도 쓸 수 있습니다. Python에서는 `tune_policy(group, certify=0.95, certify_method="count")`와 `certify_threshold(confidence, correct, budget, method="count")`를 쓰세요. `s1 policy tune`, `s1 promote`, `tune_policy()`로 예/아니요 질문을 검증할 때는 지금처럼 `--noul-routing threshold`(Python에서는 `noul_routing="threshold"`)도 필요합니다. [증명(영어)](docs/CERTIFY_COUNT.md)
- **`check_training_overlap(groups, manifests)`로 `--training-manifest`의 검사를 Python에서도 할 수 있습니다.** 넘겨준 매니페스트를 기준으로 모델이 학습한 항목이 든 그룹을 거부하며, 매니페스트가 없는 모델은 검사하지 않습니다. `fit_group`, `audit_group`, `tune_policy`보다 먼저 호출하세요. `load_manifest_hashed`, `ManifestBuild`, `TrainingItem`도 이제 `s1ops`에서 가져올 수 있습니다. [Python에서 쓰기(영어)](docs/TRAINING.md#from-python)
- **Workbench, 라이브 모니터, 브라우저 데모의 디자인이 바뀌었습니다.** 세 화면이 같은 밝은 색과 어두운 색을 쓰고, 키보드 포커스와 Windows 고대비 모드가 더 잘 보입니다.

**고친 점**

- **비교와 체크포인트 화면이 선택 파일 하나가 깨져 있어도 열립니다.** 파일 이름과 이유를 카드로 알려 주고 나머지를 보여 줍니다. 읽지 못한 학습 매니페스트가 있으면 어떤 체크포인트도 학습에 쓰지 않은 데이터로 평가했다고 표시하지 않습니다.
- 라이브 모니터에서 목록이 오기 전에 화면이 새로 고쳐져도 **다음 데이터셋**과 **이전 데이터셋** 클릭이 사라지지 않습니다.
- lint 규칙 JL002가 있지도 않은 `--reserved-slots` 옵션을 권하던 것을 고쳤습니다. 이제 `LintConfig(reserved_slots=...)`를 안내합니다.
- 한국어 업그레이드 안내에 빠져 있던 두 단계, 백업 만들기와 쓰기를 다시 시작하기 전의 데이터 비교를 넣었습니다.

모니터 저장소는 바뀌지 않습니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

## 0.27.0

This release changes the order in which `s1 labelaudit` lists suspected label errors and the limits at which `s1 drift` warns. More Workbench views open when an optional file is broken. Read the first list before you upgrade.

**What changes for existing users**

- **`s1 labelaudit` orders a question with three or more options by score alone.** Before, the given labels took turns, which pushes back errors that gather in a few labels. We measured it on 1,946 news texts with four labels, 383 of them labeled wrong by people: 92.5% of the first 100 candidates were real errors, up from 66.0% (mean of four models). In some tests with simulated errors the old order found more. The rule also covers `rank()`, `rank_with_skips()`, `build_sheet()` and the Workbench, so a new review sheet can hold other items. Questions with two options still take turns, unless they are ranked together with a question that has more. `--balance`, or `balance=True` in Python, gives the old order; the Workbench always uses the default. Scores do not change, and finished sheets and their keys still work. [Label ranking](docs/REFERENCE.md#label-ranking-s1-labelaudit)
- **Where labels do not take turns, equal scores now go by the label's probability,** lowest first, and only then by `item_id`. This includes `--no-balance` and `balance=False`. Candidates the model agrees with can come in another order.
- **`s1 drift` can say `WARN` where it said `OK`, and `OK` where it said `WARN`.** PSI now warns at p < 0.01 (was 0.05) and the Kolmogorov-Smirnov test at p < 0.05 (was 0.01); how large a shift must be has not changed. `CRITICAL` is raised in the same cases as before, so `--fail-on-critical` is unaffected. We checked the new limits on two sets of files with simulated falls in accuracy, and **they missed one of the four criteria we had set**: on yes/no files with 100 or 300 records a side, falls were found less often than in 0.26.0. With 1,000 records a side they were found more often in both sets, while a question that had not changed got a warning in 3.3% and 3.8% of runs, up from 0.6% and 0.9%. PSI alerts now show the limit instead of the p-value. [Drift alerts](docs/REFERENCE.md#drift-alerts-need-evidence-s1-drift)
- **`s1 labelaudit patch` and `pull` accept records they refused before.** They compare labels only for the reviewed items, so another model's different label on an item outside the review no longer stops them. `patch` also takes a file that was corrected in part: each labeled row of a reviewed item may hold the reviewed label or the reviewer's answer, and every row that holds the reviewed label gets the answer, whichever model answered it. Any other label is still refused. `pull` still needs the answered records of a reviewed item to agree on its label.
- **More Workbench views open when an optional file cannot be read.** They are shown without that file, under a card that names it and says why. This covers the policy file (Simulator, Drift, Checkpoints), the fit file (Overview, Calibration, the label ranking, which then uses raw probabilities), the features file (Slices, where each group then shows its answerability only) and the probe records (Lint, which keeps its question findings). Exports of the drift, calibration, label ranking and answerability tables then have an extra column that says `not read`. Other files, such as judge grades and training manifests, still give an error in their own views.
- **API clients: a broken optional file is no longer always a 400.** When a request reads one of the files above and cannot, `/api/simulate-policy`, `/api/drift/histograms`, `/api/checkpoints`, `/api/overview`, `/api/audit`, `/api/labelaudit`, `/api/slices` and `/api/lint` answer 200 and list the file in `unread_files`. `has_fit` in `/api/overview` can be `null`. `/api/drift` still answers 400 for a policy file it cannot read, and so does `/api/simulate-policy` when it needs the file its `s1 policy tune` command writes and cannot read that. A `records.jsonl` that cannot be read is still a 400.
- **The Workbench refuses a features or judge grades file that is nested too deeply or holds a lone surrogate** (half of a UTF-16 pair, such as `"\ud800"`). Such a file could end in a server error. Now Slices opens without the features file, and `/api/compare` answers 400 for the judge grades. The whole file is refused, also when the surrogate is in a field the view does not use. The CLI has not changed.
- **Judge grades have a range, and a criterion is text.** `s1 judge audit` and the Workbench's Compare view now take integer grades from 0 to 1,000 and a `criterion` that is a string or left out. A larger grade, or a `criterion` that is a number, `null` or anything else, is refused with the file's name; before, such a `criterion` was turned into text, so `1` and `"1"` became one criterion. A huge grade could use gigabytes of memory or end in a server error or a traceback. In Python, `agreement`, and `by_criterion` when it is given rows, raise `ValueError` for more than 1,001 `levels`.

**What is new**

- **`s1 drift --calibrated` estimates accuracy without labels.** `expected_accuracy_ref` and `expected_accuracy_cur` are the mean of the highest calibrated probability of each answered record on that side. The estimate can miss a real fall, changes no status and is not the accuracy of a policy's decisions. In Python, use `audit_drift(..., use_calib=True)`. Each question of a drift report has both fields; they are `null` for a raw comparison, the default, and for a side without an answer. [How far it was off](docs/REFERENCE.md#expected-accuracy-without-labels-s1-drift---calibrated)
- **Python 3.15 is supported and tested.** Before, every `s1` command run from a checkout failed there.
- `s1 labelaudit rank` and, when there are records to rank, `/api/labelaudit` say in `balance` whether the labels took turns.

**What is fixed**

- The guide for corrected labels now says to run `s1 apply` with the new fit before `s1 policy tune --use-calib`. Without that step the policy is tuned on the old fit's probabilities. The gate refuses such a policy when the fit it names differs from the one you load, but it cannot tell when the records were calibrated by a version that did not yet name the fit in them.
- When `s1 labelaudit sheet` or `s1 policy sample` cannot write both of its files, it checks that a file is its own before removing it. Before, it could delete another review's key if the output folder was replaced meanwhile. A file it cannot check or remove is left in place.
- The Docker image is built on a newer `python:3.12-slim`.

The monitor's store does not change. See the [installation and upgrade guide](docs/WORKBENCH.md#install-and-upgrade).

`s1 labelaudit`가 정답 오류 후보를 보여 주는 순서와 `s1 drift`의 경고 기준이 달라지는 릴리스입니다. 선택 파일이 깨져 있어도 열리는 Workbench 화면이 늘었습니다. 업그레이드하기 전에 첫 목록을 읽어 주세요.

**기존 사용자에게 달라지는 점**

- **`s1 labelaudit`는 선택지가 세 개 이상인 질문을 점수순으로만 정렬합니다.** 이전에는 정답 종류마다 번갈아 뽑아서, 몇몇 정답에 몰린 오류가 뒤로 밀렸습니다. 정답이 네 종류인 뉴스 1,946건(사람이 잘못 붙인 정답 383건)에서 재 보니, 상위 후보 100건 중 실제 오류가 66.0%에서 92.5%로 늘었습니다(모델 네 개의 평균). 오류를 인위적으로 넣은 일부 실험에서는 이전 방식이 오류를 더 많이 찾았습니다. 이 규칙은 `rank()`, `rank_with_skips()`, `build_sheet()`와 Workbench에도 적용되므로, 새로 만드는 검토 시트에는 다른 항목이 담길 수 있습니다. 선택지가 두 개인 질문은 선택지가 더 많은 질문과 함께 정렬하지 않는 한 지금처럼 번갈아 뽑습니다. 이전 순서는 `--balance`나 Python의 `balance=True`로 쓸 수 있고, Workbench는 항상 기본값을 씁니다. 점수는 바뀌지 않으며, 검토를 마친 시트와 키도 그대로 쓸 수 있습니다. [정답 순위](docs/REFERENCE.md#label-ranking-s1-labelaudit)
- **정답 종류를 번갈아 뽑지 않을 때는 점수가 같은 후보를 정답의 확률이 낮은 순으로 정렬하고,** 그다음에 `item_id`로 정렬합니다. `--no-balance`와 `balance=False`를 쓸 때도 마찬가지입니다. 모델의 답과 정답이 같은 후보의 순서가 달라질 수 있습니다.
- **`s1 drift`에서 `OK`이던 비교가 `WARN`으로, `WARN`이던 비교가 `OK`로 바뀔 수 있습니다.** 이제 PSI는 p < 0.01(이전 0.05), 콜모고로프-스미르노프 검정은 p < 0.05(이전 0.01)에서 경고합니다. 변화가 얼마나 커야 하는지는 그대로입니다. `CRITICAL`이 되는 경우도 이전과 같으므로 `--fail-on-critical`에는 영향이 없습니다. 정확도 하락을 모의한 파일 두 묶음으로 새 기준을 확인했는데, **미리 정한 조건 네 가지 중 하나를 충족하지 못했습니다.** 기록이 100건이나 300건씩인 예/아니요 파일에서는 하락을 감지한 비율이 0.26.0보다 낮았습니다. 1,000건씩일 때는 두 묶음 모두 하락을 더 자주 찾았지만, 변화가 없는 질문에 경고한 비율도 0.6%와 0.9%에서 3.3%와 3.8%로 늘었습니다. PSI 경고는 p 값 대신 기준을 보여 줍니다. [드리프트 경고](docs/REFERENCE.md#drift-alerts-need-evidence-s1-drift)
- **`s1 labelaudit patch`와 `pull`이 이전에 거부하던 기록을 받습니다.** 검토한 항목의 정답만 비교하므로, 검토하지 않은 항목에 다른 모델의 정답이 다르게 적혀 있어도 멈추지 않습니다. `patch`는 일부만 고친 파일도 받습니다. 검토한 항목에서 정답이 있는 행에는 검토한 정답이나 검토자의 답이 적혀 있으면 되고, 검토한 정답이 적힌 행은 어느 모델이 답했든 검토자의 답으로 바뀝니다. 그 밖의 정답은 여전히 거부합니다. `pull`은 여전히 검토한 항목에 답한 기록끼리 정답이 같아야 합니다.
- **선택 파일을 읽을 수 없어도 열리는 Workbench 화면이 늘었습니다.** 그 파일 없이 화면을 보여 주고, 파일 이름과 이유를 카드로 알려 줍니다. 정책 파일(자동 분류 시뮬레이터, 드리프트, 체크포인트), 보정 파일(개요, 신뢰도 보정, 정답 순위. 정답 순위는 원래 확률을 씁니다), features 파일(구간 분석. 그룹마다 답변 가능성만 보여 줍니다), probe 기록(질문 검사. 질문에서 찾은 문제는 그대로 보여 줍니다)이 해당합니다. 이때 드리프트, 보정, 정답 순위, 답변 가능성 표를 내보내면 추가된 열에 `not read`가 적힙니다. judge grades나 학습 매니페스트 같은 다른 파일은 여전히 해당 화면에서 오류가 납니다.
- **API를 직접 호출한다면, 선택 파일이 깨져도 400이 아닐 수 있습니다.** 요청을 처리하면서 위의 파일을 읽으려다 실패하면 `/api/simulate-policy`, `/api/drift/histograms`, `/api/checkpoints`, `/api/overview`, `/api/audit`, `/api/labelaudit`, `/api/slices`, `/api/lint`가 200으로 답하고 그 파일을 `unread_files`에 적습니다. `/api/overview`의 `has_fit`은 `null`일 수 있습니다. 정책 파일을 읽을 수 없을 때 `/api/drift`는 여전히 400으로 답합니다. `/api/simulate-policy`도 화면에 나온 `s1 policy tune` 명령이 쓰는 파일이 필요한데 읽을 수 없으면 400으로 답합니다. `records.jsonl`을 읽을 수 없을 때도 여전히 400입니다.
- **Workbench는 너무 깊게 중첩되었거나 짝이 없는 서로게이트(`"\ud800"`처럼 UTF-16 쌍의 한쪽만 있는 값)가 든 features와 judge grades 파일을 거부합니다.** 이전에는 이런 파일 때문에 서버 오류가 날 수 있었습니다. 이제 구간 분석은 features 파일 없이 열리고, `/api/compare`는 judge grades에 대해 400으로 답합니다. 화면이 쓰지 않는 필드에만 서로게이트가 있어도 파일 전체를 거부합니다. CLI는 바뀌지 않았습니다.
- **judge grades의 등급에 범위가 생겼고, `criterion`은 문자열이어야 합니다.** `s1 judge audit`과 Workbench의 비교 화면은 이제 0부터 1,000까지의 정수 등급과, 문자열이거나 생략된 `criterion`만 받습니다. 더 큰 등급이나 숫자, `null` 등 문자열이 아닌 `criterion`이 있으면 파일 이름을 알려 주고 거부합니다. 이전에는 이런 `criterion`을 문자열로 바꿨기 때문에 `1`과 `"1"`이 한 기준으로 합쳐졌습니다. 아주 큰 등급은 메모리를 수 GB까지 쓰거나 서버 오류나 traceback으로 끝날 수 있었습니다. Python에서는 `agreement`와, 행이 있을 때의 `by_criterion`이 `levels`가 1,001을 넘으면 `ValueError`를 냅니다.

**새로운 점**

- **`s1 drift --calibrated`가 정답 없이 정확도를 추정합니다.** `expected_accuracy_ref`와 `expected_accuracy_cur`는 기준 기록과 현재 기록에서 각각, 답변이 있는 기록마다 가장 높은 보정 확률을 골라 평균한 값입니다. 실제 하락을 놓칠 수 있고, 상태를 바꾸지 않으며, 정책이 내린 판정의 정확도가 아닙니다. Python에서는 `audit_drift(..., use_calib=True)`를 쓰세요. 보고서의 질문마다 두 필드가 있으며, 기본값인 원래 확률 비교이거나 그쪽에 답변이 없으면 `null`입니다. [실제와의 차이](docs/REFERENCE.md#expected-accuracy-without-labels-s1-drift---calibrated)
- **Python 3.15를 지원하고 테스트합니다.** 이전에는 저장소에서 실행하는 모든 `s1` 명령이 3.15에서 실패했습니다.
- `s1 labelaudit rank`는 정답 종류를 번갈아 뽑았는지 `balance`로 알려 줍니다. `/api/labelaudit`도 정렬할 기록이 있으면 알려 줍니다.

**고친 점**

- 정답을 고친 뒤에는 `s1 policy tune --use-calib` 전에 새 보정으로 `s1 apply`를 실행하도록 안내를 고쳤습니다. 이 단계를 빼면 정책이 이전 보정의 확률로 튜닝됩니다. 정책에 적힌 보정이 함께 불러온 보정과 다르면 게이트가 거부하지만, 어떤 보정을 썼는지 기록에 남기지 않던 버전으로 보정한 기록이라면 알아채지 못합니다.
- `s1 labelaudit sheet`나 `s1 policy sample`이 두 파일을 모두 쓰지 못하면, 직접 만든 파일인지 확인한 뒤에 지웁니다. 이전에는 그사이 출력 폴더가 바뀌면 다른 검토의 키를 지울 수 있었습니다. 확인하거나 지울 수 없는 파일은 그대로 둡니다.
- Docker 이미지가 더 새로운 `python:3.12-slim`을 씁니다.

모니터 저장소는 바뀌지 않습니다. [설치 및 업그레이드](docs/WORKBENCH.md#install-and-upgrade)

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
