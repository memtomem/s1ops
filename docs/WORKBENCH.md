# Local workbench

[Documentation](README.md) / [Repository](../README.md)

## Language / 언어

Choose **English** or **한국어** in the Workbench header. The choice stays in this browser
when storage is available. To share a view in a specific language, put `?lang=ko` or
`?lang=en` before its hash, for example `/?lang=ko#/policy`. An explicit link takes
precedence over the saved choice. With neither, the Workbench and the live monitor start in
English; since 0.30.0, they start in Korean when the browser's first language is Korean. The browser demo keeps no
choice: it starts in the link's language, else in the browser's, each time it is opened.

상단에서 **한국어**를 선택하세요. 언어를 바꿔도 현재 탭과 검토 답변이 유지됩니다.
링크에 `?lang=`이 없고 전에 고른 언어도 없으면 영어로 시작합니다. 0.30.0부터는 브라우저의 첫 번째 언어가 한국어일 때 한국어로 시작합니다.
브라우저 데모는 고른 언어를 저장하지 않으므로, 열 때마다 링크의 언어나 브라우저의 언어로 시작합니다.
모델 이름, 질문, 서버 진단 원문과 실행 명령은 원래 표기를 유지합니다. 다만 0.30.0부터 글자 방향을 바꾸는 제어 문자는
표와 카드, 차트에서 `\u202e` 같은 이스케이프로 보여 줍니다. CSV와 JSON으로 내보낸 파일에는 원래 값이 그대로 들어가고, 차트의 SVG와 PNG에는 화면에 보이는 대로 담깁니다.
역시 0.30.0부터 질문 검사의 규칙 이름과 수정 방법은 한국어로 표시하고, 표의 필터도 화면에 보이는 한국어로 찾습니다.
개별 검사 메시지는 원문을 유지합니다. 정렬과 내보내기에는 영어 원문을 씁니다. 규칙 목록은 규칙 이름과
수정 방법을, 검사 결과는 수정 방법을 내보냅니다.
[한국어 데모](https://memtomem.github.io/s1ops/?lang=ko)의 자동 분류, 신뢰도 보정,
드리프트를 설치형의 **자동 분류 시뮬레이터**, **신뢰도 보정 및 잡음 기준**,
**드리프트 및 카나리 모니터**에서 더 자세히 분석할 수 있습니다.

Names, questions and the server's messages are shown as they were sent, except that since 0.30.0 a character which
changes the direction of text is shown as its escape, such as `\u202e`, in tables, cards and charts. CSV and JSON
exports hold the value as sent; a chart's SVG or PNG shows what the page shows.

## Install and upgrade

Run Docker on your computer. The image includes the Workbench and CLI. The optional
Python SDK installs separately. Use Python 3.11 or later in a virtual environment.

Docker를 실행한 뒤 아래 명령으로 합성 데이터가 담긴 Workbench를 시작하세요.
CLI도 이미지에 포함됩니다. Python SDK만 사용할 때는 Docker 없이 Python 3.11 이상
가상 환경에서 아래 pip 명령만 실행하세요.

```bash
docker run --rm -p 127.0.0.1:28765:8765 ghcr.io/memtomem/s1ops-community:0.30.0
```

Open `http://127.0.0.1:28765/?lang=en` on the same computer. Stop with Ctrl+C.
한국어 화면은 같은 컴퓨터에서 `http://127.0.0.1:28765/?lang=ko`로 접속하세요.
종료하려면 Ctrl+C를 누르세요. 임시 데모의 데이터는 저장되지 않습니다.

```bash
python -m pip install --upgrade s1ops==0.30.0
```

**Upgrading from 0.22.0, 0.23.0, 0.24.0, 0.25.0, 0.26.0, 0.27.0, 0.28.0 or 0.29.0** · Stop the monitor and all writers, then make a
[verified backup](MONITOR.md#back-up-and-restore). Keep the original directory and test on a copy. If the
backup is refused although every process has stopped, [repair a copy first](MONITOR.md#upgrade-a-live-monitor).
Start the new image with the same mount paths, user and bridge key. Compare
dataset counts and a report before resuming writes. To roll back, stop the new
container and every writer, and use your previous image and the SDK of the same version with the untouched original. With 0.28.0 or earlier on Docker Desktop,
[stop the monitor before you write from your computer](MONITOR.md#start-locally). None of 0.23.0, 0.24.0,
0.25.0, 0.26.0, 0.27.0, 0.28.0, 0.29.0 and 0.30.0 changes the format of the monitor's store. Since 0.29.0, only one side [writes a store on Docker Desktop](MONITOR.md#start-locally), so upgrade the SDK and the image together. From 0.21.0, also read [monitor upgrades](MONITOR.md#upgrade-a-live-monitor).

**0.22.0, 0.23.0, 0.24.0, 0.25.0, 0.26.0, 0.27.0, 0.28.0 또는 0.29.0에서 업그레이드** · 모니터와 기록 작업을 모두 중지한 뒤 [백업을 만들고 검증](MONITOR.md#back-up-and-restore)하세요.
모든 프로세스를 멈췄는데도 백업이 거부되면 [복사본을 먼저 복구](MONITOR.md#upgrade-a-live-monitor)하세요.
원본 폴더는 그대로 보관하고 복사본으로 시험하세요. 복사본을 기존과 같은 경로에 마운트하고, 같은 사용자와 인증 키로 새 이미지를 실행하세요.
기록을 다시 시작하기 전에 데이터셋별 건수와 리포트를 비교하세요. 이전 버전으로 되돌리려면 새 컨테이너와 기록하는 프로그램을 모두 중지하고, 손대지 않은 원본 폴더를 이전 이미지와 같은 버전의 SDK로 사용하세요. Docker Desktop에서 0.28.0 이하를 쓸 때는 [내 컴퓨터에서 기록하기 전에 모니터를 멈추세요](MONITOR.md#한국어-빠른-시작).
0.23.0, 0.24.0, 0.25.0, 0.26.0, 0.27.0, 0.28.0, 0.29.0, 0.30.0은 모니터 저장소의 형식을 바꾸지 않습니다. 0.29.0부터 [Docker Desktop에서는 한쪽만 저장소에 기록](MONITOR.md#한국어-빠른-시작)하므로 SDK와 이미지를 함께 업그레이드하세요. 0.21.0에서 올린다면 [모니터 업그레이드](MONITOR.md#upgrade-a-live-monitor)도 확인하세요.

## Try the browser demo

[Launch the Community demo](https://memtomem.github.io/s1ops/) or open [the standalone HTML file](../demo/index.html)
from a local checkout in a browser. No Python or local server is required.

### Compare two routing policies

On **Routing**, press **Reset** and compare **Balanced** (균형) with **Strict** (엄격).
The same System 1 predictions are used in both rows. Only the confidence cutoff changes.

| Reference, 1,200 synthetic tickets | Accepted | Accepted accuracy | Accepted errors | Escalated |
| --- | ---: | ---: | ---: | ---: |
| Balanced (80%) | 731 | 90.3% | 71 | 469 |
| Strict (95%) | 180 | 97.8% | 4 | 1,020 |

Strict leaves 67 fewer errors in the accepted queue and escalates 551 more tickets.
If System 2 can handle only 500 tickets per batch, Balanced fits
that limit but Strict exceeds it by 520. Check whether 71 accepted errors
are acceptable before choosing Balanced. If neither policy meets both limits,
try another cutoff or improve the model.

**Accepted accuracy** covers only accepted tickets. **Escalated**
counts handoffs. The demo does not run a second model or measure how many
handoffs it resolves correctly. Choose **Current** and repeat the comparison
to see how the same rule behaves when the incoming tickets change.

### Explore individual tickets

Use **Quick start** to try three actions. On narrow screens, open **Views** to find it.
Press `?` for keyboard shortcuts, `[` or `]` to switch views, and `/` to focus the ticket filter.

1. In **Routing**, change the confidence threshold. Only predictions at or above it are accepted.
   Filter by **Accepted errors** to inspect incorrect predictions.
2. In **Calibration**, compare confidence with observed accuracy and **ECE**. Each bar pair covers a five-point band.
3. In **Drift**, compare reference and current cohorts. Choose **Current** to inspect the shifted tickets.
   **Reset** restores **Reference**, the 80% threshold and the system theme.

Select a chart bar or open **Explore tickets by confidence** to filter the table by score.
A **Drift** bar also selects its cohort. Clear the score with **×**. Use **Compact rows**
and **Rows** to adjust density and page size independently.

In **Drift**, choose **Inspect changed tickets**. **New errors** finds predictions that were
correct in reference and incorrect in current. **Newly escalated** finds tickets that dropped
below the current routing threshold. **Both changes** shows the overlap. The counts respect
the score and decision filters for the selected dataset. **All matches** keeps those filters.

Open a ticket ID to compare its prediction, confidence and routing decision before and after drift.
Use **Previous** and **Next** to move through all matching tickets, including those on other pages.
**Preview threshold** changes only the comparison. Press **Esc** to return to the original table.

Each cohort contains 1,200 deterministic synthetic tickets. The demo runs in memory, accepts no uploads
and makes no API calls. Reloading discards changes. The full local workbench below supports your own data.

## Try a temporary local workspace

Follow the [Docker quickstart](../README.md#workbench-and-cli-in-docker). The image's
default command creates a temporary synthetic workspace with a twelve-item review
exercise. The container serves an in-memory copy of the exercise through the mapped port.
The default startup command does not mount your data or read a user-supplied sheet.

Use the Overview shortcuts to explore Calibration, Simulator, Drift and Blind review.
Practice answers survive changes of view in this tab. Reloading clears them. Ctrl+C
stops the server. Downloads are yours to keep.

## Connect SDK records

For growing datasets use the [live monitor](MONITOR.md). It includes
CSV and JSONL imports, automatic checks, and downloadable quality reports.
[Start locally](MONITOR.md#start-locally) starts it in a separate terminal. Use **Connect data**
and [compare periods](MONITOR.md#compare-periods-in-the-live-monitor) without exporting a snapshot.

Follow [From SDK to first analysis](../README.md#from-sdk-to-first-analysis). The commands
run on your host in the same directory, and need no source checkout. The last command opens a separate read-only
workspace at `http://127.0.0.1:8775/`. Mount the containing directory so new snapshots
are visible. Press **Refresh** after each [SDK batch](PYTHON.md#sync-a-batch-and-add-labels-later).

With records and no fit or policy, **Decision quality** counts failed requests
separately from answered calls awaiting labels. For each question, served model and
primitive, raw accuracy compares the first highest-probability class with known
labels. Latency p95 uses nearest rank over valid measured answers. Missing measurements
show N/A. For one labeled group, open **Calibration** directly. Use a separate
held-out sample for fitting. **Advanced CLI steps** lists optional artifacts.

## Open a workspace

Use [Keep a workspace](../README.md#keep-a-workspace) to mount a dedicated directory
read-only. Open `http://127.0.0.1:28765/` on the same machine. If the port is busy, use
`-p 127.0.0.1:28767:8765` and visit port 28767. Check that Docker is running and the
terminal still shows the server running. A browser on another machine has a different localhost, and since
0.26.0 the Workbench answers only `127.0.0.1` and `localhost`: a request that names another
host or address, or carries a header proxies add (`Forwarded`, `Via`, `X-Real-IP`,
`X-Forwarded-*`), gets a 403 that says so.

The examples below use paths **inside** the container. For CLI commands, open a
[container shell](CLI.md#cli-walkthrough). To view categorical data, replace the part
after the image name in the saved workspace command with the following arguments.

```bash
s1 web --host 0.0.0.0 --workspace s1-demo --records s1-demo/records_categorical.jsonl \
  --fit s1-demo/fits_categorical.json --policy s1-demo/policy_categorical.json
```

A command copied from the Simulator comes in one of two forms. One that starts with
`docker run` is for the host: run it from the host folder mounted at `/data`. The image
serves it from 0.23.0 on, for a workspace and records file at or under `/data`.
One that starts with `cd` uses paths inside the container (0.22.0 and earlier, the temporary
demo, or another mount point). Run it in a [CLI shell](CLI.md#cli-walkthrough) with the same workspace
mounted at the same path and permission to write the output. For temporary synthetic data, use
`docker exec -it CONTAINER sh` while the demo is running. Those results disappear when the
container exits.

### Authenticated Docker bridge

The default bridge changes the client address. Enable the authenticated mode explicitly
for file-backed review or project management. Use a trusted local machine and Docker
network. HTTP Basic sends a reusable credential without transport encryption. Never
publish to a LAN, route through a proxy or share this network with untrusted containers.
The application cannot verify Docker's host-side port mapping.

Generate a new random key outside the checkout and the data directory. On macOS or
Linux, run from the folder that holds `s1-data`, in one shell.

```bash
mkdir -p s1-data s1-state
secrets_dir=$(mktemp -d)
(umask 077 && openssl rand -hex 32 > "$secrets_dir/password")
image=ghcr.io/memtomem/s1ops-community:0.30.0
owner="$(id -u):$(id -g)"
echo "Password file at $secrets_dir/password"
```

Open `http://127.0.0.1:8765/` in a private browser window after starting either server.
Enter username `s1ops` and the contents of the printed password file in the browser prompt. The server keeps this
terminal, so read the file from another one.
Do not put passwords in URLs, shell arguments, environment variables, logs or source control.
Close the private window and stop the container when finished. Use a fresh key for a new
session. The server reads the key once at startup. Restart to rotate it.

To approve, schedule or revoke aggregate reports, use the
[single-workspace sharing setup](SHARING.md#manage-sharing-in-the-workbench).
The default server, registry and temporary demo have no sharing endpoint.

#### Review a file

Use an existing blind sheet, or make one from the sample in [Keep a workspace](../README.md#keep-a-workspace):

Give `s1 labelaudit sheet` new `-o` and `-k` file names each time, also when you run this example again. Up to 0.25.0 it replaces existing files, a finished sheet and its key included. Since 0.26.0 it refuses with exit 1, and only your own user can read the two files it writes.

```bash
docker run --rm --network none --user "$owner" -v "$PWD/s1-data:/data" "$image" \
  s1 labelaudit sheet s1-demo/records.jsonl --states s1-demo/states_local.jsonl \
  --questions s1-demo/questions.json --fit s1-demo/fits.json \
  -o s1-demo/blind_sheet.md -k s1-demo/blind_key.json --top 6 --controls 6
```

The path below assumes `s1-data/s1-demo/blind_sheet.md`. Mount a directory containing
only data approved for review. Keep original state files and the separate answer key
out of this directory when working with real data.

```bash
docker run --rm --read-only --tmpfs /tmp:rw,nosuid,nodev,size=128m --cap-drop ALL --security-opt no-new-privileges \
  --user "$owner" -p 127.0.0.1:8765:8765 \
  -v "$secrets_dir/password:/run/secret:ro" -v "$PWD/s1-data:/data:ro" \
  "$image" s1 web --host 0.0.0.0 --bridge-key-file /run/secret \
  --workspace /data/s1-demo --sheet /data/s1-demo/blind_sheet.md
```

Select **Blind Sheet Review**. Answers are kept in tab memory in bridge mode. Download the sheet
before reloading or closing. The mounted source stays unchanged. Stop with Ctrl+C.

#### Manage projects

Initialize the registry once. Skip the first command if the file already exists.
Mount only the state directory writable. SQLite needs space for its journal.

```bash
docker run --rm --network none --user "$owner" -v "$PWD/s1-state:/state" \
  "$image" s1 project init /state/projects.db
docker run --rm --read-only --tmpfs /tmp:rw,nosuid,nodev,size=128m --cap-drop ALL --security-opt no-new-privileges \
  --user "$owner" -p 127.0.0.1:8765:8765 \
  -v "$secrets_dir/password:/run/secret:ro" -v "$PWD/s1-data:/data:ro" \
  -v "$PWD/s1-state:/state" "$image" s1 web --host 0.0.0.0 \
  --bridge-key-file /run/secret --db /state/projects.db
```

Under **Add a project**, register an existing directory such as `/data/s1-demo` with slug
`sample`. Use container paths. Removing a registration leaves the workspace intact.
Use only trusted workspaces without symbolic links to other mounts. A separate
[SDK example](SHARING.md) shows how to accumulate data in a new project.

Without the key option, file-backed review and registry still require direct loopback.

`--records`, `--fit`, `--policy` and `--canary` each replace one of the workspace's file names (`records.jsonl`, `fits.json`, `policy.json`, `records_canary.jsonl`); a path is taken relative to the current directory, not `--workspace`, and the other files keep their default names.

When you mix files from different runs, views match rows by their identifiers. For example, Drift compares the questions both record files hold and routes each group by its own policy, Compare pairs `records_kev.jsonl` with the records by `(dataset, item_id, question_id)`, and Slices looks each record's features up in `features.jsonl` by `(dataset, item_id)` (by `item_id` alone for a features row without a dataset), leaving a record without a features row in the default slice.

The demo has no categorical canary, so with `--records s1-demo/records_categorical.jsonl` alone Drift compares it with the noul `records_canary.jsonl` and shows no shared question, and the label ranking in Slices is a 400, since it calibrates every ranked group and the workspace's `fits.json` has no fit for these: pass `--fit s1-demo/fits_categorical.json` too.

## Read the workspace checks

The Overview workspace checks panel lists failed checks first, then reports with attention items, then warnings. Retry keeps keyboard focus while the report is checked. If it fails again, Retry stays focused. When the action disappears, focus returns to Check all. The filter bar shows the active view's load result, including which report failed when Slices loads only partially.

The sidebar groups the views under four sections: Calibrate & route, Questions & labels, Models over time and Human review. The workbench opens on an **Overview** of the workspace: a status table of the views (Compare and its judge audit on two rows; the Simulator, a what-if, has no status), records, groups (with whether each has a fit), and the nine workspace files it reads, present or missing, with what writes a missing one.

The status table requests nothing until you press *Check* on a row or *Check all*; each row then counts its view's items (groups, findings, questions, checkpoints, the judge audit) once each, at the worst status badge that view shows for it (Attention, Warnings, Other, OK; for a calibration group with a complete fit verdict, the after-fit floor stands in for the raw one), and says when nothing was there to count.

A row not checked yet, or without data, is not OK. Calibration is not audited from the Overview past six labeled groups, as its own view lists them instead. A group filter applies to the Calibration, Simulator and Slices views (the label-audit ranking then covers that group's records only); Compare and Drift have a question picker of their own, since Compare's Holm adjustment and both views' summaries span the whole report's questions, and Checkpoints a checkpoint picker.

Every chart has SVG and PNG buttons that download it with its legend, in the colors of the current theme, as a file that needs nothing from the page (the PNG at twice the chart's size). Each group's card in Calibration, the Simulator and Slices has buttons that open the same group in the other two, and its question in Compare and Drift; a Drift question opens its group the same way when the same one model answered it on both sides, and otherwise opens Compare, since it pools several models and is no one group.

The view, the group, the question and the simulator's non-default inputs are kept in the URL, so a link reopens the same view and Back restores the previous one. Light, dark or the system's theme. Its views:

### Calibration & Noise Floor

reliability diagram before the fit and, when the group has one, after it, each bin with its 95% Wilson interval (counted from the bin's labels) and its record count, in equal-mass or equal-width bins; the metrics with their bootstrap 95% intervals (the number of resamples is a control); the audit's warnings; the Monte Carlo 95th-percentile ECE noise floor and the tie-mass rounding detector.

With no group chosen and more than six labeled groups, it lists the groups instead of bootstrapping every one. Its tables sort, filter and export the rows shown as CSV (a text cell starting with `=`, `+`, `-`, `@`, a tab or a carriage return gets a leading `'`) or JSON (values as served).

### Test the refund example

Open the [300-record SDK workspace](../README.md#from-sdk-to-first-analysis).
In **Calibration**, the model's confidence in its predicted answer averages
about 86%, but it is right 75.3% of the time. The gap is larger than chance
explains at this sample size, so the card says **Miscalibrated (over-confident)**.
A yes probability of 0.14 is 86% confidence in "no".

In **Threshold & Escalation Simulator**, use raw probabilities and change
the lower and upper bounds of the escalation band. Answers inside the band
go to System 2. With both bounds at 0.50 nothing is sent.

| Lower and upper bounds | Accepted | Escalated | Accepted errors |
| --- | ---: | ---: | ---: |
| 0.50 and 0.50 | 300 | 0 | 74 |
| 0.30 and 0.70 | 271 | 29 | 58 |
| 0.20 and 0.80 | 228 | 72 | 36 |
| 0.10 and 0.90 | 135 | 165 | 13 |

Each wider band removes more mistakes and escalates more tickets. Which
row is right depends on what a wrong answer and an escalation cost you. The cost
boxes under the sliders take the price of one System 1 call and one System 2
call; there is no box for the cost of a wrong answer. To include it, add the
two error cells of **Confusion of the Active Band** (labels true answered
false, and false answered true) and multiply the sum by what one mistake costs
you. The table says nothing about how accurately System 2 will handle the
tickets it receives.

### Threshold & Escalation Simulator

Interactive `band_lo`, `band_hi`, `cost_s1`, `cost_sys2`, and `error_budget` controls (default band `0.20` and `0.80`; up to 0.30.0 it was `0.25` and `0.75`, so an older `#/policy` link that omitted `lo` or `hi` reopens with the new default endpoint unless both `lo` and `hi` are written in the hash), on raw or calibrated probabilities (a Probabilities control; Auto picks calibrated when any labeled, answered record of the group has `calib.p` for noul or `calib.probabilities` for choice and score).

For every primitive, when any record of the group can be accepted: the threshold operating curve (error rate among accepted answers against coverage, shaded up to its Clopper-Pearson 95% upper bound, with the error budget marked, and the tuned threshold when one meets the budget) and the cost per 1,000 decisions with its System 2 and error parts; the caption states the error cost and the System 2 accuracy that cost assumes.

For a noul group also: the live Accepted vs Escalated split, the active band's confusion table and cost, the recommended band, and the 0.10 band sweep with its Pareto frontier as a chart and a table.

Beside the simulation, the policy the workbench reads (`policy.json`, or `--policy`) for the same `(question_id, model_served, primitive)` group: for a band, its numbers counted as the active band's are, with the change between the two, and a button that sets the sliders to it when they can show it (inside their ranges, on their 0.05 step); a threshold policy's threshold and budget beside the simulator's; when `policy.json` holds no policy for the group and no `--policy` was given, the one the command below writes (since 0.26.0), once you have run it and pressed **Refresh**; nothing compared when the policy routes another distribution than the simulated one (raw against calibrated, or another fit), only named.

A policy file that is there but cannot be read (malformed, a directory, a broken link) does not stop the Simulator, the Drift view or the Checkpoints view: each is shown without a current policy, under a `FILE NOT READ` card that names the file and says why, and the status line says the view is partial. Nothing then says "no policy": the Simulator says it is unknown whether the group has one, Drift's escalation rates read `Policy file not read` (its exports gain a `policy_file` column holding `not read`), Checkpoints counts no policies, and the Overview's Checkpoints row is an error naming the file, as is its Drift row. The Simulator then shows no policy from the file its copied command writes either, and does not promise that Refresh will compare with it, since the unread file may hold the group's policy. A response that got as far as reading the policy file lists it under `unread_files` (`role`, `file`, `detail`), a key no response has otherwise (the Simulator with no labeled group, and Drift with a record file missing, answer before the policy is looked at); `/api/drift` itself stays an HTTP 400, as `s1 drift` refuses the file, and so does a file the copied command would write that cannot be read. A fit file that cannot be read is treated the same way: Calibration is computed without a fit, the label ranking in Slices uses raw probabilities under its own card (the calibration metrics and label ranking exports gain a `fit_file` column holding `not read`), the Overview shows the rest of the workspace with `fit file not read` for each group (`has_fit` is null in `/api/overview`), and its Calibration row is an error naming the file. The Overview also opens, and names the file, when another optional file cannot be inspected (a broken link, a link loop, a folder it may not search, a FIFO); it does not read those files, so a malformed one, or a directory in its place, is listed as present there. A fit file that was read but holds no fit for a ranked group is still an HTTP 400 for the ranking. A features file that cannot be read leaves Slices with one table per group: its labeled, answered records as one slice named `default`, with no chart and no error slices, and a `features_file` column holding `not read` in that table's export. A probe records file that cannot be read, or whose probes cannot be paired, leaves the question findings of Lint as they are: the card stands below them, above the probe section, which then holds no audit. The Overview's Slices and Lint rows are then errors naming the file. Compare holds two reports over different files: shadow records that cannot be read leave the judge audit, and judge grades that cannot be read or scored leave the model comparison, with the card in the place of the missing report and only that report's row an error in the Overview. Record files that were read but cannot be compared, such as two models answering one question among one side's paired records, are still an HTTP 400, since either file can be the cause.

Under the current policy, the `s1 policy tune` command that writes the simulation as a policy (the active band with `--band` for a noul group, the error-budget threshold for choice and score; the same distribution, budget and costs, but for a band at the starting budget of 0.10, whose policy then records no budget (since 0.26.0)), with a Copy button: it is written for a POSIX shell, changes into the workspace, names the records file relative to it when it is inside, and writes `policy.<question_id>.<model>.json` there, never `policy.json`, where a name with other characters than ASCII letters, digits, `.`, `_` and `-`, or a long one, is shortened and `+` and a hash are added before `.json`, as they are for a question id with a dot, a model name with `..` and a group that shares its question id and model with one of another primitive (the command then also names `--primitive`, since 0.26.0), so two groups never share a file (only the Simulator reads that name: to use the policy in Drift and Checkpoints too, save it as `policy.json` or start the Workbench with `--policy`); every value is quoted, and `--question=` / `--model=` keep a name that starts with `-` from being read as an option. When the Workbench itself runs in a container with its workspace and records file at or under `/data`, the command shown is that one wrapped in a `docker run` line for the host (not in 0.22.0, which shows the plain command): run it from the host folder mounted at `/data`. It mounts the folder writable, with no network, and names the public image of the Workbench's version. No command is served (`tune_command` is null, and the page draws no command section) when it would hold a character that is not printable, as a model name may: quoting protects the shell that parses the line, not the terminal it is pasted into.

Since 0.26.0, **Reproduce in Python** under the command holds the same policy as code for the pip package, which has no `s1` command: it writes the same file with the same contents but for `created_at`. It needs the `s1ops` package of the Workbench's version. Its paths are absolute; for a Workbench in a container they are relative to the folder mounted at `/data`, with links followed, so run it on your computer from that folder. No code is shown where no command is, nor for a container whose workspace or records file is not under `/data`, or whose written file is a link. Nor is any shown when the written file is the records file itself, which the command refuses. Copy the code again after changing a link. Both act on the records as they are when you run them: if a group of another primitive with the same question id and model was added since, a command without `--primitive` tunes that one too, or refuses the band, and the code does not. Like the command, the code replaces a file of that name, or the file a link of that name leads to.

The curve and band tables sort, filter and export as CSV or JSON.

### Question Lint & Probe Coherence

Static `JL000`–`JL060` findings with their severity counts (suppressed ones counted), each finding's rule title, fix and evidence, and the rule catalog; a workspace without a questions file says so instead of showing 0 findings.

Per probe group, the Noul/Choice twin gap and polarity inverse sum statistics, a scatter of each item's twin answer and of its inverse answer against the question as asked (with the line coherent answers lie on), and the items as a table (a group's first 2,000 items; `s1 lint probe-audit` prints them all).

The tables sort, filter and export as CSV or JSON.

### Slices & Blind Label Audit

per group, a forest of each slice's accuracy against its null baseline (both with their Wilson 95% intervals) and a dumbbell of each tested feature's error rate inside and outside it (each chart draws its first 30 rows, the table holds every one), with Benjamini-Hochberg FDR error slices at a chosen `q` (0.01 to 0.20, default 0.10; the p- and q-values are in the table), both predicting from raw probabilities (`/api/slices?use_calib=true` for the calibrated ones).

Below them, the top label disagreement candidates (15 to 100), with how many records were ranked and left out, and whether the scores are from calibrated (a fit file was read) or raw probabilities. The order is that of `s1 labelaudit rank` without `--balance` or `--no-balance`, and the note under the table names it ([the score](REFERENCE.md#label-ranking-s1-labelaudit)). The tables sort, filter and export as CSV or JSON.

### Shadow Compare & Judge Audit

A dumbbell of each question's primary and shadow accuracy (`jev-1.13.0` vs `kev-1.0` in the demo) over its labeled pairs (the first 30 questions with labeled pairs; the table holds every compared question), a table of every compared question (flip rate, distances, exact McNemar p-values raw and Holm-adjusted, whether the shadow is replaceable and under which guard), and per question its flipped pairs (the report lists up to 50).

With more than six questions the view lists them and opens the one you choose. The judge audit leads with the agreement over every graded item, then per-criterion quadratic-weighted κ, bias and pass agreement against the stated bar. Each row's `judge` and `human` are integers from 0 to 1000, and its `criterion`, if given, is a string; any other value is refused.

The tables sort, filter and export as CSV or JSON.

### Drift & Canary Monitor

Baseline vs Canary PSI with its permutation p-value, the Kolmogorov-Smirnov D and p, and Jensen-Shannon Divergence on raw probabilities, mean/entropy/escalation rate shift, and silent `model_served` upgrade alerts (`CRITICAL` / `WARN` / `OK`); a table of every question, most severe first, and per question the two score distributions side by side in the PSI's bins, their quantiles, and every per-side statistic of that raw comparison next to each other (the expected accuracy of a calibrated comparison is not one of them).

With more than six questions the view lists them and opens the one you choose.

### Checkpoints & Training Runs

(read-only, `GET /api/checkpoints`)

every name the workspace holds, as the `checkpoint` of a training manifest (`training_manifest*.json`) or of a training-run record (`trainrun*.json`) in the workspace folder, or as the `model_served` of a record in `records.jsonl`, `records_kev.jsonl` or `records_canary.jsonl` (or the files `--records` and `--canary` name).

Per name: the size of its training set (inherited items included), its answered records per file and question with how many of their items it trained on, counted by `--training-manifest`'s rule (the workbench's other views read the records without a manifest, so this is where a trained item shows), the run record as it is on disk (trainer settings, summary metrics, weights digests) with one chart per step metric for the first six (the table holds every metric), and the policies for that model with whether each names the recorded run, and the reports `s1 promote` wrote for it (a `promotion*.json` file in the workspace folder, or the `promotion.json` of a `promotion*/` folder, as `-o promotion/` writes it): the report's own verdict, the models it was compared with, how many questions it found replaceable, drift's critical and warning counts, the fits and policies written, and whether it names the recorded run.

It says when a run was recorded against another manifest file than the one here, when its parent's record is missing, and when a checkpoint answered no record; a model without a manifest has an unknown training set, never a count of zero.

A manifest, run record or promotion report that cannot be read does not stop the view: a `FILE NOT READ` card names it, and the status line says the view is partial. Such a file may be about any checkpoint, so what it could change is unknown. While a manifest is unread, no checkpoint is called held out: one with records on items it is known to have trained on shows them as "at least", and any other with an answered record has an unknown training set, also when a manifest of its own was read. While a run record is unread, each card says that it may be a second run for that name, or that there may be one. While a promotion report is unread, the number of reports is unknown. The exports these change gain a `files_not_read` column, and `/api/checkpoints` lists the files under `unread_files`. Records of two different runs (`trainrun_id`) for one checkpoint, or a records file that cannot be read, is a 400 naming the file. Nothing is written and no training is started. See [Fine-Tuning](TRAINING.md).

### Blind Sheet Review

(`s1 web --sheet s1-demo/blind_sheet.md`, `GET /api/sheet`)

answer a sheet from `s1 labelaudit sheet` one item at a time, by mouse or keys (`j` / `k` move, `1`–`9` answer, `u` clears, `n` finds the next unanswered item), then download the completed sheet for `s1 labelaudit estimate` and `patch`.

Where the browser can store them, the answers are kept in it, keyed by the sheet's bytes (editing the file starts a new draft, and an identical copy shares one), and they stay there after the download: put every answer back as the sheet had it, or clear the site's stored data, to remove the draft.

Outside [authenticated bridge mode](#authenticated-docker-bridge), the sheet is served to this computer only: `--sheet` needs `--host 127.0.0.1` or `localhost`, and the route refuses any request that is not from a loopback address, names another Host, or carries a proxy header.

It is never looked for in the workspace, and the view requests nothing else, so the key's labels and the ranking stay out of sight. The web reads a sheet as `s1 labelaudit sheet` writes it: an item's answer stays on its `Answer: ` line with nothing below it, or the item is refused, naming it (a note above the line is kept with the state).

`estimate` still scores an answer moved to the next line; neither takes a note under the answer. A sheet asks options joined with `, `, so a choice question with an option holding `, ` cannot be put on one (`patch` and `pull` still take it).

## Keep several projects in a registry

**Beta.** The project registry can still change. See [Stability](REFERENCE.md#stability).

A project is a name for one workspace directory. `s1 project` keeps them in a SQLite file (standard library only):

```bash
s1 project init projects.db                     # refuses a path that exists
s1 project add tickets --workspace s1-demo --name "Ticket triage" --db projects.db
s1 project list --db projects.db                # {"projects": [{"id": 1, "slug": "tickets", ...}]}
s1 project rename tickets "Ticket triage v2" --db projects.db
s1 project remove tickets --db projects.db      # the registration only: the directory is not touched
```

The slug (1-63 of `a-z`, `0-9` and `-`, starting with a letter or digit) names a project on the command line and never changes; `rename` changes its display name. A display name is 1-80 characters with no leading or trailing space; neither it nor the directory's path may hold a lone surrogate, a control character (C0, DEL, C1), a bidirectional control or a line or paragraph separator, which could break or reorder the line it is shown on; anything else, joiners and emoji included, is kept as given.

The directory must exist when it is added and is stored as given, made absolute by putting the working directory in front of a relative one (`..` and symbolic links are kept, so the filesystem resolves them when the directory is read).

Each project also gets a registration number (`id`) that is never reused, so a slug removed and added again is a new registration. The file holds slugs, names and paths only, never records or `state` text. A command refuses a file that is not exactly what `s1 project init` writes, or a row edited by hand into something `add` would refuse, and commits no change to it.

A file is opened as any SQLite client opens it: a transaction a crashed writer left in its journal is rolled back first (which is also how a registry recovers after a crash), and a file in WAL mode may be checkpointed when the connection closes.

Each wait for a lock another process holds on the file lasts up to 5 s (a write can wait twice: to start and to commit); past that the command exits 1 and changes nothing. Paths are used as given (a relative one gets the working directory in front, nothing else), and a registry with a second hard link is refused.

### Open the registry in the workbench

`s1 web --db projects.db` serves every registered project instead of one workspace. `http://127.0.0.1:8765/` opens the list of projects, and Open shows a project's workbench at `/p/<id>/`: the same views over that project's directory, with the project named in the header beside a link back to the list.

`<id>` is the registration number, so an address never comes to name another directory. Every request for a project's workspace (`/p/<id>/api/...`) reads the registry and that directory again, and the list reads the registry, so what `s1 project` or a pipeline step wrote shows on Refresh without a restart.

An address of no project, or of one removed since, still opens the page: its header says `Not found: #<id>` and every request for that project's workspace (`/p/<id>/api/...`) answers `no project #<id>`; a directory that is gone is an error naming the project and the path.

When the browser restores the list or a project's page on Back instead of loading it again, it shows what was read before, so press Refresh after `s1 project` changed something. The list also changes the registry, as `s1 project` does: its form adds a project (a slug, an absolute directory, optionally a name), and each row has Rename (the display name only) and Remove, which asks once more and takes out the registration only: the directory stays.

What the server answered is written under the list, in its own words when it refused (`project 'tickets' already exists`), and the list is read again after a change. A script on this computer can send the same requests: `curl -X POST http://127.0.0.1:8765/api/registry/projects -H 'Content-Type: application/json' -d '{"slug": "returns", "workspace_path": "/data/returns"}'` for a registry served from a checkout, and `PATCH` (`{"name": ...}`) or `DELETE` on `/api/registry/projects/<id>`. The [authenticated bridge](#manage-projects) also needs the sign-in and the page's own address: in another terminal put `printf 'user = "s1ops:%s"' "$(cat "PASSWORD_FILE")" |` before `curl`, with the printed password file's path for `PASSWORD_FILE`, name a directory that exists under `/data`, and add `-K - -H 'Origin: http://127.0.0.1:8765'`.

A `POST` or `PATCH` body must be `application/json`, exactly, and at most 64 KiB (`DELETE` reads no body); a request other than a GET that names another site (an `Origin` other than the workbench's own address, or a `Sec-Fetch-Site` other than `same-origin`) is refused, so a page of another site, or of another port of this computer, cannot change the registry through the browser.

Outside [authenticated bridge mode](#authenticated-docker-bridge), all of it is served to this computer only: `--db` needs `--host 127.0.0.1` or `localhost`, and a request that is not from a loopback address, names another Host or carries a proxy header is refused (a local proxy that rewrites Host and strips its own headers cannot be told from a local client).

It is served at the root of its address, never under a path prefix, no other site may frame its pages, and it takes neither `--workspace`, `--sheet` nor a file flag (`--records`, `--fit`, `--policy`, `--canary`): those are answered with one workspace, as in `s1 web --workspace DIR --sheet PATH`.
