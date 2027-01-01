# Live decision quality

[Documentation](README.md) · [Python SDK](PYTHON.md) · [Workbench](WORKBENCH.md)

Use the monitor for repeated batches, large files and live local analysis. The
Python SDK and authenticated Docker Workbench share a dedicated directory containing
`decisions.sqlite3`. The default read-only Workbench and the synthetic browser demo
remain separate. This mode has no sharing service or external provider.

## Start locally

Use Docker and an activated Python 3.11+ virtual environment on a trusted local
machine, on macOS or Linux. Keep the SDK and the image at the same version. The SDK
works independently of Docker.

```bash
python -m pip install s1ops==0.28.0
store_dir="$HOME/s1ops-local/monitor"
mkdir -p -m 700 "$store_dir"
secrets_dir=$(mktemp -d)
(umask 077 && openssl rand -hex 32 > "$secrets_dir/password")
echo "Password file at $secrets_dir/password"
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8776:8765 \
  -v "$store_dir:/data" -v "$secrets_dir/password:/run/key:ro" \
  ghcr.io/memtomem/s1ops-community:0.28.0 s1 web --monitor --workspace /data \
  --host 0.0.0.0 --bridge-key-file /run/key
```

Open `http://127.0.0.1:8776/` in a private browser window. Sign in as `s1ops` with
the contents of the password file. The password is generated locally. Only publish
on host loopback. Follow the [bridge precautions](WORKBENCH.md#authenticated-docker-bridge).
This container can write to the mounted directory. Use a dedicated local disk with
SQLite file locking. Avoid network drives, synced folders and unrelated files.

**On Docker Desktop, one side writes a store.** File locks do not reach from your
computer into the container. After 0.28.0, the first side that tries to write or import keeps the store: the
other side can only read it, and its writes raise `StoreError` with `kind` `other_writer`.
If Python on your computer writes, import files there with `store.import_file(...)`. To
change sides, stop every process that uses the store, on both sides and the monitor too, then call
`DecisionStore.take_over(directory)` on the side that will write. The name of the side is
in `decisions.sqlite3-writer` next to the database. It tells macOS from a Linux container,
and not one Linux virtual machine from another. [Upgrading an older store](#upgrade-a-local-monitor)
is a write too, so open it first on the side that will write.

A read from the other side that a write lands in is asked again for 10 to 20 seconds. A store that is
written without a pause can then answer `busy`, or "Store unavailable" on the page: try again.

**In 0.28.0 and earlier nothing stops this, and watching is not safe either.** In a test on
macOS, a container that only read the store damaged it while Python on the computer
wrote batches of 25,000 rows. With those versions, stop the monitor before you write from
your computer, or run the writing Python in a container too. Both sides need the newer
version. [Back up](#back-up-and-restore) the store before you change how it is written.

For a dry run use a fresh directory. Choose **Download sample CSV** and then
**Import file**. Select that CSV and confirm **Import decisions**. Expect 40
answers, 80% accuracy and 67 ms p95. Import it again to see 40 unchanged rows.
Stop the server with Ctrl+C. The database persists, including the sample. On Docker Desktop
the container is then the side that writes that directory, so give the Python example below another one.

## Feed the monitor

In another terminal with the same SDK, write a batch into that directory. On Docker Desktop
with 0.28.0 or earlier, stop the monitor first and start it again when this has finished
([why](#start-locally)).

```python
from pathlib import Path
import s1ops as s1

store = s1.DecisionStore(Path.home() / "s1ops-local/monitor")
row = s1.build_record(
    dataset="tickets", item_id="example-1", question_id="refund",
    primitive="noul", model_requested="classifier-v1", model_served="classifier-v1",
    answer={"p": 0.81}, latency_ms=95,
)
print(store.sync([row]))
print(store.sync([dict(row, label=True)]))
print(store.report())
```

Pass a generator to `sync` for larger batches. Each batch is one transaction.
The store indexes decision identities and durations on disk. Only committed
changes advance the revision. One writer runs at a time. For continuous workloads,
commit short batches so readers and other writers can proceed. Allow extra disk
space for the SQLite journal and any temporary upload or download files.

The active tab checks the local revision every two seconds. A check with no change
returns no payload. The activity chart tracks increments since the previous check,
including any time paused or offline. It starts over when the page reloads.
**Pause** stops automatic checks, **Refresh** reads once and **Resume** catches up.
Background tabs suspend polling. A long transaction may defer checks until commit.

## Compare periods in Workbench

In the authenticated monitor, open **Connect data**. Choose CSV / JSONL to
download a sample or import an existing file. For Python SDK, use the same
host directory as the Docker mount. Check datasets, select one, then choose
**Open analysis**. Start the monitor with the command in [Start locally](#start-locally). The read-only
Overview lists it too. It never opens the writer automatically.

- **All time** includes legacy rows. The hour, day, week and 30-day presets
  compare adjacent, equal-length windows ending at the end of the current
  second. Dates display in browser local time. The first write of a batch
  records its ingestion second, independent of model execution time. Replays
  and later labels preserve that timestamp. Rows without a timestamp are
  counted separately and excluded from both timed windows.
- **Auto-accept** simulates a threshold on the highest class probability,
  inclusive. Coverage divides accepted predictions by all filtered attempts,
  including failures. Accuracy and accepted error counts use available labels.
  A dash means there is no denominator. Changes are in percentage points.
- Select a bar in either period to see those calls. Confidence bands include
  the lower bound and exclude the upper bound except for 100%. Failures have
  their own bar. **Clear drilldown** returns to the current interval.
  The summary and exports below the analysis panel remain cumulative.
- **Follow live** refreshes analysis after changes at most once every five
  seconds and advances time windows roughly once a minute. Editing filters,
  paging forward or drilling down stops following. **Search** takes a fresh
  snapshot. New calls do not shift a frozen page. Labels may still be filled.
- Applied search text, outcome, latency, sort, period and threshold are kept
  per dataset in this tab's session storage if available. Use **Reset** to
  clear them. Use opaque IDs only. Search terms also go to the local API.
- The SDK method `store.analysis(dataset_id, seconds=3600, threshold=.8)`
  returns at most eleven bins per period. Pass the returned `through`,
  `start`, `end`, bucket number and matching filters to `store.logs`.
  Aggregation runs in SQLite. Broad substring searches still scan candidates.

### 한국어 빠른 시작

macOS나 Linux 터미널에서 Docker를 켜고 실행하세요. 소스 코드는 필요하지 않습니다.

```bash
store_dir="$HOME/s1ops-local/monitor"
mkdir -p -m 700 "$store_dir"
secrets_dir=$(mktemp -d)
(umask 077 && openssl rand -hex 32 > "$secrets_dir/password")
echo "비밀번호 파일: $secrets_dir/password"
docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8776:8765 \
  -v "$store_dir:/data" -v "$secrets_dir/password:/run/key:ro" \
  ghcr.io/memtomem/s1ops-community:0.28.0 s1 web --monitor --workspace /data \
  --host 0.0.0.0 --bridge-key-file /run/key
```

브라우저의 비공개 창에서 `http://127.0.0.1:8776/?lang=ko`를 열고, 사용자 이름 `s1ops`와
비밀번호 파일의 내용으로 로그인하세요. Ctrl+C로 종료해도 데이터는 폴더에 남습니다.

**Docker Desktop에서는 한쪽만 저장소에 기록합니다.** 파일 잠금이 내 컴퓨터와 컨테이너 사이에서
통하지 않기 때문입니다. 0.28.0 다음 버전부터는 먼저 기록하거나 가져오기를 시도한 쪽만 계속 기록할 수 있고, 다른 쪽은
읽기만 합니다. 내 컴퓨터의 Python이 기록한다면 파일도 거기서 `store.import_file(...)`로 가져오세요.
기록하는 쪽을 바꾸려면 양쪽에서 이 저장소를 쓰는 프로그램을 모니터까지 모두 멈춘 뒤, 새로 기록할 쪽에서
`DecisionStore.take_over(directory)`를 호출하세요. 예전 버전의 저장소를 처음 열 때 하는 업그레이드도 기록이므로,
앞으로 기록할 쪽에서 먼저 여세요. 쉬지 않고 기록하는 동안에는 다른 쪽의 읽기가 10~20초 뒤 실패할 수 있습니다. 그때는 다시 시도하세요.

**0.28.0까지는 막는 장치가 없고, 화면으로 지켜보기만 해도 안전하지 않습니다.** macOS 시험에서 내
컴퓨터의 Python이 25,000행씩 기록하는 동안 읽기만 한 컨테이너가 데이터베이스를 손상시켰습니다. 이
버전에서는 내 컴퓨터에서 기록하기 전에 모니터를 멈추거나, 기록하는 Python도 컨테이너에서
실행하세요. 양쪽 모두 새 버전이어야 합니다.

[시작하기](GETTING_STARTED_KO.md)나 [내 데이터 넣기](YOUR_DATA_KO.md)에서 만든 `records.jsonl`을 그대로
가져올 수 있습니다. 내 데이터 넣기의 `id,p,label` CSV는 열 이름이 달라 여기로는 가져올 수
없습니다. 이 화면이 받는 CSV 열은 [파일 가져오기](#import-existing-files)에 있습니다.

**데이터 연결**에서 파일이나 Python SDK를 선택하세요. SDK는 Docker의
`/data`에 연결한 호스트 폴더에 기록합니다. **데이터셋 확인** 후 데이터셋을
선택하고 **분석 열기**를 누르세요. 수집 시각으로 기간을 선택하면 같은 길이의
직전 기간과 비교합니다. 시각이 없는 이전 기록은 전체 기간에만 포함됩니다.
신뢰도 막대를 선택하면 해당 호출과 트레이스를 볼 수 있습니다. **실시간 분석**을
켜면 변경분을 반영하고, 막대를 누르면 그 시점의 호출 목록을 유지합니다.
검색 조건은 같은 탭에서 데이터셋별로 유지됩니다. 내보내기는 누적 기준입니다.

## Investigate one dataset

Use **Dataset** to limit the dashboard, incoming activity, logs, imports and
report downloads. **All datasets** shows totals and separates model groups by
dataset. Choose one dataset before opening **Analysis & logs**. While scoped, a
file with any record from a different dataset is rejected as a single batch.
CSV files without a dataset use `default`. To add a new dataset, import from
**All datasets** or write it with the SDK.

The selector is an analysis filter. Anyone with the local bridge password
can select any dataset in this directory. For independent access boundaries
use separate directories, credentials and containers. Use opaque identifiers
for items, datasets, questions and traces. Reports can include dataset names.

Use **Failures only** and search for an error code such as `TIMEOUT`. Search
matches literal substrings in item IDs, models, traces and error codes, with
case-insensitive ASCII matching. **Minimum latency** includes the threshold
and excludes unmeasured calls. Failed calls have no measured latency. Choose
**Slowest first** and **Search** to review the longest answered calls.
The log list holds its upper row boundary when paging. Select **Search** again
to include new calls. **Reset** clears the filters.

Use **View trace** to see calls with the same `trace_id` in this dataset,
in insertion order. A standalone call has **View call** instead. Long traces
show 25 steps per page. The view includes requested and served models, error
codes, prediction summaries, labels and latency. It omits raw state and hashes.
The trace records ingestion order, without reconstructing timing or parent spans.

```python
# Use the store from the example above. Each attempt needs its own item ID.
store.sync([
    s1.build_record(dataset="tickets", item_id="try-1", question_id="refund",
                    primitive="noul", model_requested="classifier-v1", model_served=None,
                    error_code="TIMEOUT", trace_id="request-7"),
    s1.build_record(dataset="tickets", item_id="try-2", question_id="refund",
                    primitive="noul", model_requested="classifier-v1", model_served="classifier-v1",
                    answer={"p": 0.7}, latency_ms=290, trace_id="request-7"),
])
print(store.datasets())  # Up to 100 names and numeric IDs. Use offset for more.
```

Use the returned numeric ID with `store.report(dataset_id=...)`,
`store.logs(dataset_id, search="TIMEOUT", failed=True)`,
`store.trace(dataset_id, call_id)` and the optional `dataset_id` on
`export_report` and `export_records`. Numeric IDs are local to this store.

## Upgrade a local monitor

Stop the previous writer and server before switching versions. Keep the matching
SDK and Docker image together. Back up 0.21.0 stores first (one whose write was cut short: see below). Version 0.22.0
extends the v2 database in one transaction on first open. It reads old answers
in batches of 64 to populate confidence and correctness. Allow time and disk
space for indexes and the rollback journal. Older writers lack timestamps,
so avoid mixing versions. Use the original backup to roll back.

On Docker Desktop the upgrade makes the side that opens the store first its writer. If Python on your
computer writes the store, open it there with `DecisionStore(directory)` before you start the new monitor.

If 0.28.0 or earlier was killed during a write, the first open waits 10 seconds and then says that a write
was cut short. A store that still says so after every process that uses it has stopped cannot be backed up
before it is repaired. Use an s1ops newer than 0.28.0, which has `take_over`. Copy the whole directory, with
every file beside the database, to a name that does not exist yet. Then repair the copy on the side that will
write, and back the copy up:

```python
import shutil
from s1ops import DecisionStore

shutil.copytree("monitor", "monitor-repaired")  # the journal beside the database is what repairs it
DecisionStore.take_over("monitor-repaired")
DecisionStore("monitor-repaired")
print(DecisionStore.verify_backup(DecisionStore.backup("monitor-repaired", "backups")))
```

Use `monitor-repaired` from then on, and keep `monitor` unopened until you have checked the copy.

If you only use the container, copy the directory on your computer and run the calls on the copy in the
container, with the directory containing both mounted at `/data`. Write a release after 0.28.0 in place of
`VERSION`. The command stops if `monitor-repaired` exists or the copy fails:

```bash
test ! -e monitor-repaired && cp -Rp monitor monitor-repaired &&
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount type=bind,src="$PWD",dst=/data --entrypoint python \
  ghcr.io/memtomem/s1ops-community:VERSION \
  -c 'from s1ops import DecisionStore as S; d = "/data/monitor-repaired"; S.take_over(d); S(d); print(S.verify_backup(S.backup(d, "/data/backups")))'
```

On first open of a version 1 DecisionStore, the monitor saves a verified `s1ops-monitor-v1-<sha256>.sqlite3` beside the database,
then rebuilds the indexes and data in a single transaction. Allow space for
the copy, new indexes and rollback journal. Backup failure blocks the upgrade.
Migration failure rolls back the changes and leaves the backup in place.
`store.upgrade_backup` gives its path on the opening instance. A new or
already upgraded store returns `None`. This only applies to DecisionStore.

### Back up and restore

Before upgrading, also keep a separate copy on trusted storage. This SDK
example snapshots an existing store without opening it for migration.
It works for either database version. Choose a fresh destination for each
restore. Keep the original directory untouched until you have checked the copy.

```python
from pathlib import Path
from s1ops import DecisionStore

home = Path.home() / "s1ops-local"
snapshot = DecisionStore.backup(home / "monitor", home / "backups")
print(snapshot)
print(DecisionStore.verify_backup(snapshot))  # version, revision, attempted, sha256
print(DecisionStore.restore(snapshot, home / "recovered"))
```

A database that cannot be used raises `s1ops.StoreError`, here and in every other
`DecisionStore` call. Its `kind` is `busy` when another process holds the database, which
is worth another try, and `unusable` when it is damaged, read-only or out of space, which
is not. It is `other_writer` when [the other side of a Docker Desktop mount](#start-locally)
writes the store. An error raised by your own code while the store takes the next row, reads the
import stream or writes the export reaches you unchanged.

Alternatively, use the Docker CLI with the directory containing `monitor`
mounted at `/data`. No password file or network access is required. On Docker Desktop, back up on
the side that writes the store: if that is Python on your computer, use the example above.

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$HOME/s1ops-local:/data" ghcr.io/memtomem/s1ops-community:0.28.0 sh -ec '
    snapshot=$(s1 store backup /data/monitor /data/backups)
    echo "$snapshot"
    s1 store verify "$snapshot"
    s1 store restore "$snapshot" /data/restored-monitor
  '
```

- A live backup captures one committed revision across all datasets. Large
  copies can delay writers. Only the monitor database is included. Keep
  access credentials separate. Use a local filesystem with hard-link support, which creating a store needs too.
- Keep the filename unchanged. Verification checks the SHA-256 digest, SQLite
  integrity, store version and row counts. The digest detects accidental
  corruption. Anyone able to replace a file can also change its name.
- Restore preserves the original database version and refuses an existing
  directory. Compare the reported revision and decision count before switching
  writers. To downgrade, use a version 1 snapshot and open the restored directory
  with the previous build. Opening it with the new build upgrades it again.
  Changes after the snapshot are absent.
- Copies contain full records in plaintext with owner-only permissions.
  Use encrypted storage, restrict access and remove old copies manually
  when they are no longer needed. Deleting a live record does not remove
  it from existing copies.

## Run a bounded local check

This is for contributors: the script is in the source repository, not in the package or the image.

From the checkout with development dependencies installed, run
`uv run --locked python scripts/monitor_soak.py --seconds 300` on macOS or
Linux with `ps` and, on macOS, `lsof`. It creates a temporary store with
100,000 synthetic decisions in 18 datasets and starts its own authenticated
server on an automatically chosen loopback port. Each cycle adds 18 decisions
and runs four concurrent visits, including a check that foreign calls are
inaccessible in each selected dataset. The script checks a concurrent backup
during the first cycle and restores the final revision after the last write.
The command prints periodic resident
memory and file descriptor counts and stops its own server when finished.
A successful run covers only the selected interval and workload.

## Import existing files

Use **Import file** for an uncompressed UTF-8 CSV or JSONL file up to 64 MiB.
The browser sends the selected file to this authenticated local container. The
server stages the bytes in temporary storage and validates one line at a time.
For larger files use the SDK directly, including for a previous SDK workspace.

```python
print(store.import_file("predictions.csv"))
print(store.import_file("s1-data/tickets/records.jsonl"))
```

- Use one physical line per record, up to 1 MiB per line. CSV fields are also
  subject to Python's CSV field size limit. Empty lines are ignored.
- JSONL accepts [build_record](PYTHON.md#bring-your-own-records) rows. Keep application
  payloads, raw state and derived calibration fields out of this input.
- This is not the `id,p` CSV that [from_csv.py](../examples/from_csv.py) converts. CSV requires the header fields `item_id`, `question_id`, `model_served`. A binary
  answer uses `p` in [0, 1]. A blank label means unknown. Use true/false or 1/0.
  Optional columns include `trace_id`, `dataset`, `split`, `model_requested`, `latency_ms`,
  `state_sha256`, `schema` and `primitive`. A failed call has an empty served
  model, an explicit requested model and an `error_code`. Leave answer and latency blank.
- Use 1–128 ASCII characters for `trace_id`. Start with a letter or digit and use letters, digits, `.`, `_`, `:` or `-` for the rest. Supply it on the original row and on retries.
- For `choice` or `score`, supply the matching answer column, `confidence` and a
  CSV-quoted JSON `probabilities` object. Choice labels are text.
  A `score` is any finite number, such as the expected level 1.6; its label is a whole level.

```csv
item_id,question_id,model_requested,model_served,p,label,latency_ms,error_code
a1,refund,model-v1,model-v1,0.81,true,95,
a2,refund,model-v1,model-v1,0.23,,160,
a3,refund,model-v1,,,,,timeout
```

The [SDK replay rules](PYTHON.md#sync-a-batch-and-add-labels-later) apply across formats.
Use stable opaque identifiers. A conflict or malformed record cancels the whole file.
Correct the indicated line and retry. The original source file is never changed.

## Export a report

**Export CSV** and **Export JSON** download all groups in the selected scope at one database revision,
including groups beyond the visible page. (On Docker Desktop, export where the store is written, or while
nothing writes it, if you need that to be exact: a write that is undone during a read is not noticed from the other side.) Accuracy uses the first highest-probability
class on labeled answers. p95 is the nearest rank among answered calls with latency.
A missing metric appears as a dash, a blank CSV cell or JSON null. CSV prefixes
formula-like identifiers with an apostrophe. Use JSON for exact identifiers.
Reports include model and question IDs, counts, revision and last write time.
Review these identifiers before sharing a report.

```python
with open("quality.csv", "x", encoding="utf-8", newline="") as out:
    store.export_report(out, "csv")
with open("quality.json", "x", encoding="utf-8") as out:
    store.export_report(out, "json")
```

For deeper calibration or routing analysis, export a separate snapshot into a fresh
directory. This snapshot includes individual decisions. Protect it like the database.
The standard Workbench loads a snapshot into memory, so choose a manageable collection.

```python
snapshot = Path("s1-data/snapshot")
snapshot.mkdir(parents=True, mode=0o700)
with (snapshot / "records.jsonl").open("x", encoding="utf-8") as out:
    store.export_records(out)
```

Mount this snapshot directory read-only using the
[Workbench instructions](WORKBENCH.md#open-a-workspace).
