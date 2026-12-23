# Local records and optional quality reports

[Documentation](README.md) · [SDK](PYTHON.md) · [Workbench](WORKBENCH.md)

## Accumulate decisions locally

Install the SDK in a virtual environment. Download the
[synthetic example](../examples/collect.py) and run it twice. It appends 40 unique decisions each
time. Start in a new folder: the README's example also writes to `s1-data/refunds`. The
example itself uses no network or external model.

```bash
curl -fsSLO https://raw.githubusercontent.com/memtomem/s1ops/v0.25.0/examples/collect.py
python collect.py s1-data/refunds
python collect.py s1-data/refunds
```

In an app, write a function like the example's `record_decision` and call it with your own opaque ID, actual model probability,
known label (or `None`) and measured duration. Adapt the question and model identifiers.
Collect rows in batches and use [sync_records](PYTHON.md#sync-a-batch-and-add-labels-later)
for retries and late labels. For a read-only single workspace, follow the
[first analysis guide](../README.md#from-sdk-to-first-analysis).

Mount `s1-data` read-only at `/data` and register `/data/refunds` using the
[authenticated bridge](WORKBENCH.md#authenticated-docker-bridge). Open the project and
refresh Overview. The example shows 80 records. Additional views need their own files,
such as fits, policies or a separate canary sample. Registration only stores the directory.

## Review a report before sharing

Sharing is [in beta](REFERENCE.md#stability). This repository contains only the sending side. The service that receives reports is not
included, and `reports.example.org` below is a placeholder. Without a compatible service from
your organization, you can skip the rest of this page: everything else in s1ops works without it.

Sharing is off by default. SDK collection and local analysis do not grant permission.
An authorized user can approve a personal snapshot or enable dashboard sharing separately. Verify the recipient and obtain approval to share
these counts. Do not include secrets or personal data in the organization or project slug.
The recipient sees the account and project, connection metadata, time and the following counts.

| Field | Meaning |
| --- | --- |
| attempted | All calls, minimum 20 |
| failed | Calls without a served answer |
| measured | Answered calls with latency |
| slow | Measured latency at least 1,000 ms |
| labeled | Answered calls with a known label |
| errors | Raw top class differs from the known label, first class wins a tie |

Measurement and label pairs are zeroed when their denominator is below 20. Zero then
means insufficient information. These counts do not prove anonymity. Avoid repeated
reports whose difference would identify one customer. The schema omits text, item IDs,
individual probabilities, labels, drafts, model names and file paths.

## Manage sharing in the Workbench

The authenticated single-workspace server can send a separate report for comparison by
project writers. The dashboard does not receive personal SDK reports. Configure only
when the person holding the bridge password is authorized to act for the token owner.
The browser cannot change the destination, supply counts or read the token.

Use the [authenticated Docker bridge setup](WORKBENCH.md#authenticated-docker-bridge)
to create a fresh password and set `secrets_dir`, `owner` and `image`. Place a personal
access token with project write access in `$secrets_dir/token` using a secret manager.
Keep a separate state directory outside the checkout for **each** workspace, account
and recipient. Use one instance per directory. Do not point a previously approved mount
at new data or reuse the state for a different workspace with the same container path.

```bash
state="$HOME/.s1ops/refunds-report"
mkdir -p "$state"
chmod 700 "$state"
cat > "$secrets_dir/reports.json" <<'JSON'
{"origin":"https://reports.example.org","organization":"acme","project":"refunds","token_file":"/run/token","state_dir":"/state"}
JSON
chmod 600 "$secrets_dir/reports.json" "$secrets_dir/token"
docker run --rm --user "$owner" --read-only --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges -p 127.0.0.1:8765:8765 \
  -v "$PWD/s1-data/refunds:/data/refunds:ro" -v "$state:/state" \
  -v "$secrets_dir/password:/run/password:ro" -v "$secrets_dir/token:/run/token:ro" \
  -v "$secrets_dir/reports.json:/run/reports.json:ro" "$image" \
  s1 web --host 0.0.0.0 --workspace /data/refunds --bridge-key-file /run/password \
  --sharing-config /run/reports.json
```

1. Replace the example recipient before starting. Go to Overview → **Manage sharing**.
   Check the exact destination and the six counts for the entire local records file.
   View filters have no effect. Opening the dialog does not contact the recipient.
2. Choose Once (default), Every hour, Every day or Every week and a maximum of
   1, 7, 14 or 30 days. **Review policy** contacts the recipient using the mounted
   credential without sending counts. Read Notice v2, the project note and effective
   period. The project may cap your selection. Check the box and approve within five
   minutes. Changing the schedule, credential, summary, policy or retention requires
   fresh approval. An incompatible service cannot receive these reports.
   Each approval replaces your previous dashboard reports for this project.
   Scheduled sharing includes future records in that file.
3. The first report is sent immediately. The running server checks once a minute and
   rechecks remote permission before each scheduled report. Closing the tab does not
   stop it. On restart it resumes a saved schedule and sends at most one overdue
   snapshot. Failed scheduled sends are checked again on the next tick. The recipient
   enforces the interval and keeps at most 30 reports. Access ends at the agreed
   deadline measured from approval. Shorter project limits apply immediately.
   Later increases never extend an existing grant. Revoke before changing the data mount.
4. Use **Check status** to reconcile uncertain delivery. Use **Revoke and remove reports**
   to stop locally and remove that dashboard approval and its reports. If unconfirmed,
   restore access and retry. Keep the state mounted. If storage fails, confirm removal
   before restarting. For lost local state, SDK or CLI revoke clears **both** this
   account's personal snapshot and its dashboard reports for the project. Personal
   status only describes the personal snapshot. To resume, approve a new preview.

5. Open **Consent history → Load my history** to request this account's approval,
   replacement, withdrawal and deletion events. Use **Older events** to page back
   and **View policy** to review the applicable project note. These actions require
   access to the recipient. **Check status** reconciles the local receipt after remote
   withdrawal or expiry. It does not reactivate an expired grant.

### Retention and deletion

At expiry, the receiving service denies access and deletes live reports and their
sample history on its next cleanup (startup and normally every minute). While offline,
cleanup waits until restart. The service keeps policy versions, audit metadata and
replay protection. Deletion does not affect independent backups, prior downloads or
the original local records. Review your recipient's policies before sharing.
The personal SDK snapshot follows the project limit from grant time and remains
separate from dashboard approvals.

## Personal snapshot with the SDK

### Preview locally

Replace the example HTTPS origin and slugs with the intended destination. Use an
installed SDK and run in an interactive session. The preview is local. Review its
destination, purpose and counts before continuing.

```python
import s1ops
from s1ops.bridges.sharing import Quality, Sharing

client = Sharing("https://reports.example.org", "acme", "refunds")
summary = Quality.summarize(s1ops.read_records("s1-data/refunds/records.jsonl"))
print(client.preview(summary))
```

### Approve one report

Only proceed if authorized. Enter the approval fingerprint from the reviewed preview.
Use a personal, project-authorized access token from the receiving service, separate
from the local Workbench password. A new preview issues a new single-use fingerprint.

```python
from getpass import getpass

approval = input("Approval from the reviewed preview (blank to cancel) ").strip()
if approval:
    token = getpass("Access token ")
    client.send(summary, approval=approval, token=token)
    print(client.status(token=token))
```

The client checks the exact counts and destination before sending the consent request.
It waits for a receipt before sending counts. There is no automatic retry. A report
replaces the current snapshot for this account and project. An approved submission
window lasts ten minutes. If delivery is uncertain, check status before trying again.

### Revoke

```python
client.revoke(token=getpass("Access token "))
```

Withdrawal removes the current report and invalidates the receipt. Audit events and
a used approval identifier remain. It does not erase backups, local files or previous
downloads. A network error means withdrawal is unconfirmed. Check status and retry.
The next share requires a fresh preview and approval.

### CLI in the image

Mount only the relevant records and a separate owner-readable token file at
`/run/report-token`. The CLI uses the same contract. No token or network is needed
for preview. Sending requires network access to the approved origin.

```bash
s1 share preview /data/refunds/records.jsonl --origin https://reports.example.org --org acme --project refunds
s1 share send /data/refunds/records.jsonl --origin https://reports.example.org --org acme --project refunds --approve APPROVED_FINGERPRINT --token-file /run/report-token
s1 share status --origin https://reports.example.org --org acme --project refunds --token-file /run/report-token
s1 share revoke --origin https://reports.example.org --org acme --project refunds --token-file /run/report-token
```
