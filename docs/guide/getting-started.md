# Getting Started

## 1. Installation

```bash
pip install s1ops                # or: uv add s1ops
pip install "s1ops[langfuse]"    # optional: the Langfuse client, for your own upload of `s1 export` files
pip install "s1ops[typesafe]"    # optional: live `s1 probe --backend systemone`
pip install "s1ops[openai]"      # optional: live `s1 probe --backend openai`
```

## 2. Generate the Deterministic Synthetic Demo Workspace

```bash
s1 demo s1-demo
```

`s1 demo` writes a complete, seeded offline workspace into a new (or empty) directory and refuses anything else, so it never overwrites a real workspace. `--seed N` changes the generated data.
- `questions.json`: Canonical questions + intentional `JL010` / `JL011` / `JL014` / `JL023` lint cases.
- `records_train.jsonl`: 120 calibration-fold records (`jev-1.13.0`).
- `records.jsonl`: 160 held-out evaluation records (`jev-1.13.0`, with calibrated probabilities from `fits.json`, 6 planted gold-label errors, and a concentrated failure slice on `lang=ko_slang`).
- `records_kev.jsonl`: 160 paired shadow records (`kev-1.0`) on the same items.
- `records_canary.jsonl`: 120 production canary records simulating distribution drift (`PSI > 0.25`) + silent backend upgrade on a third of traffic (`jev-1.13.0` → `jev-1.14.0-rc1`). The `jev-1.13.0` records carry `calib` from `fits.json`, as `s1 apply` writes it; the upgraded ones have no fit.
- `probe_records.jsonl`: Noul vs Yes/No Choice twin & inverse polarity probes.
- `features.jsonl`: Pre-declared slice tags (`answerable`, `unanswerable`, `adversarial_trap`, `lang`, `has_code`).
- `states_local.jsonl`: Synthetic item states for the blind review sheet and the probe runner. One row per item, `{"dataset", "item_id", "state"}`; `state` may be a string, a JSON object, or a JSON array (finite JSON values, string object keys, no lone surrogates, and no duplicate object keys in the file). Both commands check `item_id`, `state`, `dataset` and `split` the same way (`s1 probe` also accepts optional `"questions": [names]` to restrict which questions in the questions file a row is sent with and either `"label"` or per-question `"labels": {"<question name>": <label>}` — never both keys — checking every label and backend-specific `state` limits before reserving anything; `s1 labelaudit sheet` renders structured states as indented UTF-8 JSON preserving key order) and read a row without `dataset` as `dataset: "default"`, the value `s1 probe` writes into its records. To match records that carry no `dataset`, write `"dataset": null`. `s1 probe` refuses a states file with no rows (empty, blank, or `[]`) before it sends anything or opens its output. `state_sha256` (`s1ops.state_sha256`) hashes `state.encode("utf-8")` for string states and `json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")` for JSON objects and arrays (Python `json.dumps` rules with sorted keys, as `trainrun_id`; `question_id` uses compact Python JSON too but keeps the wire order; not RFC 8785 JCS: Unicode code-point key sort and Python `float.__repr__` where `1` and `1.0` differ and `-0.0` stays `-0.0`; any other tool reproducing it must preserve JSON int/float distinction and match those Python rules). Because it is untagged (no type prefix), string `'{"a":1}'` and object `{"a": 1}` share a digest (so Langfuse/Phoenix trace IDs would match if an item changes between string and JSON), even though backends receive text vs JSON. A JSON object or array may expand to at most 2**24 values (`s1ops.contracts.records.STATE_MAX_VALUES`), counting a list or object each time it is reached: a state read from a file is a tree and every one within System One's 32 MiB fits, while an SDK caller's object whose lists share references is refused past that size rather than hashed for hours.
- `judge_grades.jsonl`: 90 paired rubric judge vs human grades across 3 criteria (`faithfulness`, `policy_compliance`, `tone`).
- `fits.json` + `policy.json`: A compiled calibration fit and routing policy.
- `records_categorical_train.jsonl` / `records_categorical.jsonl`: 150 + 150 choice (`support_intent`) and score (`urgency`) records per fold (`jev-1.13.0`, overconfident on purpose), the held-out fold with calibrated probabilities from `fits_categorical.json`.
- `fits_categorical.json` + `policy_categorical.json`: their temperature fits and error-budget policies, tuned on calibrated probabilities. The web workbench opens the noul files; `s1 web --records`, `--fit` and `--policy` open these instead ([Launch the Local Web Workbench](#4-launch-the-local-web-workbench)).

## 3. Run the End-to-End CLI Pipeline

```bash
# 1) Static Question Lint & Probe Coherence Audit
s1 lint rules
s1 lint check s1-demo/questions.json
s1 lint probe-audit s1-demo/probe_records.jsonl

# 2) Post-Hoc Calibration Fit, Out-of-Sample Apply, and Noise-Floor Audit
s1 fit s1-demo/records_train.jsonl -o s1-demo/fits.json --method temperature
s1 apply s1-demo/records.jsonl --fit s1-demo/fits.json -o s1-demo/records_calibrated.jsonl
s1 audit s1-demo/records.jsonl --fit s1-demo/fits.json

# 3) Error-Budget Threshold & System 1->2 Escalation Band Compilation
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy.json --error-budget 0.10 --use-calib
# For a consumer that acts only on BLOCK: the smallest cutoff at which at most 2 % of label-false items pass
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy_false_pass.json --max-false-pass 0.02 --use-calib
# Route Noul groups by the error-budget threshold, so the budget bounds the accepted answers' error
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy_threshold.json --error-budget 0.10 --noul-routing threshold --use-calib
# One Noul group's band given by hand (one the web simulator shows, say) in place of the F1 sweep
s1 policy tune s1-demo/records.jsonl -o s1-demo/policy_band.json --question q-30076be2728be682 --model jev-1.13.0 --band 0.2 0.8 --use-calib
s1 policy curve s1-demo/records.jsonl --use-calib

# 3b) The same for choice and score answers
s1 fit s1-demo/records_categorical_train.jsonl -o s1-demo/fits_categorical.json --method temperature
s1 apply s1-demo/records_categorical.jsonl --fit s1-demo/fits_categorical.json -o s1-demo/records_categorical_calibrated.jsonl
s1 audit s1-demo/records_categorical.jsonl --fit s1-demo/fits_categorical.json
s1 policy tune s1-demo/records_categorical.jsonl -o s1-demo/policy_categorical.json --error-budget 0.10 --use-calib

# 4) Answerability Pre-Flight & Benjamini-Hochberg FDR Error Slice Mining
s1 slice answerable s1-demo/records.jsonl --features s1-demo/features.jsonl
s1 slice mine s1-demo/records.jsonl --features s1-demo/features.jsonl --fdr-q 0.10
s1 slice answerable s1-demo/records.jsonl --features s1-demo/features.jsonl --use-calib

# 5) Calibrated Label Disagreement Ranking & Blind Review Sheet
s1 labelaudit rank s1-demo/records.jsonl --fit s1-demo/fits.json --top 10
#    (a sheet asks one question: pass --question when the records hold several; its options are the
#    question's classes, and --options may only reorder them; --questions prints the wording)
s1 labelaudit sheet s1-demo/records.jsonl \
  --states s1-demo/states_local.jsonl \
  --questions s1-demo/questions.json \
  --fit s1-demo/fits.json \
  -o s1-demo/blind_sheet.md \
  -k s1-demo/blind_key.json \
  --top 6 --controls 6

# 6) Multi-Backend Shadow Compare (McNemar-Holm) & Rubric Judge Agreement (Weighted κ)
s1 compare s1-demo/records.jsonl s1-demo/records_kev.jsonl
s1 judge audit s1-demo/judge_grades.jsonl

# 7) Distribution & Silent Model-Served Drift Monitor (PSI on raw probabilities, alerting only when a permutation test finds it significant;
#    --calibrated compares calibrated ones and needs `calib` on every answered record of both files, from one fit per question and model;
#    --raw-only, the 0.1.0 name of the default, cannot be combined with it; the probabilities in a stored `calib` object are validated either way)
s1 drift s1-demo/records.jsonl s1-demo/records_canary.jsonl --policy s1-demo/policy.json
#    (a live canary has no `calib` yet: pass `--fit s1-demo/fits.json`, which calibrates each file in memory, as
#    `s1 apply canary.jsonl --fit s1-demo/fits.json -o canary_calibrated.jsonl --pass-through-unfitted` writes it,
#    keeping the records of models without a fit)

# 8) Budget-Guarded Probe Runner (built-in deterministic mock backend) & Runtime DecisionGate
s1 probe s1-demo/questions.json --states s1-demo/states_local.jsonl \
  -o s1-demo/probe_live.jsonl --ledger s1-demo/probe_ledger.jsonl --cap-usd 0.50
s1 gate s1-demo/policy.json --fit s1-demo/fits.json \
  --question q-30076be2728be682 --model jev-1.13.0 --p 0.52
# a choice or score question takes its distribution instead of --p
s1 gate s1-demo/policy_categorical.json --fit s1-demo/fits_categorical.json \
  --question q-a70bd97f0b7f1055 --model jev-1.13.0 \
  --probs '{"billing": 0.97, "technical": 0.02, "account": 0.01}'   # SELECT:billing
s1 gate s1-demo/policy_categorical.json --fit s1-demo/fits_categorical.json \
  --question q-5c05e56162b3eaa0 --model jev-1.13.0 \
  --probs '{"0": 0.1, "1": 0.45, "2": 0.4, "3": 0.05}'   # ESCALATE

# 9) Safe-v1 Body-Free Export to Langfuse & Arize Phoenix (OpenInference)
s1 export langfuse s1-demo/records.jsonl -o s1-demo/langfuse_export.json --policy s1-demo/policy.json
s1 export phoenix s1-demo/records.jsonl -o s1-demo/phoenix_spans.jsonl --policy s1-demo/policy.json
s1 export phoenix s1-demo/records_categorical.jsonl -o s1-demo/phoenix_categorical.jsonl --policy s1-demo/policy_categorical.json
```

What comes next: [Label Review](label-review.md) applies a finished review sheet, [Probing](probing.md) covers live backends, and [Safety & Statistical Guardrails](guardrails.md) explains what each command refuses and why.

## 4. Launch the Local Web Workbench

**Beta.** The web workbench can still change; see [Stability](reference.md#stability).

```bash
s1 web --workspace s1-demo --host 127.0.0.1 --port 8765
# The demo's choice and score groups, served under their own file names:
s1 web --workspace s1-demo --records s1-demo/records_categorical.jsonl \
  --fit s1-demo/fits_categorical.json --policy s1-demo/policy_categorical.json
```

`--records`, `--fit`, `--policy` and `--canary` each replace one of the workspace's file names (`records.jsonl`, `fits.json`, `policy.json`, `records_canary.jsonl`); a path is taken relative to the current directory, not `--workspace`, and the other files keep their default names. Every view reads the files it reads by default, so files from two sets meet only where their rows do: Drift compares the questions both record files hold and routes each group by its own policy, Compare pairs `records_kev.jsonl` with the records by `(dataset, item_id, question_id)`, and Slices looks each record's features up in `features.jsonl` by `(dataset, item_id)` (by `item_id` alone for a features row without a dataset), leaving a record without a features row in the default slice. The demo has no categorical canary, so with `--records s1-demo/records_categorical.jsonl` alone Drift compares it with the noul `records_canary.jsonl` and shows no shared question, and the label ranking in Slices is a 400, since it calibrates every ranked group and the workspace's `fits.json` has no fit for these: pass `--fit s1-demo/fits_categorical.json` too.

The Overview workspace checks panel lists failed checks first, then reports with attention items, then warnings. Retry keeps keyboard focus while the report is checked. If it fails again, Retry stays focused. When the action disappears, focus returns to Check all. The filter bar shows the active view's load result, including which report failed when Slices loads only partially.

Open `http://127.0.0.1:8765`. The sidebar groups the views under four sections: Calibrate & route (1-2), Questions & labels (3-4), Models over time (5-7) and Human review (8). The workbench opens on an **Overview** of the workspace: a status table of the views (Compare and its judge audit on two rows; the Simulator, a what-if, has no status), records, groups (with whether each has a fit), and the nine workspace files it reads, present or missing, with what writes a missing one. The status table requests nothing until you press *Check* on a row or *Check all*; each row then counts its view's items (groups, findings, questions, checkpoints, the judge audit) once each, at the worst status badge that view shows for it (Attention, Warnings, Other, OK; for a calibration group with a complete fit verdict, the after-fit floor stands in for the raw one), and says when nothing was there to count. A row not checked yet, or without data, is not OK. Calibration is not audited from the Overview past six labeled groups, as its own view lists them instead. A group filter applies to the Calibration, Simulator and Slices views (the label-audit ranking then covers that group's records only); Compare and Drift have a question picker of their own, since Compare's Holm adjustment and both views' summaries span the whole report's questions, and Checkpoints a checkpoint picker. Every chart has SVG and PNG buttons that download it with its legend, in the colors of the current theme, as a file that needs nothing from the page (the PNG at twice the chart's size). Each group's card in Calibration, the Simulator and Slices has buttons that open the same group in the other two, and its question in Compare and Drift; a Drift question opens its group the same way when the same one model answered it on both sides, and otherwise opens Compare, since it pools several models and is no one group. The view, the group, the question and the simulator's inputs are kept in the URL, so a link reopens the same view and Back restores the previous one. Light, dark or the system's theme. Its views:
1. **Calibration & Noise Floor**: reliability diagram before the fit and, when the group has one, after it, each bin with its 95% Wilson interval (counted from the bin's labels) and its record count, in equal-mass or equal-width bins; the metrics with their bootstrap 95% intervals (the number of resamples is a control); the audit's warnings; the Monte Carlo 95th-percentile ECE noise floor and the tie-mass rounding detector. With no group chosen and more than six labeled groups, it lists the groups instead of bootstrapping every one. Its tables sort, filter and export the rows shown as CSV (a text cell starting with `=`, `+`, `-`, `@`, a tab or a carriage return gets a leading `'`) or JSON (values as served).
2. **Threshold & Escalation Simulator**: Interactive `band_lo`, `band_hi`, `cost_s1`, `cost_sys2`, and `error_budget` controls, on raw or calibrated probabilities (a Probabilities control; Auto picks calibrated when any labeled, answered record of the group has `calib.p` for noul or `calib.probabilities` for choice and score). For every primitive, when any record of the group can be accepted: the threshold operating curve (error rate among accepted answers against coverage, shaded up to its Clopper-Pearson 95% upper bound, with the error budget marked, and the tuned threshold when one meets the budget) and the cost per 1,000 decisions with its System 2 and error parts; the caption states the error cost and the System 2 accuracy that cost assumes. For a noul group also: the live System 1 Auto vs System 2 Escalation split, the active band's confusion table and cost, the recommended band, and the 0.10 band sweep with its Pareto frontier as a chart and a table. Beside the simulation, the policy the workbench reads (`policy.json`, or `--policy`) for the same `(question_id, model_served, primitive)` group: for a band, its numbers counted as the active band's are, with the change between the two, and a button that sets the sliders to it when they can show it (inside their ranges, on their 0.05 step); a threshold policy's threshold and budget beside the simulator's; nothing compared when the policy routes another distribution than the simulated one (raw against calibrated, or another fit), only named. A malformed policy file is now an HTTP 400 naming it here too, as in the Drift and Checkpoints views. Under it, the `s1 policy tune` command that writes the simulation as a policy (the active band with `--band` for a noul group, the error-budget threshold for choice and score; the same distribution, budget and costs), with a Copy button: it is written for a POSIX shell, changes into the workspace, names the records file relative to it when it is inside, and writes `policy.<question_id>.<model>.json` there, never `policy.json`; every value is quoted, and `--question=` / `--model=` keep a name that starts with `-` from being read as an option. The curve and band tables sort, filter and export as CSV or JSON.
3. **Question Lint & Probe Coherence**: Static `JL000`–`JL060` findings with their severity counts (suppressed ones counted), each finding's rule title, fix and evidence, and the rule catalog; a workspace without a questions file says so instead of showing 0 findings. Per probe group, the Noul/Choice twin gap and polarity inverse sum statistics, a scatter of each item's twin answer and of its inverse answer against the question as asked (with the line coherent answers lie on), and the items as a table (a group's first 2,000 items; `s1 lint probe-audit` prints them all). The tables sort, filter and export as CSV or JSON.
4. **Slices & Blind Label Audit**: per group, a forest of each slice's accuracy against its null baseline (both with their Wilson 95% intervals) and a dumbbell of each tested feature's error rate inside and outside it (each chart draws its first 30 rows, the table holds every one), with Benjamini-Hochberg FDR error slices at a chosen `q` (0.01 to 0.20, default 0.10; the p- and q-values are in the table), both predicting from raw probabilities (`/api/slices?use_calib=true` for the calibrated ones). Below them, the top label disagreement candidates (15 to 100), with how many records were ranked and left out, and whether the margins are calibrated (a fit file was read) or raw. The tables sort, filter and export as CSV or JSON.
5. **Shadow Compare & Judge Audit**: A dumbbell of each question's primary and shadow accuracy (`jev-1.13.0` vs `kev-1.0` in the demo) over its labeled pairs (the first 30 questions with labeled pairs; the table holds every compared question), a table of every compared question (flip rate, distances, exact McNemar p-values raw and Holm-adjusted, whether the shadow is replaceable and under which guard), and per question its flipped pairs (the report lists up to 50). With more than six questions the view lists them and opens the one you choose. The judge audit leads with the agreement over every graded item, then per-criterion quadratic-weighted κ, bias and pass agreement against the stated bar. The tables sort, filter and export as CSV or JSON.
6. **Distribution & Model Drift**: Baseline vs Canary PSI with its permutation p-value and Jensen-Shannon Divergence on raw probabilities, mean/entropy/escalation rate shift, and silent `model_served` upgrade alerts (`CRITICAL` / `WARN` / `OK`); a table of every question, most severe first, and per question the two score distributions side by side in the PSI's bins, their quantiles, and every per-side statistic next to each other.
7. **Checkpoints & Training Runs** (read-only, `GET /api/checkpoints`): every name the workspace holds, as the `checkpoint` of a training manifest (`training_manifest*.json`) or of a training-run record (`trainrun*.json`) in the workspace folder, or as the `model_served` of a record in `records.jsonl`, `records_kev.jsonl` or `records_canary.jsonl` (or the files `--records` and `--canary` name). Per name: the size of its training set (inherited items included), its answered records per file and question with how many of their items it trained on, counted by `--training-manifest`'s rule (the workbench's other views read the records without a manifest, so this is where a trained item shows), the run record as it is on disk (trainer settings, summary metrics, weights digests) with one chart per step metric for the first six (the table holds every metric), and the policies for that model with whether each names the recorded run, and the reports `s1 promote` wrote for it (a `promotion*.json` file in the workspace folder, or the `promotion.json` of a `promotion*/` folder, as `-o promotion/` writes it): the report's own verdict, the models it was compared with, how many questions it found replaceable, drift's critical and warning counts, the fits and policies written, and whether it names the recorded run. It says when a run was recorded against another manifest file than the one here, when its parent's record is missing, and when a checkpoint answered no record; a model without a manifest has an unknown training set, never a count of zero. Two different run records for one checkpoint, or a malformed file under any of these names, is a 400 naming the file. Nothing is written and no training is started. See [Fine-Tuning](fine-tuning.md).
8. **Blind Sheet Review** (`s1 web --sheet s1-demo/blind_sheet.md`, `GET /api/sheet`): answer a sheet from `s1 labelaudit sheet` one item at a time, by mouse or keys (`j` / `k` move, `1`–`9` answer, `u` clears, `n` finds the next unanswered item), then download the completed sheet for `s1 labelaudit estimate` and `patch`. Where the browser can store them, the answers are kept in it, keyed by the sheet's bytes (editing the file starts a new draft, and an identical copy shares one), and they stay there after the download: put every answer back as the sheet had it, or clear the site's stored data, to remove the draft. The sheet holds state text, so it is served to this computer only: `--sheet` needs `--host 127.0.0.1` or `localhost`, and the route refuses any request that is not from a loopback address, names another Host, or carries a proxy header. It is never looked for in the workspace, and the view requests nothing else, so the key's labels and the ranking stay out of sight. The web reads a sheet as `s1 labelaudit sheet` writes it: an item's answer stays on its `Answer: ` line with nothing below it, or the item is refused, naming it (a note above the line is kept with the state). `estimate` still scores an answer moved to the next line; neither takes a note under the answer. A sheet asks options joined with `, `, so a choice question with an option holding `, ` cannot be put on one (`patch` and `pull` still take it).

## 5. Keep Several Projects in a Registry

**Beta.** The project registry can still change; see [Stability](reference.md#stability).

A project is a name for one workspace directory. `s1 project` keeps them in a SQLite file (standard library only):

```bash
s1 project init projects.db                     # refuses a path that exists
s1 project add tickets --workspace s1-demo --name "Ticket triage" --db projects.db
s1 project list --db projects.db                # {"projects": [{"id": 1, "slug": "tickets", ...}]}
s1 project rename tickets "Ticket triage v2" --db projects.db
s1 project remove tickets --db projects.db      # the registration only: the directory is not touched
```

The slug (1-63 of `a-z`, `0-9` and `-`, starting with a letter or digit) names a project on the command line and never changes; `rename` changes its display name. A display name is 1-80 characters with no leading or trailing space; neither it nor the directory's path may hold a lone surrogate, a control character (C0, DEL, C1), a bidirectional control or a line or paragraph separator, which could break or reorder the line it is shown on; anything else, joiners and emoji included, is kept as given. The directory must exist when it is added and is stored as given, made absolute by putting the working directory in front of a relative one (`..` and symbolic links are kept, so the filesystem resolves them when the directory is read). Each project also gets a registration number (`id`) that is never reused, so a slug removed and added again is a new registration. The file holds slugs, names and paths only, never records or `state` text. A command refuses a file that is not exactly what `s1 project init` writes, or a row edited by hand into something `add` would refuse, and commits no change to it. A file is opened as any SQLite client opens it: a transaction a crashed writer left in its journal is rolled back first (which is also how a registry recovers after a crash), and a file in WAL mode may be checkpointed when the connection closes. Each wait for a lock another process holds on the file lasts up to 5 s (a write can wait twice: to start and to commit); past that the command exits 1 and changes nothing. Paths are used as given (a relative one gets the working directory in front, nothing else), and a registry with a second hard link is refused.

**All of them in one workbench.** `s1 web --db projects.db` serves every registered project instead of one workspace. `http://127.0.0.1:8765/` opens the list of projects, and Open shows a project's workbench at `/p/<id>/`: the same views over that project's directory, with the project named in the header beside a link back to the list. `<id>` is the registration number, so an address never comes to name another directory. Every request for a project's workspace (`/p/<id>/api/...`) reads the registry and that directory again, and the list reads the registry, so what `s1 project` or a pipeline step wrote shows on Refresh without a restart. An address of no project, or of one removed since, still opens the page: its header says `Not found: #<id>` and every request for that project's workspace (`/p/<id>/api/...`) answers `no project #<id>`; a directory that is gone is an error naming the project and the path. When the browser restores the list or a project's page on Back instead of loading it again, it shows what was read before, so press Refresh after `s1 project` changed something. The list also changes the registry, as `s1 project` does: its form adds a project (a slug, an absolute directory, optionally a name), and each row has Rename (the display name only) and Remove, which asks once more and takes out the registration only: the directory stays. What the server answered is written under the list, in its own words when it refused (`project 'tickets' already exists`), and the list is read again after a change. A script on this computer can send the same requests: `curl -X POST http://127.0.0.1:8765/api/registry/projects -H 'Content-Type: application/json' -d '{"slug": "returns", "workspace_path": "/data/returns"}'`, and `PATCH` (`{"name": ...}`) or `DELETE` on `/api/registry/projects/<id>`. A `POST` or `PATCH` body must be `application/json`, exactly, and at most 64 KiB (`DELETE` reads no body); a request other than a GET that names another site (an `Origin` other than the workbench's own address, or a `Sec-Fetch-Site` other than `same-origin`) is refused, so a page of another site, or of another port of this computer, cannot change the registry through the browser. Like a review sheet, all of it is served to this computer only: `--db` needs `--host 127.0.0.1` or `localhost`, and a request that is not from a loopback address, names another Host or carries a proxy header is refused (a local proxy that rewrites Host and strips its own headers cannot be told from a local client). It is served at the root of its address, never under a path prefix, no other site may frame its pages, and it takes neither `--workspace`, `--sheet` nor a file flag (`--records`, `--fit`, `--policy`, `--canary`): those are answered with one workspace, as in `s1 web --workspace DIR --sheet PATH`.
