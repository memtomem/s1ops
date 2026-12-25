    // --- checkpoints ------------------------------------------------------------------------------
    // What the workspace knows about each checkpoint (/api/checkpoints). Read-only: every count and
    // every yes or no here is the server's; the page words them and draws the recorded step metrics.

    async function loadCheckpoints(ctx = {}) {
      const d = await fetchJson("/api/checkpoints", ctx.signal);
      if (isStale(ctx)) return;
      // Kept only once it is on screen, as the drift view's payload.
      document.getElementById("checkpoints-container").innerHTML = renderCheckpoints(d, ctx.ck ? ctx.ck() : "", ctx.opts ? ctx.opts() : {});
      if (ctx.keep) ctx.keep(d);
      return unreadOutcome(d, uiText("Checkpoints", "체크포인트"));
    }

    // A path's own name: the page shows file names, exports keep the path.
    function baseName(path) {
      return path === null || path === undefined ? "" : String(path).split(/[\\/]/).pop();
    }

    // An item as text: "dataset / item_id", or the item id alone without a dataset; null for none.
    function itemText(item) {
      if (!Array.isArray(item)) return null;
      return (item[0] === null || item[0] === undefined ? "" : String(item[0]) + " / ") + String(item[1]);
    }

    // The served counts of a checkpoint as one status, most pressing first (`rank` sorts it): records
    // on items it trained on, a training set unknown here (no manifest), no answered record, or
    // every answered record held out.
    function checkpointStatus(c) {
      if (typeof c.n_trained_hits === "number" && c.n_trained_hits > 0) return {rank: 3, cls: "badge-err", text: uiText("ON TRAINED ITEMS", "학습 항목 포함")};
      if (typeof c.n_trained !== "number") return {rank: 1, cls: "badge-none", text: uiText("TRAINING SET UNKNOWN", "학습 데이터 미확인")};
      if (!(c.n_records > 0)) return {rank: 2, cls: "badge-warn", text: uiText("NO RECORDS", "기록 없음")};
      return {rank: 0, cls: "badge-ok", text: uiText("HELD OUT", "학습과 분리됨")};
    }

    // The run record of a checkpoint as served, or an empty object.
    function runRecord(c) {
      return c && c.run && c.run.record && typeof c.run.record === "object" ? c.run.record : {};
    }

    // Every name of the report, in its order (checkpoints with a manifest or a run first).
    function checkpointsTable(d) {
      // Unknown, not zero, while the policy file is unread.
      const noPolicies = unreadFiles(d, "policy").length > 0;
      const rows = (Array.isArray(d.checkpoints) ? d.checkpoints : []).map(c => {
        const st = checkpointStatus(c), rec = runRecord(c);
        return {
          checkpoint: c.checkpoint, status: st.text, rank: st.rank, n_records: c.n_records, n_trained: c.n_trained, n_trained_hits: c.n_trained_hits,
          manifests: (c.manifests || []).length, trainrun_id: c.run ? c.run.trainrun_id : null, parent: rec.parent ? rec.parent.checkpoint : null,
          steps: Array.isArray(rec.steps) ? rec.steps.length : null, policies: noPolicies ? null : (c.policies || []).length,
          promotions: (c.promotions || []).length,
        };
      });
      return {
        spec: {id: "checkpoints:all", caption: uiText("Checkpoints and served models", "체크포인트와 응답 모델"), file: "checkpoints", columns: [
          {key: "checkpoint", name: uiText("Checkpoint", "체크포인트"), kind: "text"},
          {key: "show", name: uiText("Show", "보기"), kind: "button", act: "checkpoint-show", text: uiText("Show", "보기"), labelKey: "checkpoint", data: {ck: "checkpoint"}},
          {key: "status", name: uiText("Status", "상태"), kind: "text", sortBy: "rank", showOnly: true},
          {key: "n_records", name: uiText("Answered records", "응답 기록"), kind: "num", digits: 0},
          {key: "n_trained_hits", name: uiText("Items trained on, among them", "학습에 사용한 항목"), kind: "num", digits: 0},
          {key: "n_trained", name: uiText("Training set (items)", "학습 데이터 (항목)"), kind: "num", digits: 0},
          {key: "manifests", name: uiText("Manifests", "명세"), kind: "num", digits: 0},
          {key: "trainrun_id", name: uiText("Training run", "학습 실행"), kind: "text"},
          {key: "parent", name: uiText("Started from", "시작 모델"), kind: "text"},
          {key: "steps", name: uiText("Steps", "단계"), kind: "num", digits: 0},
          {key: "policies", name: uiText("Policies", "정책"), kind: "num", digits: 0},
          {key: "promotions", name: uiText("Promotion reports", "승격 보고서"), kind: "num", digits: 0},
        ]},
        rows,
      };
    }

    // The checkpoint's answered records per file, question and primitive.
    function checkpointGroupsTable(c) {
      const rows = (c.groups || []).map(g => ({
        checkpoint: c.checkpoint, file: baseName(g.file), path: g.file, question_id: g.question_id, primitive: g.primitive,
        n_records: g.n_records, n_items: g.n_items, n_trained_hits: g.n_trained_hits, first_trained_text: itemText(g.first_trained_hit),
        first_trained_dataset: Array.isArray(g.first_trained_hit) ? g.first_trained_hit[0] : null,
        first_trained_item_id: Array.isArray(g.first_trained_hit) ? g.first_trained_hit[1] : null,
      }));
      return {
        spec: {id: "checkpoints:groups:" + c.checkpoint, caption: uiText("Answered records, by file and question", "파일과 질문별 응답 기록"), file: "checkpoint-records-" + fileSafe(c.checkpoint), columns: [
          {key: "checkpoint", name: "checkpoint", kind: "text", exportOnly: true},
          {key: "file", name: uiText("Records file", "기록 파일"), kind: "text"},
          {key: "path", name: "path", kind: "text", exportOnly: true},
          {key: "question_id", name: uiText("Question ID", "질문 ID"), kind: "text"},
          {key: "primitive", name: uiText("Primitive", "예측 방식"), kind: "text"},
          {key: "n_records", name: uiText("Records", "기록"), kind: "num", digits: 0},
          {key: "n_items", name: uiText("Items", "항목"), kind: "num", digits: 0},
          {key: "n_trained_hits", name: uiText("Items trained on", "학습한 항목"), kind: "num", digits: 0},
          {key: "first_trained_text", name: uiText("First trained item", "첫 학습 항목"), kind: "text", showOnly: true},
          {key: "first_trained_dataset", name: "first_trained_dataset", kind: "text", exportOnly: true},
          {key: "first_trained_item_id", name: "first_trained_item_id", kind: "text", exportOnly: true},
        ]},
        rows,
      };
    }

    function checkpointManifestsTable(c) {
      const rows = (c.manifests || []).map(m => ({
        checkpoint: c.checkpoint, file: baseName(m.path), path: m.path, split: m.split, n_rows: m.n_rows, n_items: m.n_items, n_inherited: m.n_inherited,
        questions: Array.isArray(m.questions) ? m.questions.length : null, sha256: m.sha256, source_sha256: m.source_sha256, created_at: m.created_at,
      }));
      return {
        spec: {id: "checkpoints:manifests:" + c.checkpoint, caption: uiText("Training manifests", "학습 명세"), file: "checkpoint-manifests-" + fileSafe(c.checkpoint), columns: [
          {key: "checkpoint", name: "checkpoint", kind: "text", exportOnly: true},
          {key: "file", name: uiText("Manifest", "명세"), kind: "text"},
          {key: "path", name: "path", kind: "text", exportOnly: true},
          {key: "split", name: uiText("Split", "분할"), kind: "text"},
          {key: "n_rows", name: uiText("Rows (item × question)", "행 (항목 × 질문)"), kind: "num", digits: 0},
          {key: "n_items", name: uiText("Items", "항목"), kind: "num", digits: 0},
          {key: "n_inherited", name: uiText("Inherited items", "상속 항목"), kind: "num", digits: 0},
          {key: "questions", name: uiText("Questions", "질문"), kind: "num", digits: 0},
          {key: "created_at", name: uiText("Created", "생성일"), kind: "text"},
          {key: "sha256", name: uiText("SHA-256 of the file", "파일 SHA-256"), kind: "text"},
          {key: "source_sha256", name: "source_sha256", kind: "text", exportOnly: true},
        ]},
        rows,
      };
    }

    // Everything the run record holds besides its steps, one row per value, as it is on disk.
    function checkpointRunTable(c) {
      const rec = runRecord(c);
      const ident = {checkpoint: c.checkpoint, trainrun_id: c.run ? c.run.trainrun_id : null};
      const part = (section, values) => Object.entries(values && typeof values === "object" ? values : {}).map(([name, value]) => ({...ident, section, name, value}));
      const rows = [
        ...part("trainer setting", rec.trainer),
        ...part("summary metric", rec.summary),
        ...part("weights file (SHA-256)", rec.weights_sha256),
        ...part("data file", rec.data),
        ...part("manifest recorded", rec.manifest),
      ];
      return {
        spec: {id: "checkpoints:run:" + c.checkpoint, caption: uiText("Training-run record", "학습 실행 기록"), file: "checkpoint-run-" + fileSafe(c.checkpoint), columns: [
          {key: "checkpoint", name: "checkpoint", kind: "text", exportOnly: true},
          {key: "trainrun_id", name: "trainrun_id", kind: "text", exportOnly: true},
          {key: "section", name: uiText("Part", "구분"), kind: "text", labels: {
              "trainer setting": "학습 설정",
              "summary metric": "요약 지표",
              "weights file (SHA-256)": "가중치 파일 (SHA-256)",
              "data file": "데이터 파일",
              "manifest recorded": "기록된 명세"
            }},
          {key: "name", name: uiText("Name", "이름"), kind: "text"},
          {key: "value", name: uiText("Value", "값"), kind: "text"},
        ]},
        rows,
      };
    }

    // The metrics the steps name, in first-seen order (`step` is the row's place, not a metric).
    function stepMetrics(steps) {
      const names = [];
      (Array.isArray(steps) ? steps : []).forEach(s => {
        Object.keys(s && typeof s === "object" ? s : {}).forEach(k => {
          if (k !== "step" && !names.includes(k)) names.push(k);
        });
      });
      return names;
    }

    // The places that show a column of numbers apart: 0 for whole numbers, else two past the
    // smallest magnitude's leading digit, 2 to 8 (a learning rate of 0.0002 reads "0.000200").
    function metricDigits(values) {
      const nums = values.filter(v => typeof v === "number" && Number.isFinite(v));
      if (nums.every(Number.isInteger)) return 0;
      const small = nums.reduce((m, v) => (v !== 0 && Math.abs(v) < m ? Math.abs(v) : m), Infinity);
      if (!Number.isFinite(small)) return 2;
      return Math.min(8, Math.max(2, Math.ceil(-Math.log10(small)) + 2));
    }

    // The recorded steps, one row each, one column per metric. A metric named as an identifying
    // column takes that column's place: the record's own values are never renamed.
    function checkpointStepsTable(c) {
      const rec = runRecord(c);
      const steps = Array.isArray(rec.steps) ? rec.steps : [];
      const metrics = stepMetrics(steps);
      // Only the identifying columns no metric is named as: a step without that metric must not
      // show the identifier in the metric's column.
      const identKeys = ["checkpoint", "trainrun_id"].filter(k => !metrics.includes(k));
      const values = {checkpoint: c.checkpoint, trainrun_id: c.run ? c.run.trainrun_id : null};
      const ident = Object.fromEntries(identKeys.map(k => [k, values[k]]));
      return {
        spec: {id: "checkpoints:steps:" + c.checkpoint, caption: uiText("Recorded steps", "기록된 단계"), file: "checkpoint-steps-" + fileSafe(c.checkpoint), columns: [
          ...identKeys.map(k => ({key: k, name: k, kind: "text", exportOnly: true})),
          {key: "step", name: uiText("Step", "단계"), kind: "num", digits: 0},
          ...metrics.map(m => ({key: m, name: m, kind: "num", digits: metricDigits(steps.map(s => s[m]))})),
        ]},
        rows: steps.map(s => ({...ident, ...s})),
      };
    }

    function checkpointPoliciesTable(c) {
      const names = {true: uiText("the run recorded here", "여기 기록된 실행"), false: uiText("another run", "다른 실행")};
      const rows = (c.policies || []).map(p => ({
        checkpoint: c.checkpoint, question_id: p.question_id, primitive: p.primitive, trainrun_id: p.trainrun_id,
        names: typeof p.run_matches === "boolean" ? names[p.run_matches] : null, run_matches: p.run_matches,
      }));
      return {
        spec: {id: "checkpoints:policies:" + c.checkpoint, caption: uiText("Policies for this model", "모델 정책"), file: "checkpoint-policies-" + fileSafe(c.checkpoint), columns: [
          {key: "checkpoint", name: "checkpoint", kind: "text", exportOnly: true},
          {key: "question_id", name: uiText("Question ID", "질문 ID"), kind: "text"},
          {key: "primitive", name: uiText("Primitive", "예측 방식"), kind: "text"},
          {key: "trainrun_id", name: uiText("Training run it names", "지정된 학습 실행"), kind: "text"},
          {key: "names", name: uiText("Which is", "구분"), kind: "text", showOnly: true},
          {key: "run_matches", name: "run_matches", kind: "text", exportOnly: true},
        ]},
        rows,
      };
    }

    // The `s1 promote` reports for this checkpoint, one row each. Every verdict and count is the
    // report's own; the page only counts the questions the report marked replaceable.
    function checkpointPromotionsTable(c) {
      const names = {true: uiText("the run recorded here", "여기 기록된 실행"), false: uiText("another run", "다른 실행")};
      const rows = (c.promotions || []).map(p => {
        const questions = Array.isArray(p.questions) ? p.questions : [];
        const drift = p.drift && typeof p.drift === "object" ? p.drift : {};
        return {
          checkpoint: c.checkpoint, file: baseName(p.path), path: p.path,
          verdict: typeof p.replaceable === "boolean" ? (p.replaceable ? uiText("Replaceable", "교체 가능") : uiText("Not replaceable", "교체 불가")) : null, replaceable: p.replaceable,
          current_models: Array.isArray(p.current_models) ? p.current_models.map(String).join(", ") : null,
          n_questions: questions.length, n_replaceable: questions.filter(q => q && q.replaceable === true).length,
          shared_pairs: p.shared_pairs, drift_critical: drift.critical ?? null, drift_warn: drift.warn ?? null,
          n_fits: p.n_fits, n_policies: p.n_policies, trainrun_id: p.trainrun_id,
          names: typeof p.run_matches === "boolean" ? names[p.run_matches] : null, run_matches: p.run_matches,
        };
      });
      return {
        spec: {id: "checkpoints:promotions:" + c.checkpoint, caption: uiText("Promotion reports (s1 promote) for this model", "모델 승격 보고서 (s1 promote)"), file: "checkpoint-promotions-" + fileSafe(c.checkpoint), columns: [
          {key: "checkpoint", name: "checkpoint", kind: "text", exportOnly: true},
          {key: "file", name: uiText("Report", "보고서"), kind: "text"},
          {key: "path", name: "path", kind: "text", exportOnly: true},
          {key: "verdict", name: uiText("Verdict", "판정"), kind: "text", showOnly: true},
          {key: "replaceable", name: "replaceable", kind: "text", exportOnly: true},
          {key: "current_models", name: uiText("Compared with", "비교 대상"), kind: "text"},
          {key: "n_replaceable", name: uiText("Questions replaceable", "교체 가능한 질문"), kind: "num", digits: 0},
          {key: "n_questions", name: uiText("Questions compared", "비교한 질문 수"), kind: "num", digits: 0},
          {key: "shared_pairs", name: uiText("Shared items", "공통 항목"), kind: "num", digits: 0},
          {key: "drift_critical", name: uiText("Drift critical", "드리프트 심각"), kind: "num", digits: 0},
          {key: "drift_warn", name: uiText("Drift warn", "드리프트 경고"), kind: "num", digits: 0},
          {key: "n_fits", name: uiText("Fits written", "저장된 보정"), kind: "num", digits: 0},
          {key: "n_policies", name: uiText("Policies written", "저장된 정책"), kind: "num", digits: 0},
          {key: "trainrun_id", name: uiText("Training run it names", "지정된 학습 실행"), kind: "text"},
          {key: "names", name: uiText("Which is", "구분"), kind: "text", showOnly: true},
          {key: "run_matches", name: "run_matches", kind: "text", exportOnly: true},
        ]},
        rows,
      };
    }

    // Every table the checkpoint view can show, by id, for what it holds.
    function checkpointTables(d) {
      const out = {};
      const add = t => { out[t.spec.id] = t; };
      add(checkpointsTable(d || {}));
      (d && Array.isArray(d.checkpoints) ? d.checkpoints : []).forEach(c => {
        [checkpointGroupsTable, checkpointManifestsTable, checkpointRunTable, checkpointStepsTable, checkpointPoliciesTable, checkpointPromotionsTable].forEach(build => add(build(c)));
      });
      return out;
    }

    // A value axis that covers [lo, hi] and ends on its own ticks. A constant series gets the
    // range from zero to twice its value, so its line runs through the middle of the plot and
    // not along an edge.
    function niceDomain(lo, hi) {
      if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) return [0, 1];
      const size = Math.max(Math.abs(lo), Math.abs(hi));
      // One value, or a span too narrow for float64 to tick (niceTicks' own limit), is drawn as a
      // constant; twice a value near the largest number is not one, so the axis then ends on it.
      // Values of opposite signs are never one value, though the quarters of two subnormals are 0.
      if (!(lo < 0 && hi > 0) && hi / 4 - lo / 4 <= size * 1e-9) {
        if (size === 0) return [0, 1];
        const twice = niceMax(2 * size, 4);
        const far = Number.isFinite(twice) ? twice : size;
        return hi > 0 ? [0, far] : [-far, 0];
      }
      // The tick step of a range this wide, read off a range that starts on a tick (one starting
      // elsewhere may hold a single tick, and no step to read).
      const ticks = niceTicks(0, hi - lo, 4);
      if (ticks.length < 2) return [lo, hi];
      const step = ticks[1] - ticks[0];
      const d0 = Number((Math.floor(lo / step + 1e-9) * step).toPrecision(12)), d1 = Number((Math.ceil(hi / step - 1e-9) * step).toPrecision(12));
      // Ends are rounded to twelve digits, and one rounded past the largest number is Infinity:
      // a pair that is not finite or no longer holds both values is not used.
      return Number.isFinite(d0) && Number.isFinite(d1) && d0 <= lo && hi <= d1 && d0 < d1 ? [d0, d1] : [lo, hi];
    }

    // The smallest and largest of `values`; [Infinity, -Infinity] for none. A loop, since a long
    // series spread into Math.min overflows the call stack.
    function extent(values) {
      return values.reduce((m, v) => [v < m[0] ? v : m[0], v > m[1] ? v : m[1]], [Infinity, -Infinity]);
    }

    // How many step metrics get a chart; the steps table holds every one.
    function stepChartLimit() {
      return 6;
    }

    // A step's values as a tooltip: the step, then each metric as the record holds it.
    function stepTip(s, metrics) {
      return uiText("step ", "단계 ") + String(s.step) + metrics.filter(m => typeof s[m] === "number").map(m => "\n" + m + " " + String(s[m])).join("");
    }

    // One metric against the step: a line through the steps that record it, each on its own value
    // axis (a loss and a learning rate share no scale, so they share no chart).
    function stepChartHtml(c, metric, steps, metrics, details) {
      const W = 460, ml = 70, mr = 20, mt = 14, ph = 170;
      const rows = steps.filter(s => typeof s.step === "number" && Number.isFinite(s.step) && typeof s[metric] === "number" && Number.isFinite(s[metric]));
      const [x0, x1] = extent(rows.map(s => s.step));
      const x = scaleLinear(x0, x1 > x0 ? x1 : x0 + 1, ml, W - mr);
      const [y0, y1] = niceDomain(...extent(rows.map(s => s[metric])));
      const y = scaleLinear(y0, y1, mt + ph, mt);
      const xTicks = niceTicks(x0, x1 > x0 ? x1 : x0 + 1, 5).filter(Number.isInteger), yTicks = niceTicks(y0, y1, 4);
      let body = svgAxes({x, y, xTicks, yTicks, left: ml, right: W - mr, top: mt, bottom: mt + ph, digits: 0, yDigits: tickDigits(yTicks), nameGap: 46, xName: uiText("step", "단계"), yName: metric});
      const pts = rows.map(s => ({x: x(s.step), y: y(s[metric])}));
      body += svgLine(pts, "ser-1", false);
      if (rows.length <= curveDotLimit()) body += svgDots(pts, "ser-1", "circle");
      body += svgHoverPlot(thinned(rows, curveHoverLimit(), -1).map(s => ({x: x(s.step), tip: stepTip(s, metrics)})), {left: ml, right: W - mr, top: mt, bottom: mt + ph});
      return svgFrame({w: W, h: mt + ph + 40, details, title: metric + uiText(" by step, training run of ", " 단계별 학습 실행 ") + c.checkpoint,
        desc: uiText("{0} at {1} recorded steps, from step {2} to {3}.", "{0} · 기록된 단계 {1}개 ({2}~{3}).", metric, rows.length, fmtNum(x0, 0), fmtNum(x1, 0))}, body);
    }

    // The run's step metrics as small multiples, or why there is none.
    function stepChartsHtml(c, details) {
      const rec = runRecord(c);
      const steps = Array.isArray(rec.steps) ? rec.steps : [];
      const metrics = stepMetrics(steps);
      if (!c.run) return "";
      if (!steps.length || !metrics.length) return `<div class="sub">${uiText("The run record holds no step metrics (", "단계별 지표가 없습니다 (")}<code>s1 trainset record --steps</code>).</div>`;
      const drawn = metrics.slice(0, stepChartLimit());
      const more = metrics.length > drawn.length ? uiText(" {0} more metrics are in the table only.", " 추가 지표 {0}개는 표에서만 표시합니다.", metrics.length - drawn.length) : "";
      const hover = steps.length > curveHoverLimit() ? uiText("Hover reads {0} evenly spaced steps", "균등하게 고른 {0}개 단계를 확인할 수 있습니다", curveHoverLimit()) : uiText("Hover a step for its values", "단계에 마우스를 올려 값을 확인하세요");
      return `
            <div class="grid-2">${drawn.map(m => `
              <div>${chartFigure({svg: stepChartHtml(c, m, steps, metrics, details), caption: m + uiText(" at each step that records it.", " 기록된 각 단계에서 확인하세요.")})}</div>`).join("")}
            </div>
            <div class="calib-note">${uiText("One chart per metric, each on its own value axis, as the trainer reported them (s1ops parses no trainer log). {0}; the Recorded steps table holds every value.{1}", "학습기가 전달한 지표별로 별도 축을 사용합니다. 학습 로그는 파싱하지 않습니다. {0}. 표에는 모든 값이 있습니다.{1}", hover, more)}</div>`;
    }

    // What the served facts of a checkpoint mean, most pressing first. Every yes or no is the
    // response's (`n_trained_hits`, `manifest_loaded`, `parent_loaded`, `run_matches`, a promotion
    // report's `replaceable`).
    // A checkpoint's notes, each {cls, name, html}: the card prints them, the overview counts their
    // classes with checkpointStatus'.
    function checkpointNotes(c) {
      const rec = runRecord(c);
      const notes = [];
      const warn = (cls, name, html) => notes.push({cls, name, html});
      const hit = (c.groups || []).find(g => g.first_trained_hit);
      if (typeof c.n_trained_hits === "number" && c.n_trained_hits > 0) {
        warn("badge-err", uiText("ON TRAINED ITEMS", "학습 항목 포함"), uiText("{0} item(s) among its answered records are in its training set", "응답 중 {0}개 항목을 학습에 사용했습니다", Number(c.n_trained_hits)) +
          (hit ? `${uiText(", first ", ", 첫 항목 ")}<span class="mono">${esc(itemText(hit.first_trained_hit))}</span>${uiText(" in {0}", " 파일 {0}", esc(baseName(hit.file)))}` : "") +
          uiText(". With {0}, {1} refuse them (exit 2); this workbench's other views read the records without a manifest.", ". {0} 옵션을 지정하면 {1} 명령은 학습에 사용한 항목을 거부합니다 (종료 코드 2). 다른 화면은 명세 없이 기록을 읽습니다.",
            "<code>--training-manifest</code>", ["s1 fit", "audit", "policy"].map(c => `<code>${c}</code>`).join(", ") + uiText(" and ", ", ") + "<code>compare</code>"));
      }
      if (typeof c.n_trained !== "number") {
        warn("badge-none", uiText("TRAINING SET UNKNOWN", "학습 데이터 미확인"), uiText("No training manifest names this model here, so none of its records can be called held out.", "이 모델을 지정한 학습 명세가 없어 평가 데이터 분리 여부를 확인할 수 없습니다.") +
          (c.run ? uiText(" Its run record is shown below without one.", " 명세 없이 실행 기록만 표시합니다.") : ""));
      } else if (!(c.n_records > 0)) {
        warn("badge-warn", uiText("NO RECORDS", "기록 없음"), uiText("It answered no record in this workspace's record files. {0} and {1} exit 1 on a file that holds no answer under this name: probe it under exactly this name.", "작업 공간에 이 모델의 응답이 없습니다. {0} 또는 {1}을 지정했을 때 이 이름의 응답이 없으면 명령이 종료 코드 1을 반환합니다. 같은 이름으로 응답을 수집하세요.",
          "<code>--training-manifest</code>", "<code>--training-run</code>"));
      }
      if (c.run && c.run.manifest_loaded === false) {
        warn("badge-warn", uiText("MANIFEST DIFFERS", "명세 불일치"), `${uiText("The run was recorded against a manifest file with SHA-256 ", "실행 당시 명세 파일의 SHA-256 ")}<span class="mono">${esc(rec.manifest ? rec.manifest.sha256 : "")}</span>${uiText(", which none of this checkpoint's manifests here is: exported again since, or not in this workspace.", ". 일치하는 명세가 없습니다. 다시 내보냈거나 다른 작업 공간에 있습니다.")}`);
      }
      if (c.run && c.run.parent_loaded === false && rec.parent) {
        warn("badge-info", uiText("PARENT NOT HERE", "상위 모델 없음"), `${uiText("It started from ", "시작 모델 ")}<span class="mono">${esc(rec.parent.checkpoint)}</span>${uiText(" ({0}), whose run record is not in this workspace.", " ({0})의 실행 기록이 없습니다.", esc(rec.parent.trainrun_id))}`);
      }
      (c.policies || []).filter(p => p.run_matches === false).forEach(p => {
        warn("badge-err", uiText("POLICY NAMES ANOTHER RUN", "정책이 다른 실행을 참조함"), `${uiText("The policy for {0} names {1}, and the record here is {2}: two sets of weights under one name. ", "{0} 정책이 참조한 실행은 {1}이며 여기서는 {2}입니다. 같은 이름의 가중치가 두 종류입니다. ", esc(p.question_id), esc(p.trainrun_id), esc(c.run ? c.run.trainrun_id : ""))}<code>s1 export langfuse --policy</code>${uiText(" refuses the pair.", " 에서 이 조합을 거부합니다.")}`);
      });
      (c.promotions || []).filter(p => p.run_matches === false).forEach(p => {
        warn("badge-err", uiText("PROMOTION NAMES ANOTHER RUN", "승격 보고서가 다른 실행을 참조함"), uiText("The promotion report {0} was run with the record of {1}, while the record here is {2}: it checked other weights under this name.", "보고서 {0}에서 사용한 실행은 {1}이며 현재 기록은 {2}입니다. 다른 가중치를 검사했습니다.", esc(baseName(p.path)), esc(p.trainrun_id), esc(c.run ? c.run.trainrun_id : "")));
      });
      (c.promotions || []).filter(p => p.replaceable === false).forEach(p => {
        warn("badge-warn", uiText("NOT REPLACEABLE", "교체 불가"), `${uiText("The promotion report {0} says the candidate is not replaceable: ", "승격 보고서 {0}에서 후보를 교체 불가로 판정했습니다. ", esc(baseName(p.path)))}<code>s1 compare</code>${uiText(" did not find every question replaceable against {0}. The Promotion reports table counts the questions.", " 에서 {0} 대비 모든 질문의 교체 가능성을 확인하지 못했습니다. 보고서 표를 확인하세요.", esc((p.current_models || []).map(String).join(", ")))}`);
      });
      return notes;
    }

    function checkpointNotesHtml(c) {
      return checkpointNotes(c).map(n => `<div style="margin:4px 0;"><span class="badge ${n.cls}">${n.name}</span> ${n.html}</div>`).join("");
    }

    function checkpointCardHtml(c, index, tstate, chosen, noPolicies) {
      const st = checkpointStatus(c), rec = runRecord(c);
      const manifests = c.manifests || [];
      const ids = {steps: "ckpt-steps-table-" + index};
      const sum = key => manifests.reduce((n, m) => n + (typeof m[key] === "number" ? m[key] : 0), 0);
      const trained = typeof c.n_trained === "number";
      const trainedSub = manifests.length
        ? uiText("{0} manifest(s): {1} rows (item × question), {2} inherited items", "명세 {0}개 · {1}행 (항목 × 질문) · 상속 항목 {2}개", manifests.length, sum("n_rows"), sum("n_inherited"))
        : uiText("no manifest in this workspace", "작업 공간에 명세 없음");
      const hitsSub = !trained ? uiText("trained items unknown", "학습 항목 미확인") : (c.n_trained_hits > 0 ? uiText("{0} of their items trained on", "학습 항목 {0}개", Number(c.n_trained_hits)) : uiText("none on a trained item", "학습 항목 없음"));
      const data = rec.data || {};
      const runSub = c.run
        ? uiText("{0} · data {1} rows, {2} items · {3}", "{0} · 데이터 {1}행, 항목 {2}개 · {3}", esc(baseName(c.run.path)), esc(fmtNum(data.rows, 0)), esc(fmtNum(data.items, 0)), esc(rec.created_at)) +
          (rec.parent ? `${uiText(" · started from ", " · 시작 모델 ")}<span class="mono">${esc(rec.parent.checkpoint)}</span>` : "")
        : `${uiText("none in this workspace (", "작업 공간에 없음 (")}<code>s1 trainset record</code>)`;
      const tables = [checkpointGroupsTable(c), checkpointManifestsTable(c)];
      if (c.run) tables.push(checkpointRunTable(c), {...checkpointStepsTable(c), domId: ids.steps, allRows: true});
      if ((c.policies || []).length) tables.push(checkpointPoliciesTable(c));
      if ((c.promotions || []).length) tables.push(checkpointPromotionsTable(c));
      return `
          <div class="card">
            <h3${chosen ? ' tabindex="-1"' : ''}>${uiText("Checkpoint: ", "체크포인트 ")}<span class="badge badge-info badge-id">${esc(c.checkpoint)}</span>
              · <span class="badge ${st.cls}">${st.text}</span>
            </h3>
            <div style="margin-bottom:12px;">${checkpointNotesHtml(c)}</div>
            <div class="grid-3">
              <div>
                <div class="sub">${uiText("Training set (distinct items, inherited included)", "학습 데이터 (상속 포함 고유 항목)")}</div>
                <div class="kpi">${trained ? esc(fmtNum(c.n_trained, 0)) : uiText("unknown", "미확인")}</div>
                <span class="sub">${trainedSub}</span>
              </div>
              <div>
                <div class="sub">${uiText("Answered records in this workspace", "작업 공간의 응답 기록")}</div>
                <div class="kpi">${esc(fmtNum(c.n_records, 0))}</div>
                <span class="sub">${hitsSub}</span>
              </div>
              <div>
                <div class="sub">${uiText("Training run", "학습 실행")}</div>
                <div class="kpi">${c.run ? esc(c.run.trainrun_id) : uiText("no record", "기록 없음")}</div>
                <span class="sub">${runSub}</span>
              </div>
            </div>
            <div class="panel-block">${stepChartsHtml(c, ids.steps)}</div>
            ${noPolicies ? `<div class="panel-block sub"><span class="badge badge-warn">${uiText("FILE NOT READ", "파일을 읽지 못함")}</span> ${uiText("The policy file could not be read, so it is unknown whether it holds a policy for this model.", "정책 파일을 읽지 못해 이 모델의 정책이 있는지 알 수 없습니다.")}</div>` : ""}
            ${tables.map(t => `<div class="panel-block${/^checkpoints:(steps|run):/.test(t.spec.id) ? " scroll-table" : ""}">${tableHtml(t.domId ? {...t.spec, domId: t.domId} : t.spec, t.rows, tstate)}</div>`).join("")}
          </div>`;
    }

    function renderCheckpoints(d, ck, opts) {
      const all = Array.isArray(d.checkpoints) ? d.checkpoints : [];
      const display = d.display || {};
      const patterns = display.patterns || {};
      const files = display.files || {};
      const reads = `<code>${esc(patterns.training_manifests)}</code>${uiText(" (written by ", " (생성 명령 ")}<code>s1 trainset export</code>), <code>${esc(patterns.training_runs)}</code> (<code>s1 trainset record</code>${uiText(") and ", ") 및 ")}<code>${esc(patterns.promotions)}</code> (<code>s1 promote</code>)`;
      const notRead = unreadFilesHtml(unreadFiles(d, "policy"), uiText("No policy is listed under any checkpoint: which models this file holds policies for is unknown.", "어느 체크포인트에도 정책을 표시하지 않습니다. 이 파일에 어떤 모델의 정책이 있는지 알 수 없습니다."));
      if (!all.length) {
        return notRead + `<div class="card state-card"><strong>${uiText("No checkpoint in this workspace.", "체크포인트가 없습니다.")}</strong>${uiText(" No record names a served model, and the workspace folder holds no {0}.", " 응답 모델이 없고 폴더에 {0}도 없습니다.", reads)}</div>`;
      }
      const tstate = (opts && opts.tstate) || {};
      const sm = d.summary || {};
      const read = [...(files.records || []), ...(files.training_manifests || []), ...(files.training_runs || []), files.policy, ...(files.promotions || [])].filter(Boolean).map(baseName);
      const summary = `<div class="sub" style="margin:0 0 12px">${uiText("{0} names · {1} training manifests · {2} training-run records · {3} promotion reports. Read: {4}.", "모델 {0}개 · 학습 명세 {1}개 · 실행 기록 {2}개 · 승격 보고서 {3}개. 읽은 파일 {4}.", Number(sm.n_checkpoints), Number(sm.n_manifests), Number(sm.n_training_runs), Number(sm.n_promotions ?? 0), esc(read.join(", ")))}</div>`;
      const none = Number(sm.n_manifests) + Number(sm.n_training_runs) > 0 ? "" :
        `<div class="card state-card"><strong>${uiText("No training manifest or training-run record found.", "학습 명세나 실행 기록이 없습니다.")}</strong>${uiText(" This view reads {0} in the workspace folder. The names below are the models that answered its records; what they trained on is unknown here.", " 작업 공간에서 {0}을 읽습니다. 아래는 응답 모델이며 학습 데이터는 알 수 없습니다.", reads)}</div>`;
      const picker = pickerHtml("checkpoint-pick", uiText("Checkpoint", "체크포인트"), all.map(c => c.checkpoint), ck, uiText("All checkpoints", "모든 체크포인트"));
      const ct = checkpointsTable(d);
      const overview = `<div class="card">${tableHtml(ct.spec, ct.rows, tstate)}<div class="calib-note">${uiText("A checkpoint is a name: ", "체크포인트 이름은 ")}<code>model_served</code>${uiText(" in records, ", " 기록의 경우 ")}<code>checkpoint</code>${uiText(" in a manifest or a run record. An item trained on is counted as ", " 명세 또는 실행 기록에 있는 이름입니다. 학습 항목 판정 기준은 ")}<code>--training-manifest</code>${uiText(" refuses it: by (dataset, item_id) across questions, inherited items included. This view is read-only; s1ops starts no training. Show opens one checkpoint; the picker above does the same.", " 와 동일합니다. 질문 구분 없이 상속 항목까지 (dataset, item_id)로 확인합니다. 읽기 전용이며 학습을 시작하지 않습니다. 보기나 위 목록에서 하나를 선택하세요.")}</div></div>`;
      const shown = ck ? all.filter(c => c.checkpoint === ck) : all;
      if (ck && !shown.length) {
        return notRead + picker + summary + none + overview + `<div class="card state-card"><strong>${uiText("No checkpoint {0} in this workspace.", "체크포인트 {0}이 없습니다.", esc(ck))}</strong>${uiText(" Choose another checkpoint, or all checkpoints.", " 다른 체크포인트나 전체를 선택하세요.")}</div>`;
      }
      return notRead + picker + summary + none + overview + shown.map(c => checkpointCardHtml(c, all.indexOf(c), tstate, Boolean(ck), unreadFiles(d, "policy").length > 0)).join("");
    }

