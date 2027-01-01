    // --- overview: each view's status -------------------------------------------------------------
    // The overview counts only what it requested itself: one request per route, on Check or Check
    // all, never on landing. Each item of a row's unit is counted once, at the worst status badge
    // its view shows for it (the view's own helper). Nothing is pooled across groups or questions.
    // The store lives in viewData, so a Refresh empties it with every other payload.

    function overviewStore() {
      return viewData._overview || (viewData._overview = {seq: {}, entries: {}});
    }

    function overviewViewLabels() {
      return {Calibration: "신뢰도 보정", Simulator: "자동 분류 시뮬레이터", Lint: "질문 검사", Slices: "구간 분석",
        Compare: "비교", "Judge audit": "평가자 감사", Drift: "드리프트", Checkpoints: "체크포인트"};
    }
    function overviewUnitLabels() {
      return {groups: "그룹", questions: "질문", findings: "검사 결과", checkpoints: "체크포인트", audit: "감사"};
    }

    // The rows in the views' order: id, the view Open shows, the unit counted, and the route that
    // fills it (null: the view has no status to count). Compare and its judge audit share a request.
    function overviewRows() {
      return [
        {row: "calib", view: "calib", name: "Calibration", unit: "groups", route: "audit"},
        {row: "policy", view: "policy", name: "Simulator", unit: null, route: null},
        {row: "lint", view: "lint", name: "Lint", unit: "findings", route: "lint"},
        {row: "slices", view: "slices", name: "Slices", unit: "groups", route: "slices"},
        {row: "compare", view: "compare", name: "Compare", unit: "questions", route: "compare"},
        {row: "judge", view: "compare", name: "Judge audit", unit: "audit", route: "compare"},
        {row: "drift", view: "drift", name: "Drift", unit: "questions", route: "drift"},
        {row: "checkpoints", view: "checkpoints", name: "Checkpoints", unit: "checkpoints", route: "checkpoints"},
      ];
    }

    // An item's bucket: its worst status badge, err > warn > info / none > ok; no badge is other.
    function badgeBucket(classes) {
      if (classes.includes("badge-err")) return "attention";
      if (classes.includes("badge-warn")) return "warnings";
      if (classes.includes("badge-info") || classes.includes("badge-none")) return "other";
      return classes.includes("badge-ok") ? "ok" : "other";
    }

    // A counted row from each item's status badges ({cls, name}): the four buckets, which add up
    // to the items, and a sentence naming how many items carry each badge.
    function countedSummary(items, unit) {
      const unitName = uiText(unit, overviewUnitLabels()[unit] || unit);
      const counts = {attention: 0, warnings: 0, ok: 0, other: 0};
      items.forEach(badges => { counts[badgeBucket(badges.map(b => b.cls))] += 1; });
      const names = [];
      items.forEach(badges => badges.forEach(b => { if (!names.includes(b.name)) names.push(b.name); }));
      const parts = names.map(name => uiText("{0} of {1} {2}: {3}", "{2} {1}개 중 {0}개 · {3}", items.filter(badges => badges.some(b => b.name === name)).length, items.length, unitName, name));
      return {state: "counted", ...counts, n_items: items.length, detail: parts.join("; ")};
    }

    function calibSummary(d) {
      const groups = d.groups || [];
      if (!groups.length) return {state: "nodata", detail: uiText("No labeled, answered records.", "정답이 있는 응답 기록이 없습니다.")};
      return countedSummary(groups.map(calibStatusBadges), "groups");
    }

    // The served counts as served: error, warning and info are the lint view's err, warn and info
    // badges; no finding is not an OK thing, so OK is null.
    function lintSummary(d) {
      const c = d.counts || {};
      const n = v => typeof v === "number" && Number.isFinite(v) ? v : null;
      const probes = (d.probe_audit || []).length;
      const probeText = probes ? uiText(" {0} probe group(s) are in the lint view.", " 질문 검사에 수집 그룹 {0}개가 있습니다.", probes) : "";
      if (d.questions_file === null || d.questions_file === undefined) return {state: "nodata", detail: uiText("No questions file.", "질문 파일이 없습니다.") + probeText};
      const total = [c.error, c.warning, c.info].every(v => n(v) !== null) ? c.error + c.warning + c.info : null;
      return {
        state: "counted", attention: n(c.error), warnings: n(c.warning), ok: null, other: n(c.info), n_items: total,
        detail: uiText("{0} unsuppressed findings; {1} suppressed.", "표시 {0}건 · 숨김 {1}건", fmtNum(n(d.n_findings), 0), fmtNum(n(c.suppressed), 0)) + probeText,
      };
    }

    function slicesSummary(d) {
      const groups = d.groups || [];
      if (!groups.length) return {state: "nodata", detail: uiText("No labeled, answered records.", "정답이 있는 응답 기록이 없습니다.")};
      const out = countedSummary(groups.map(g => (g.answerability || []).map(m => {
        const v = answerabilityVerdict(m, d.min_n);
        return {cls: v.cls, name: v.text};
      })), "groups");
      const sig = groups.filter(g => (g.error_slices || []).some(e => e.significant === true)).length;
      out.detail = (out.detail ? out.detail + "; " : "") + uiText("{0} of {1} groups have a significant error slice", "전체 {1}개 그룹 중 {0}개에서 유의한 오류 구간 발견", sig, groups.length);
      return out;
    }

    // Compare and its judge audit, from one response.
    function compareSummaries(d) {
      const sh = d.shadow || {};
      const qs = sh.questions || [];
      let compare;
      if (!Object.prototype.hasOwnProperty.call(sh, "shared_pairs")) compare = {state: "nodata", detail: uiText("The primary or the shadow records file is missing.", "기본 또는 섀도 기록 파일이 없습니다.")};
      else if (!qs.length) compare = {state: "nodata", detail: uiText("The two record files share no answered (item, question) pair.", "두 파일에 공통으로 응답한 항목과 질문이 없습니다.")};
      else compare = countedSummary(qs.map(q => [{cls: compareBadge(q).cls, name: compareBadge(q).text}]), "questions");
      const judge = d.judge ? countedSummary([[{cls: judgeBadge(d.judge.overall || {}).cls, name: judgeBadge(d.judge.overall || {}).text}]], "audit")
        : {state: "nodata", detail: uiText("No judge grades (no file, or an empty one).", "평가 기록이 없습니다.")};
      return {compare, judge};
    }

    // The served summary as served; drift's statuses are CRITICAL, WARN and OK only.
    function driftSummary(d) {
      const s = d.summary || {};
      const n = v => typeof v === "number" && Number.isFinite(v) ? v : null;
      if (!(n(s.n_questions) > 0)) return {state: "nodata", detail: uiText("The reference or the canary records file is missing, or they share no question.", "기준 또는 카나리 파일이 없거나 공통 질문이 없습니다.")};
      return {
        state: "counted", attention: n(s.critical), warnings: n(s.warn), ok: n(s.ok), other: null, n_items: n(s.n_questions),
        detail: uiText("{0} questions: {1} CRITICAL, {2} WARN, {3} OK", "질문 {0}개 · 심각 {1} · 경고 {2} · 정상 {3}", fmtNum(n(s.n_questions), 0), fmtNum(n(s.critical), 0), fmtNum(n(s.warn), 0), fmtNum(n(s.ok), 0)),
      };
    }

    function checkpointsSummary(d) {
      const cks = d.checkpoints || [];
      if (!cks.length) return {state: "nodata", detail: uiText("No training manifest, run record or answered record.", "학습 명세, 실행 기록 또는 응답 기록이 없습니다.")};
      return countedSummary(cks.map(c => {
        const st = checkpointStatus(c);
        return [{cls: st.cls, name: st.text}, ...checkpointNotes(c).map(x => ({cls: x.cls, name: x.name}))];
      }), "checkpoints");
    }

    // Each route: the rows it fills, its URL and the view setting it is computed under (kept with
    // the answer and printed from there), and the summaries by row. `rowOf` names the one row a file
    // feeds, by the file's role, where a route's rows are reports over different files.
    function overviewRoutes() {
      return {
        audit: {rows: ["calib"], url: st => apiUrl("/api/audit", {n_boot: st.nboot}), setting: st => st.nboot, summarize: d => ({calib: calibSummary(d)})},
        lint: {rows: ["lint"], url: () => "/api/lint", setting: () => null, summarize: d => ({lint: lintSummary(d)})},
        slices: {rows: ["slices"], url: st => apiUrl("/api/slices", {fdr_q: st.fdrq}), setting: st => st.fdrq, summarize: d => ({slices: slicesSummary(d)})},
        compare: {rows: ["compare", "judge"], url: () => "/api/compare", setting: () => null, summarize: compareSummaries, rowOf: {compare_records: "compare", judge_grades: "judge"}},
        drift: {rows: ["drift"], url: () => "/api/drift", setting: () => null, summarize: d => ({drift: driftSummary(d)})},
        checkpoints: {rows: ["checkpoints"], url: () => "/api/checkpoints", setting: () => null, summarize: d => ({checkpoints: checkpointsSummary(d)})},
      };
    }

    // Whether the calibration row can be checked: "" when it can, else why not. Past
    // auditListLimit() groups it is not, as the calibration view lists them instead of auditing.
    function calibGate(groups, groupsState) {
      if (groupsState === "loading") return "waiting";
      if (groupsState !== "ok") return "groups_error";
      return (groups || []).length > auditListLimit() ? "gated" : "";
    }

    // Request a route and settle its rows. Only the latest request of the route, of the current
    // generation, writes (success or failure), as every view's loader.
    async function checkRoute(route, announce = true) {
      const def = overviewRoutes()[route];
      if (!def) return;
      const store = overviewStore();
      const seq = (store.seq[route] = (store.seq[route] || 0) + 1);
      const gen = generation;
      const setting = def.setting(STATE);
      def.rows.forEach(r => {
        const previous = store.entries[r];
        const retrying = previous?.state === "error" || previous?.retrying === true;
        store.entries[r] = {state: "checking", setting, retrying};
      });
      renderOverviewStatusIfShown();
      let out;
      try {
        const data = await fetchJson(def.url(STATE));
        // A report computed without a file it could not read is this row's error, as the refused
        // request was: counted, it would read as a clean result. It is every row's where the route
        // does not say which row the file feeds.
        const unread = unreadFiles(data);
        const unreadRow = x => Object.entries(def.rowOf || {}).find(([role]) => role === x.role)?.[1];
        const whole = unread.find(x => !unreadRow(x));
        if (whole) throw Object.assign(new Error(whole.detail), {status: 400});
        out = def.summarize(data);
        // Keep just the two short summaries, not the report. A language change
        // must not re-run a check or discard its original result and timestamp.
        const language = uiText.language;
        try {
          uiText.language = language === "ko" ? "en" : "ko";
          const alternate = def.summarize(data);
          for (const row of def.rows) {
            out[row].details = language === "ko"
              ? [alternate[row].detail, out[row].detail]
              : [out[row].detail, alternate[row].detail];
          }
        } finally {
          uiText.language = language;
        }
        // The whole summary, since the one replaced words the file as missing in both languages.
        unread.forEach(x => { out[unreadRow(x)] = {state: "error", detail: x.detail, kind: errorKind({status: 400})}; });
      } catch (err) {
        out = Object.fromEntries(def.rows.map(r => [r, {state: "error", detail: err.message, kind: errorKind(err)}]));
      }
      // The store read again: a Refresh replaced it, and the old one is no longer shown.
      const live = overviewStore();
      if (gen !== generation || seq !== live.seq[route]) return;
      const at = Date.now();
      def.rows.forEach(r => { live.entries[r] = {...out[r], setting, at}; });
      renderOverviewStatusIfShown();
      if (announce && STATE.view === "overview") {
        const rows = overviewTables()["overview-views"].rows.filter(r => def.rows.includes(r.row));
        document.getElementById("check-announcement").textContent = rows.map(r => r.label + ": " + r.state_text +
          (r.state === "error" ? ". " + r.detail : r.state === "counted" ? uiText(". Attention: ", ". 주의 ") + (r.attention ?? 0) + uiText(", warnings: ", ", 경고 ") + (r.warnings ?? 0) : "")).join(". ");
      }
    }

    async function checkAllRoutes() {
      const store = overviewStore();
      const batch = store.batch = (store.batch || 0) + 1;
      const line = document.getElementById("check-announcement");
      line.textContent = uiText("Checking workspace reports.", "작업 공간 보고서를 검사하고 있습니다.");
      const routes = Object.keys(overviewRoutes()).filter(route => route !== "audit" || !calibGate(GROUPS, groupsState));
      await Promise.all(routes.map(route => checkRoute(route, false)));
      if (store === overviewStore() && batch === store.batch && STATE.view === "overview") {
        line.textContent = overviewStateLine(overviewTables()["overview-views"].rows);
      }
    }

    // The table's rows from the store and the calibration gate. A count a row lacks is null.
    function overviewStatusRows(entries, gate, groupsCount, groupsErr) {
      const words = {checking: uiText("Checking…", "검사 중…"), counted: uiText("Counted", "집계 완료"), nodata: uiText("No data", "데이터 없음"), error: uiText("Error", "오류"), none: uiText("Not checked", "미검사"), nostatus: uiText("No status", "상태 없음"), waiting: uiText("Waiting for groups", "그룹 대기 중"), groups_error: uiText("Groups failed", "그룹 로드 실패"), gated: uiText("Not audited", "분석 전")};
      return overviewRows().map(r => {
        const e = (entries || {})[r.row] || null;
        let state = e ? e.state : "none";
        let detail = e && typeof e.detail === "string" ? e.detail : "";
        if (e?.details) detail = uiText(...e.details);
        if (!r.route) {
          state = "nostatus";
          detail = uiText("A what-if over one group: open it to try a policy.", "그룹 하나를 열어 정책을 시험하세요.");
        } else if (r.row === "calib" && gate) {
          state = gate;
          detail = gate === "waiting" ? uiText("The labeled groups are still loading.", "정답이 있는 그룹을 불러오는 중입니다.")
            : gate === "groups_error" ? uiText("The labeled groups could not be loaded: ", "그룹을 불러오지 못했습니다. ") + String(groupsErr || "")
            : uiText("{0} labeled groups: auditing them here would bootstrap every one; the calibration view lists them.", "정답이 있는 그룹 {0}개를 모두 재표집하지 않도록 신뢰도 보정에서 목록으로 표시합니다.", Number(groupsCount));
        } else if (state === "none") {
          detail = uiText("Not checked yet: Check requests this view's report.", "검사 버튼을 누르면 이 화면의 보고서를 요청합니다.");
        }
        const counted = state === "counted" && e;
        const num = k => counted && typeof e[k] === "number" && Number.isFinite(e[k]) ? e[k] : null;
        const setting = e && typeof e.setting === "number" ? e.setting : null;
        const settingText = setting === null ? "" : (r.row === "calib" ? `n_boot ${setting}` : (r.row === "slices" ? "FDR " + fdrText(setting) : ""));
        const instant = typeof e?.at === "number" ? new Date(e.at) : null;
        const time = instant ? instant.toLocaleTimeString(uiText("en-US", "ko-KR")) : e?.at;
        const source = time && (state === "counted" || state === "nodata" || state === "error") ? [uiText("checked ", "확인 시각 ") + time, settingText].filter(Boolean).join(", ") : null;
        return {
          row: r.row, view: r.view, route: r.route, name: r.name, label: uiText(r.name, overviewViewLabels()[r.name]), unit: r.unit,
          state, state_text: words[state] || state, retrying: state === "checking" && e?.retrying === true,
          attention: num("attention"), warnings: num("warnings"), ok: num("ok"), other: num("other"), n_items: num("n_items"),
          detail: detail || null, source, checked_at: instant ? instant.toLocaleTimeString("en-US") : e?.at || null, setting,
          can_check: Boolean(r.route) && !(r.row === "calib" && gate),
        };
      });
    }

    function overviewStatusTable(rows) {
      return {
        spec: {
          id: "overview-views", caption: uiText("Status of each view", "화면별 상태"), file: "overview-status",
          columns: [
            {key: "name", name: uiText("View", "화면"), kind: "text", labels: overviewViewLabels()},
            {key: "unit", name: uiText("Unit", "단위"), kind: "text", labels: overviewUnitLabels()},
            {key: "state_text", name: uiText("State", "진행 상태"), kind: "text", showOnly: true},
            {key: "attention", name: uiText("Attention", "주의"), kind: "num", digits: 0},
            {key: "warnings", name: uiText("Warnings", "경고"), kind: "num", digits: 0},
            {key: "ok", name: uiText("OK", "정상"), kind: "num", digits: 0},
            {key: "other", name: uiText("Other", "기타"), kind: "num", digits: 0},
            {key: "check", name: uiText("Check", "검사"), kind: "button", act: "ov-check", text: uiText("Check", "검사"), data: {row: "row", route: "route"}, labelKey: "label", whenKey: "can_check"},
            {key: "open", name: uiText("Open", "열기"), kind: "button", act: "ov-open", text: uiText("Open", "열기"), data: {row: "row", view: "view"}, labelKey: "label"},
            {key: "detail", name: uiText("Detail", "상세"), kind: "text", showOnly: true, wide: true},
            {key: "source", name: uiText("Source", "출처"), kind: "text", showOnly: true},
            {key: "row", name: "row", kind: "text", exportOnly: true},
            {key: "state", name: "state", kind: "text", exportOnly: true},
            {key: "n_items", name: "n_items", kind: "num", digits: 0, exportOnly: true},
            {key: "checked_at", name: "checked_at", kind: "text", exportOnly: true},
            {key: "setting", name: "setting", kind: "num", exportOnly: true},
          ],
        },
        rows,
      };
    }

    // How many rows are in each state, in the table's words (summing to the rows).
    function overviewStateLine(rows) {
      const order = [];
      rows.forEach(r => { if (!order.includes(r.state_text)) order.push(r.state_text); });
      return order.map(w => `${rows.filter(r => r.state_text === w).length} ${w}`).join(" · ");
    }

    function overviewProgress(rows) {
      const eligible = rows.filter(r => r.can_check);
      const finished = eligible.filter(r => ["error", "counted", "nodata"].includes(r.state)).length;
      return `<progress aria-label="${uiText("Reports checked", "검사한 보고서")}" value="${finished}" max="${eligible.length}"></progress>
        <strong>${uiText("{0} of {1} eligible reports checked", "대상 {1}개 중 {0}개 검사 완료", finished, eligible.length)}</strong>`;
    }

    function overviewIssues(rows) {
      const failed = rows.filter(r => r.state === "error" || r.state === "groups_error" || r.retrying);
      const attention = rows.filter(r => r.attention > 0);
      const warnings = rows.filter(r => r.warnings > 0 && !(r.attention > 0));
      const issues = [...failed, ...attention, ...warnings];
      if (!issues.length) {
        const message = rows.some(r => r.state === "checking") ? uiText("Checks in progress. No issues reported so far.", "검사 중입니다. 현재까지 문제가 없습니다.")
          : rows.some(r => r.state === "counted") ? uiText("No issues in the reports with results.", "결과가 있는 보고서에 문제가 없습니다.")
          : rows.some(r => r.state === "nodata") ? uiText("No findings available from the completed checks.", "완료된 검사에서 확인할 항목이 없습니다.")
          : uiText("Run a check to see findings here.", "검사를 실행해 결과를 확인하세요.");
        return `<div class="sub">${message}</div>`;
      }
      return '<ul class="issue-list">' + issues.map(r => {
        const isFailure = r.state === "error" || r.state === "groups_error";
        const severity = r.retrying ? uiText("Checking…", "검사 중…") : isFailure ? uiText("Check failed", "검사 실패") : r.attention > 0 ? uiText("Attention", "주의") : uiText("Warning", "경고");
        const unitCount = n => uiText(`${n} ${n === 1 ? r.unit.replace(/s$/, "") : r.unit}`, `${overviewUnitLabels()[r.unit] || r.unit} ${n}개`);
        const counts = [];
        if (r.attention > 0) counts.push(unitCount(r.attention) + uiText(" requiring attention", " 주의 필요"));
        if (r.warnings > 0) counts.push(unitCount(r.warnings) + uiText(" with warnings", " 경고 있음"));
        const detail = isFailure ? r.detail : counts.join(" · ");
        const retry = (isFailure || r.retrying) && r.can_check ? `<button type="button" class="tool" data-act="ov-check" data-issue="true" aria-disabled="${Boolean(r.retrying)}" data-row="${escAttr(r.row)}" data-route="${escAttr(r.route)}" aria-label="${uiText("Retry: {0}", "다시 시도 {0}", esc(r.label || r.name))}">${uiText("Retry", "다시 시도")}</button>` : "";
        return `<li class="issue-row"><div class="issue-info"><strong>${esc(r.label || r.name)}</strong>
          <span class="badge ${r.retrying ? "badge-info" : severity === uiText("Warning", "경고") ? "badge-warn" : "badge-err"}">${severity}</span>
          <p class="sub">${esc(detail)}</p></div><div class="issue-actions">${retry}
          <button type="button" class="tool" data-act="ov-open" data-issue="true" data-row="${escAttr(r.row)}" data-view="${escAttr(r.view)}" aria-label="${uiText("Open: {0}", "열기 {0}", esc(r.label || r.name))}">${uiText("Open", "열기")}</button></div></li>`;
      }).join("") + "</ul>";
    }

    // The per-view table starts closed: before any check it is nine rows of "Not checked".
    function statusOpenAttr(rows) {
      return rows.some(r => ["checking", "counted", "nodata", "error", "groups_error"].includes(r.state)) ? " open" : "";
    }

    function overviewStatusHtml(t, tstate) {
      return `
        <section class="card check-panel" aria-labelledby="check-title">
          <div class="check-head"><h2 id="check-title">${uiText("Workspace checks", "작업 공간 검사")}</h2>
            <button type="button" class="tool" id="overview-check-all" data-act="ov-check-all">${uiText("Check all", "전체 검사")}</button></div>
          <div class="check-progress">
            <div id="overview-progress">${overviewProgress(t.rows)}</div>
            <div class="sub" id="overview-status-line">${esc(overviewStateLine(t.rows))}</div>
          </div>
          <h3>${uiText("Issues found", "발견된 문제")}</h3><div id="overview-issues">${overviewIssues(t.rows)}</div>
        </section>
        <details class="card status-details" id="overview-status-details"${statusOpenAttr(t.rows)}>
          <summary><h3>${uiText("Status of each view", "화면별 상태")}</h3> <span class="sub">${uiText("{0} views, each with its own Check", "화면 {0}개, 하나씩 검사할 수 있습니다", t.rows.length)}</span></summary>
          <div class="sub">${uiText("Each item counts once under its most severe status. Check all skips calibration above {0} labeled groups.", "각 항목은 가장 높은 심각도로 한 번만 집계합니다. 정답이 있는 그룹이 {0}개를 넘으면 전체 검사에서 신뢰도 보정을 건너뜁니다.", auditListLimit())}</div>
          ${tableHtml(t.spec, t.rows, tstate)}
        </details>`;
    }

    function overviewTables() {
      const t = overviewStatusTable(overviewStatusRows(overviewStore().entries, calibGate(GROUPS, groupsState), (GROUPS || []).length, groupsError));
      return {[t.spec.id]: t};
    }

    // Write the status block, keeping the table's filter box (its focus and composition) when the
    // table is already there, and the focus on the row action that had it.
    function renderOverviewStatus() {
      const el = document.getElementById("overview-status");
      const t = Object.values(overviewTables())[0];
      const active = document.activeElement;
      const box = tableBox(t.spec.id);
      if (box && el.contains(box)) {
        document.getElementById("overview-progress").innerHTML = overviewProgress(t.rows);
        document.getElementById("overview-issues").innerHTML = overviewIssues(t.rows);
        document.getElementById("overview-status-line").textContent = overviewStateLine(t.rows);
        refreshTable(t.spec.id);
      } else {
        el.innerHTML = overviewStatusHtml(t, TSTATE);
      }
      // A replaced row action or sort header gives the focus to its new copy (compared by dataset,
      // never a built selector: the values are identifiers).
      const act = active && active.dataset ? active.dataset.act : "";
      if ((act === "ov-check" || act === "ov-open" || act === "tk-sort") && !el.contains(active)) {
        const key = act === "tk-sort" ? "col" : "row";
        const next = Array.from(el.querySelectorAll("button[data-act]")).find(b =>
          b.dataset.act === act && b.dataset[key] === active.dataset[key] && b.dataset.issue === active.dataset.issue);
        if (next) next.focus();
        else if (active.dataset.issue) document.getElementById("overview-check-all").focus();
      }
    }

    function renderOverviewStatusIfShown() {
      if (STATE.view === "overview") renderOverviewStatus();
    }

