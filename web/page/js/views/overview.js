    // --- overview: each view's status -------------------------------------------------------------
    // The overview counts only what it requested itself: one request per route, on Check or Check
    // all, never on landing. Each item of a row's unit is counted once, at the worst status badge
    // its view shows for it (the view's own helper). Nothing is pooled across groups or questions.
    // The store lives in viewData, so a Refresh empties it with every other payload.

    function overviewStore() {
      return viewData._overview || (viewData._overview = {seq: {}, entries: {}});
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
      const counts = {attention: 0, warnings: 0, ok: 0, other: 0};
      items.forEach(badges => { counts[badgeBucket(badges.map(b => b.cls))] += 1; });
      const names = [];
      items.forEach(badges => badges.forEach(b => { if (!names.includes(b.name)) names.push(b.name); }));
      const parts = names.map(name => `${items.filter(badges => badges.some(b => b.name === name)).length} of ${items.length} ${unit}: ${name}`);
      return {state: "counted", ...counts, n_items: items.length, detail: parts.join("; ")};
    }

    function calibSummary(d) {
      const groups = d.groups || [];
      if (!groups.length) return {state: "nodata", detail: "No labeled, answered records."};
      return countedSummary(groups.map(calibStatusBadges), "groups");
    }

    // The served counts as served: error, warning and info are the lint view's err, warn and info
    // badges; no finding is not an OK thing, so OK is null.
    function lintSummary(d) {
      const c = d.counts || {};
      const n = v => typeof v === "number" && Number.isFinite(v) ? v : null;
      const probes = (d.probe_audit || []).length;
      const probeText = probes ? ` ${probes} probe group(s) are in the lint view.` : "";
      if (d.questions_file === null || d.questions_file === undefined) return {state: "nodata", detail: "No questions file." + probeText};
      const total = [c.error, c.warning, c.info].every(v => n(v) !== null) ? c.error + c.warning + c.info : null;
      return {
        state: "counted", attention: n(c.error), warnings: n(c.warning), ok: null, other: n(c.info), n_items: total,
        detail: `${fmtNum(n(d.n_findings), 0)} unsuppressed findings; ${fmtNum(n(c.suppressed), 0)} suppressed.` + probeText,
      };
    }

    function slicesSummary(d) {
      const groups = d.groups || [];
      if (!groups.length) return {state: "nodata", detail: "No labeled, answered records."};
      const out = countedSummary(groups.map(g => (g.answerability || []).map(m => {
        const v = answerabilityVerdict(m, d.min_n);
        return {cls: v.cls, name: v.text};
      })), "groups");
      const sig = groups.filter(g => (g.error_slices || []).some(e => e.significant === true)).length;
      out.detail = (out.detail ? out.detail + "; " : "") + `${sig} of ${groups.length} groups have a significant error slice`;
      return out;
    }

    // Compare and its judge audit, from one response.
    function compareSummaries(d) {
      const sh = d.shadow || {};
      const qs = sh.questions || [];
      let compare;
      if (!Object.prototype.hasOwnProperty.call(sh, "shared_pairs")) compare = {state: "nodata", detail: "The primary or the shadow records file is missing."};
      else if (!qs.length) compare = {state: "nodata", detail: "The two record files share no answered (item, question) pair."};
      else compare = countedSummary(qs.map(q => [{cls: compareBadge(q).cls, name: compareBadge(q).text}]), "questions");
      const judge = d.judge ? countedSummary([[{cls: judgeBadge(d.judge.overall || {}).cls, name: judgeBadge(d.judge.overall || {}).text}]], "audit")
        : {state: "nodata", detail: "No judge grades (no file, or an empty one)."};
      return {compare, judge};
    }

    // The served summary as served; drift's statuses are CRITICAL, WARN and OK only.
    function driftSummary(d) {
      const s = d.summary || {};
      const n = v => typeof v === "number" && Number.isFinite(v) ? v : null;
      if (!(n(s.n_questions) > 0)) return {state: "nodata", detail: "The reference or the canary records file is missing, or they share no question."};
      return {
        state: "counted", attention: n(s.critical), warnings: n(s.warn), ok: n(s.ok), other: null, n_items: n(s.n_questions),
        detail: `${fmtNum(n(s.n_questions), 0)} questions: ${fmtNum(n(s.critical), 0)} CRITICAL, ${fmtNum(n(s.warn), 0)} WARN, ${fmtNum(n(s.ok), 0)} OK`,
      };
    }

    function checkpointsSummary(d) {
      const cks = d.checkpoints || [];
      if (!cks.length) return {state: "nodata", detail: "No training manifest, run record or answered record."};
      return countedSummary(cks.map(c => {
        const st = checkpointStatus(c);
        return [{cls: st.cls, name: st.text}, ...checkpointNotes(c).map(x => ({cls: x.cls, name: x.name}))];
      }), "checkpoints");
    }

    // Each route: the rows it fills, its URL and the view setting it is computed under (kept with
    // the answer and printed from there), and the summaries by row.
    function overviewRoutes() {
      return {
        audit: {rows: ["calib"], url: st => apiUrl("/api/audit", {n_boot: st.nboot}), setting: st => st.nboot, summarize: d => ({calib: calibSummary(d)})},
        lint: {rows: ["lint"], url: () => "/api/lint", setting: () => null, summarize: d => ({lint: lintSummary(d)})},
        slices: {rows: ["slices"], url: st => apiUrl("/api/slices", {fdr_q: st.fdrq}), setting: st => st.fdrq, summarize: d => ({slices: slicesSummary(d)})},
        compare: {rows: ["compare", "judge"], url: () => "/api/compare", setting: () => null, summarize: compareSummaries},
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
        out = def.summarize(await fetchJson(def.url(STATE)));
      } catch (err) {
        out = Object.fromEntries(def.rows.map(r => [r, {state: "error", detail: err.message, kind: errorKind(err)}]));
      }
      // The store read again: a Refresh replaced it, and the old one is no longer shown.
      const live = overviewStore();
      if (gen !== generation || seq !== live.seq[route]) return;
      const at = new Date().toLocaleTimeString();
      def.rows.forEach(r => { live.entries[r] = {...out[r], setting, at}; });
      renderOverviewStatusIfShown();
      if (announce && STATE.view === "overview") {
        const rows = overviewTables()["overview-views"].rows.filter(r => def.rows.includes(r.row));
        document.getElementById("check-announcement").textContent = rows.map(r => r.name + ": " + r.state_text +
          (r.state === "error" ? ". " + r.detail : r.state === "counted" ? ". Attention: " + (r.attention ?? 0) + ", warnings: " + (r.warnings ?? 0) : "")).join(". ");
      }
    }

    async function checkAllRoutes() {
      const store = overviewStore();
      const batch = store.batch = (store.batch || 0) + 1;
      const line = document.getElementById("check-announcement");
      line.textContent = "Checking workspace reports.";
      const routes = Object.keys(overviewRoutes()).filter(route => route !== "audit" || !calibGate(GROUPS, groupsState));
      await Promise.all(routes.map(route => checkRoute(route, false)));
      if (store === overviewStore() && batch === store.batch && STATE.view === "overview") {
        line.textContent = overviewStateLine(overviewTables()["overview-views"].rows);
      }
    }

    // The table's rows from the store and the calibration gate. A count a row lacks is null.
    function overviewStatusRows(entries, gate, groupsCount, groupsErr) {
      const words = {checking: "Checking…", counted: "Counted", nodata: "No data", error: "Error", none: "Not checked", nostatus: "No status", waiting: "Waiting for groups", groups_error: "Groups failed", gated: "Not audited"};
      return overviewRows().map(r => {
        const e = (entries || {})[r.row] || null;
        let state = e ? e.state : "none";
        let detail = e && typeof e.detail === "string" ? e.detail : "";
        if (!r.route) {
          state = "nostatus";
          detail = "A what-if over one group: open it to try a policy.";
        } else if (r.row === "calib" && gate) {
          state = gate;
          detail = gate === "waiting" ? "The labeled groups are still loading."
            : gate === "groups_error" ? "The labeled groups could not be loaded: " + String(groupsErr || "")
            : `${Number(groupsCount)} labeled groups: auditing them here would bootstrap every one; the calibration view lists them.`;
        } else if (state === "none") {
          detail = "Not checked yet: Check requests this view's report.";
        }
        const counted = state === "counted" && e;
        const num = k => counted && typeof e[k] === "number" && Number.isFinite(e[k]) ? e[k] : null;
        const setting = e && typeof e.setting === "number" ? e.setting : null;
        const settingText = setting === null ? "" : (r.row === "calib" ? `n_boot ${setting}` : (r.row === "slices" ? "FDR " + fdrText(setting) : ""));
        const source = e && e.at && (state === "counted" || state === "nodata" || state === "error") ? ["checked " + e.at, settingText].filter(Boolean).join(", ") : null;
        return {
          row: r.row, view: r.view, route: r.route, name: r.name, unit: r.unit,
          state, state_text: words[state] || state, retrying: state === "checking" && e?.retrying === true,
          attention: num("attention"), warnings: num("warnings"), ok: num("ok"), other: num("other"), n_items: num("n_items"),
          detail: detail || null, source, checked_at: e && e.at ? e.at : null, setting,
          can_check: Boolean(r.route) && !(r.row === "calib" && gate),
        };
      });
    }

    function overviewStatusTable(rows) {
      return {
        spec: {
          id: "overview-views", caption: "Status of each view", file: "overview-status",
          columns: [
            {key: "name", name: "View", kind: "text"},
            {key: "unit", name: "Unit", kind: "text"},
            {key: "state_text", name: "State", kind: "text", showOnly: true},
            {key: "attention", name: "Attention", kind: "num", digits: 0},
            {key: "warnings", name: "Warnings", kind: "num", digits: 0},
            {key: "ok", name: "OK", kind: "num", digits: 0},
            {key: "other", name: "Other", kind: "num", digits: 0},
            {key: "check", name: "Check", kind: "button", act: "ov-check", text: "Check", data: {row: "row", route: "route"}, labelKey: "name", whenKey: "can_check"},
            {key: "open", name: "Open", kind: "button", act: "ov-open", text: "Open", data: {row: "row", view: "view"}, labelKey: "name"},
            {key: "detail", name: "Detail", kind: "text", showOnly: true, wide: true},
            {key: "source", name: "Source", kind: "text", showOnly: true},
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
      return `<progress aria-label="Reports checked" value="${finished}" max="${eligible.length}"></progress>
        <strong>${finished} of ${eligible.length} eligible reports checked</strong>`;
    }

    function overviewIssues(rows) {
      const failed = rows.filter(r => r.state === "error" || r.state === "groups_error" || r.retrying);
      const attention = rows.filter(r => r.attention > 0);
      const warnings = rows.filter(r => r.warnings > 0 && !(r.attention > 0));
      const issues = [...failed, ...attention, ...warnings];
      if (!issues.length) {
        const message = rows.some(r => r.state === "checking") ? "Checks in progress. No issues reported so far."
          : rows.some(r => r.state === "counted") ? "No issues in the reports with results."
          : rows.some(r => r.state === "nodata") ? "No findings available from the completed checks."
          : "Run a check to see findings here.";
        return `<div class="sub">${message}</div>`;
      }
      return '<ul class="issue-list">' + issues.map(r => {
        const isFailure = r.state === "error" || r.state === "groups_error";
        const severity = r.retrying ? "Checking…" : isFailure ? "Check failed" : r.attention > 0 ? "Attention" : "Warning";
        const unitCount = n => `${n} ${n === 1 ? r.unit.replace(/s$/, "") : r.unit}`;
        const counts = [];
        if (r.attention > 0) counts.push(unitCount(r.attention) + " requiring attention");
        if (r.warnings > 0) counts.push(unitCount(r.warnings) + " with warnings");
        const detail = isFailure ? r.detail : counts.join(" · ");
        const retry = (isFailure || r.retrying) && r.can_check ? `<button type="button" class="tool" data-act="ov-check" data-issue="true" aria-disabled="${Boolean(r.retrying)}" data-row="${esc(r.row)}" data-route="${esc(r.route)}" aria-label="Retry: ${esc(r.name)}">Retry</button>` : "";
        return `<li class="issue-row"><div class="issue-info"><strong>${esc(r.name)}</strong>
          <span class="badge ${r.retrying ? "badge-info" : severity === "Warning" ? "badge-warn" : "badge-err"}">${severity}</span>
          <p class="sub">${esc(detail)}</p></div><div class="issue-actions">${retry}
          <button type="button" class="tool" data-act="ov-open" data-issue="true" data-row="${esc(r.row)}" data-view="${esc(r.view)}" aria-label="Open: ${esc(r.name)}">Open</button></div></li>`;
      }).join("") + "</ul>";
    }

    function overviewStatusHtml(t, tstate) {
      return `
        <section class="card check-panel" aria-labelledby="check-title">
          <div class="check-head"><h2 id="check-title">Workspace checks</h2>
            <button type="button" class="tool" id="overview-check-all" data-act="ov-check-all">Check all</button></div>
          <div class="check-progress">
            <div id="overview-progress">${overviewProgress(t.rows)}</div>
            <div class="sub" id="overview-status-line">${esc(overviewStateLine(t.rows))}</div>
          </div>
          <h3>Needs attention</h3><div id="overview-issues">${overviewIssues(t.rows)}</div>
        </section>
        <div class="card">
          <h3>Status of each view</h3>
          <div class="sub">Each item counts once under its most severe status. Check all skips calibration above ${auditListLimit()} labeled groups.</div>
          ${tableHtml(t.spec, t.rows, tstate)}
        </div>`;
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

