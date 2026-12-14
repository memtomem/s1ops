    // --- question lint and probe coherence ---------------------------------------------------------
    // Pure builders over one /api/lint response. The page decides nothing here: the counts are the
    // served `counts`, a rule's title is the catalog's entry for that id, and the probe rates are
    // the report's. No point is marked as a flip (the report serves rates, not a per-item verdict).
    async function loadLint(ctx = {}) {
      const d = await fetchJson("/api/lint", ctx.signal);
      if (isStale(ctx)) return;
      document.getElementById("lint-container").innerHTML = renderLint(d, ctx.opts ? ctx.opts() : {});
      if (ctx.keep) ctx.keep(d);
    }

    // Where a severity sorts: errors first. A key of the page's rows, never a column, so no export
    // carries it.
    function severityRank(severity) {
      return severity === "error" ? 0 : (severity === "warning" ? 1 : (severity === "info" ? 2 : 3));
    }

    // Points of a probe group a chart draws and its table lists, at most.
    function scatterLimit() {
      return 2000;
    }

    // The items of a probe group the page shows: its first scatterLimit() points in the report's
    // order. Both charts and the table are built from this one list, so every mark has its row.
    function probeShown(p) {
      return (Array.isArray(p.points) ? p.points : []).slice(0, scatterLimit());
    }

    // The findings as served (the export), with the catalog's title and "(file)" for a file-level
    // finding as the page's own columns.
    function lintFindingsTable(d) {
      const titles = new Map((d.rules || []).map(r => [r.id, r.title]));
      const rows = (d.findings || []).map(f => ({
        rule: f.rule, rule_title: titles.has(f.rule) ? titles.get(f.rule) : null, severity: f.severity, rank: severityRank(f.severity),
        question_text: f.question === null || f.question === undefined ? "(file)" : f.question, question: f.question,
        question_id: f.question_id, message: f.message, fix: f.fix, evidence: f.evidence,
      }));
      return {
        spec: {id: "lint:findings", caption: "Findings", file: "lint-findings", columns: [
          {key: "rule", name: "Rule", kind: "text"},
          {key: "rule_title", name: "Rule title", kind: "text", showOnly: true, wide: true},
          {key: "severity", name: "Severity", kind: "text", sortBy: "rank"},
          {key: "question_text", name: "Question", kind: "text", showOnly: true},
          {key: "question", name: "question", kind: "text", exportOnly: true},
          {key: "question_id", name: "Question ID", kind: "text"},
          {key: "message", name: "Message", kind: "text", wide: true},
          {key: "fix", name: "Fix", kind: "text", wide: true},
          {key: "evidence", name: "Evidence", kind: "text"},
        ]},
        rows,
      };
    }

    // The rule catalog as served. `counted` adds how many of the listed findings each rule has:
    // only for a questions file that was read (without one every count would be a 0 for a file
    // nobody linted).
    function lintRulesTable(d, counted) {
      const findings = d.findings || [];
      const rows = (d.rules || []).map(r => ({
        id: r.id, severity: r.severity, rank: severityRank(r.severity), title: r.title, fix: r.fix,
        findings: findings.filter(f => f.rule === r.id).length,
      }));
      const columns = [
        {key: "id", name: "Rule", kind: "text"},
        {key: "severity", name: "Severity", kind: "text", sortBy: "rank"},
        {key: "title", name: "Title", kind: "text", wide: true},
        {key: "fix", name: "Fix", kind: "text", wide: true},
      ];
      if (counted) columns.push({key: "findings", name: "Unsuppressed findings", kind: "num", digits: 0, showOnly: true});
      return {spec: {id: "lint:rules", caption: "Rule catalog", file: "lint-rules", columns}, rows};
    }

    function lintProbesTable(d) {
      const rows = (d.probe_audit || []).map(p => ({
        probe_question: p.probe_question, model_served: p.model_served, n_states: p.n_states,
        mean_twin_gap: p.mean_twin_gap, max_twin_gap: p.max_twin_gap, twin_flip_rate: p.twin_flip_rate,
        mean_inverse_error: p.mean_inverse_error, max_inverse_error: p.max_inverse_error, inverse_flip_rate: p.inverse_flip_rate,
        inverse_source: p.inverse_source,
      }));
      return {
        spec: {id: "lint:probes", caption: "Probe groups", file: "probe-groups", columns: [
          {key: "probe_question", name: "Probe question", kind: "text"},
          {key: "model_served", name: "Model served", kind: "text"},
          {key: "n_states", name: "Items", kind: "num", digits: 0},
          {key: "mean_twin_gap", name: "Mean twin gap", kind: "num", digits: 4},
          {key: "max_twin_gap", name: "Max twin gap", kind: "num", digits: 4},
          {key: "twin_flip_rate", name: "Twin flip rate", kind: "num", digits: 3},
          {key: "mean_inverse_error", name: "Mean inverse error", kind: "num", digits: 4},
          {key: "max_inverse_error", name: "Max inverse error", kind: "num", digits: 4},
          {key: "inverse_flip_rate", name: "Inverse flip rate", kind: "num", digits: 3},
          {key: "inverse_source", name: "Inverse wording", kind: "text"},
        ]},
        rows,
      };
    }

    // A probe group's name for a caption or a chart's title (plain text): its place in the report
    // first, since two names joined by a separator could be another group's.
    function probeGroupName(p, index) {
      return "group " + (Number(index) + 1) + ": " + [p.probe_question, p.model_served].join(" · ");
    }

    // A probe group's shown items. The id holds the group as a JSON pair, for the same reason.
    function lintPointsTable(p, index) {
      return {
        spec: {id: "lint:points:" + JSON.stringify([p.probe_question, p.model_served]), caption: "Items of " + probeGroupName(p, index),
          file: "probe-items-" + fileSafe([p.probe_question, p.model_served].join("-")), columns: [
            {key: "dataset", name: "Dataset", kind: "text"},
            {key: "item_id", name: "Item ID", kind: "text"},
            {key: "p_noul", name: "p (as asked)", kind: "num", digits: 4},
            {key: "p_twin_yes", name: "p (twin yes)", kind: "num", digits: 4},
            {key: "twin_gap", name: "Twin gap", kind: "num", digits: 4},
            {key: "p_inverse", name: "p (inverse)", kind: "num", digits: 4},
            {key: "inverse_sum", name: "Inverse sum", kind: "num", digits: 4},
          ]},
        rows: probeShown(p),
      };
    }

    // Every table the lint view shows for what it holds, by id.
    function lintTables(d) {
      const out = {};
      const add = t => { out[t.spec.id] = t; };
      const read = d && d.questions_file !== null && d.questions_file !== undefined;
      if (read) add(lintFindingsTable(d));
      add(lintRulesTable(d || {}, read));
      add(lintProbesTable(d || {}));
      ((d && d.probe_audit) || []).forEach((p, index) => add(lintPointsTable(p, index)));
      return out;
    }

    // The answer a probe chart sets against the question as asked: its key in a point and its names.
    function probeRole(kind) {
      return kind === "twin"
        ? {key: "p_twin_yes", article: "a twin", axis: "p (yes) of the twin", title: "Twin coherence of ", ref: "y = x (the two answers agree)"}
        : {key: "p_inverse", article: "an inverse", axis: "p of the inverse", title: "Inverse coherence of ", ref: "y = 1 − x (the two answers sum to 1)"};
    }

    // An item's tooltip line in a probe chart (plain text: the chart kit escapes it).
    function probeTip(pt, kind) {
      const item = (pt.dataset === null || pt.dataset === undefined ? "" : String(pt.dataset) + " · ") + String(pt.item_id);
      const rest = kind === "twin"
        ? ", twin p(yes) " + fmtNum(pt.p_twin_yes, 4) + ", gap " + fmtNum(pt.twin_gap, 4)
        : ", inverse p " + fmtNum(pt.p_inverse, 4) + ", sum " + fmtNum(pt.inverse_sum, 4);
      return item + ": p " + fmtNum(pt.p_noul, 4) + rest;
    }

    // One probe role against the question as asked, a dot per shown item that has that answer, on
    // a square plot (both axes 0..1, gridlines at the quarters, so the 0.5 lines mark the sides a
    // flip is counted on) with the line coherent answers lie on.
    function probeScatterHtml(p, shown, kind, details, index) {
      const W = 460, ml = 52, mr = 14, mt = 12, side = W - ml - mr;
      const role = probeRole(kind);
      const x = scaleLinear(0, 1, ml, ml + side), y = scaleLinear(0, 1, mt + side, mt);
      const ticks = [0, 0.25, 0.5, 0.75, 1];
      const pts = shown.filter(pt => typeof pt[role.key] === "number" && Number.isFinite(pt[role.key]));
      const at = pt => ({x: x(finite(pt.p_noul)), y: y(finite(pt[role.key]))});
      let body = svgAxes({x, y, xTicks: ticks, yTicks: ticks, left: ml, right: ml + side, top: mt, bottom: mt + side,
        digits: 2, xName: "p of the question as asked", yName: role.axis});
      const from = kind === "twin" ? 0 : 1;
      body += `<line class="ref" x1="${px(x(0))}" y1="${px(y(from))}" x2="${px(x(1))}" y2="${px(y(1 - from))}" />`;
      body += svgDots(pts.map(at), "ser-1", "small");
      body += svgHits(pointSpots(pts, at).map(s => ({x: s.x, y: s.y,
        tip: s.items.slice(0, 8).map(pt => probeTip(pt, kind)).join("\n") + (s.items.length > 8 ? `\n+${s.items.length - 8} more at this point (all are in the table)` : "")})));
      return svgFrame({w: W, h: mt + side + 40, details, title: role.title + probeGroupName(p, index),
        desc: `The probability of the question as asked (x) against the ${role.axis} (y) for ${pts.length} items, with the reference line ${role.ref}.`}, body);
    }

    // What the probe statistics mean, for a reader who has not seen a probe (plain text).
    function probeRuleText() {
      return "A probe asks one question three ways: as it is (noul, probability p), as a yes / no choice (its twin, p_yes), and negated (its inverse, p_inverse). " +
        "A coherent model gives p ≈ p_yes and p + p_inverse ≈ 1. Twin gap = |p − p_yes|; inverse error = |p + p_inverse − 1|. " +
        "A twin flip is the two answers on different sides of 0.5; an inverse flip is the question and its inverse on the same side (0.5 itself counts as the upper side). " +
        "Items counts the items with an answered noul probe. Inverse wording: supplied (the question's own), generated (\"Is it false that: ...\"), or empty when the group's inverse records do not all carry one tag.";
    }

    // One probe group: its two charts and its items. `index` makes its DOM id unique in the view.
    function probeBlockHtml(p, index, tstate) {
      const all = Array.isArray(p.points) ? p.points : [];
      const shown = probeShown(p);
      const head = `<h4 class="block-head">Group ${Number(index) + 1}: ${esc(p.probe_question)} · ${esc(p.model_served)} (${esc(fmtNum(p.n_states, 0))} items with a noul answer)</h4>`;
      if (!all.length) {
        return head + `<div class="sub">No item of this group has an answered noul probe, so there is nothing to pair.</div>`;
      }
      const domId = "lint-points-table-" + Number(index);
      const cut = all.length > shown.length
        ? `<div class="sub" style="margin:0 0 8px">This group has ${all.length} items; the page shows the first ${shown.length} in the report's order. <code>s1 lint probe-audit</code> prints every item.</div>`
        : "";
      const figure = kind => {
        const role = probeRole(kind);
        const k = shown.filter(pt => typeof pt[role.key] === "number" && Number.isFinite(pt[role.key])).length;
        const count = `${k} of the ${shown.length} items shown have ${role.article} answer.`;
        if (!k) return `<div class="sub">${count}</div>`;
        const where = kind === "twin"
          ? "A twin flip lies in the upper-left or lower-right quarter."
          : "An inverse flip lies in the lower-left or upper-right quarter.";
        return chartFigure({legend: svgLegend([{name: role.ref, cls: "ref"}]), svg: probeScatterHtml(p, shown, kind, domId, index),
          caption: `One dot per item. Coherent answers lie on the dashed line. ${where} ${count} Hover a dot for its item; the same values are in the Items table.`});
      };
      const t = lintPointsTable(p, index);
      return `${head}${cut}
          <div class="grid-2">
            <div>${figure("twin")}</div>
            <div>${figure("inverse")}</div>
          </div>
          <div class="panel-block scroll-table">${tableHtml({...t.spec, domId, allRows: true}, t.rows, tstate)}</div>`;
    }

    function lintFindingsCardHtml(d, tstate) {
      if (d.questions_file === null || d.questions_file === undefined) {
        return `<div class="card"><h3>Static Question Lint Diagnostics</h3><div class="sub">No questions file found in this workspace (questions.json): nothing was linted.</div></div>`;
      }
      const c = d.counts || {};
      const n = Number(d.n_findings);
      const t = lintFindingsTable(d);
      const counters = [["error", "badge-err"], ["warning", "badge-warn"], ["info", "badge-info"], ["suppressed", "badge-none"]]
        .map(([key, cls]) => `<span class="badge ${cls}">${key} ${esc(fmtNum(c[key], 0))}</span>`).join(" · ");
      const table = t.rows.length
        ? `<div class="panel-block scroll-table">${tableHtml(t.spec, t.rows, tstate)}</div>
          <div class="calib-note">Evidence names the section of the research report a rule rests on; that report is not shipped with s1ops.</div>`
        : `<div class="sub">No unsuppressed finding in this file.</div>`;
      return `
        <div class="card">
          <h3>Static Question Lint Diagnostics (${n} ${n === 1 ? "finding" : "findings"})</h3>
          <div class="sub">File: <span class="mono">${esc(d.questions_file)}</span></div>
          <div style="margin:8px 0 4px">${counters}</div>
          <div class="sub" style="margin:0 0 8px">Suppressed findings are silenced by the questions file's own ignore lists (<code>x-s1-lint</code> / <code>x-jev-lint</code>); they are counted, not listed (<code>s1 lint check --format json</code> lists them).</div>
          ${table}
        </div>`;
    }

    function lintProbeCardHtml(d, tstate) {
      const probes = d.probe_audit || [];
      const head = `<h3>Probe Coherence Audit (Noul vs Yes/No Twin &amp; Polarity Inverse Sum)</h3>`;
      if (!probes.length) {
        return `<div class="card">${head}<div class="sub">No probe coherence group: the probe records file is missing or holds no answered record with a <code>probe_role</code>.</div></div>`;
      }
      const t = lintProbesTable(d);
      return `
        <div class="card">
          ${head}
          ${tableHtml({...t.spec, domId: "lint-probes-table"}, t.rows, tstate)}
          <div class="calib-note">${esc(probeRuleText())}</div>
          ${probes.map((p, index) => probeBlockHtml(p, index, tstate)).join("")}
        </div>`;
    }

    function lintRulesCardHtml(d, tstate) {
      const read = d.questions_file !== null && d.questions_file !== undefined;
      const t = lintRulesTable(d, read);
      const counted = read ? " Unsuppressed findings counts the findings listed above; a rule with 0 may still have suppressed ones." : " No questions file was read, so no rule has a count.";
      return `
        <div class="card">
          <h3>Lint rules</h3>
          <div class="scroll-table">${tableHtml({...t.spec, domId: "lint-rules-table"}, t.rows, tstate)}</div>
          <div class="calib-note">Every rule <code>s1 lint check</code> knows (JL000 to JL060, with gaps); <code>s1 lint rules</code> prints the same list.${counted}</div>
        </div>`;
    }

    function renderLint(d, opts) {
      const tstate = (opts && opts.tstate) || {};
      return lintFindingsCardHtml(d, tstate) + lintProbeCardHtml(d, tstate) + lintRulesCardHtml(d, tstate);
    }

