    // --- slices and blind label audit ---------------------------------------------------------------
    // Two independent reports in one view: /api/slices (per group: answerability and error slices)
    // and /api/labelaudit (a ranking of label disagreements). Nothing here is computed from both.
    // The settings a response was asked with (fdrq, topk) are kept with it, so a title never shows
    // a q the server did not use. Each request settles on its own: a failed one is its report's
    // error card (`slicesError` / `labelsError`, its report null), and the other report is shown.
    async function loadSlicesAndLabels(ctx = {}) {
      const params = ctx.params || {};
      const list = ctx.mode === "list";
      let slices = null, labels;
      if (list) {
        [labels] = await Promise.allSettled([fetchJson(apiUrl("/api/labelaudit", {...params, top_k: ctx.topk}), ctx.signal)]);
      } else {
        [slices, labels] = await Promise.allSettled([
          fetchJson(apiUrl("/api/slices", {...params, fdr_q: ctx.fdrq}), ctx.signal),
          fetchJson(apiUrl("/api/labelaudit", {...params, top_k: ctx.topk}), ctx.signal),
        ]);
      }
      if (isStale(ctx)) return;
      const d = {
        slices: slices && slices.status === "fulfilled" ? slices.value : null,
        labels: labels.status === "fulfilled" ? labels.value : null,
        slicesError: slices && slices.status === "rejected" ? settledError(slices.reason) : null,
        labelsError: labels.status === "rejected" ? settledError(labels.reason) : null,
        list: list ? (ctx.groups || []) : null,
        fdrq: ctx.fdrq,
        topk: ctx.topk,
        grouped: Boolean(params.question_id),
      };
      // Kept only once it is on screen: a payload the renderer throws on leaves nothing behind the
      // error card for a later re-render or table action to read.
      document.getElementById("slices-container").innerHTML = renderSlices(d, ctx.opts ? ctx.opts() : {});
      if (ctx.keep) ctx.keep(d);
      const failures = [["Slices", d.slicesError], ["Label audit", d.labelsError]].filter(([, err]) => err);
      if (failures.length) {
        const details = failures.map(([name, err]) => name + ": " + err.message.split(/\r?\n/)[0]).join(". ");
        return failures.length === 2 ? {failure: details} : {partial: "Partially loaded Slices. Failed to load " + details};
      }
    }

    // What a rejected request leaves for its card: the message and the status `errorKind` reads,
    // as plain data, so a kept payload re-renders the same card.
    function settledError(reason) {
      const message = reason && reason.message !== undefined ? reason.message : reason;
      return {message: String(message), status: reason && typeof reason.status === "number" ? reason.status : null};
    }

    // Lanes a lane chart draws at most; the table under it holds every row.
    function laneLimit() {
      return 30;
    }

    // How many monospace cells a grapheme cluster takes beside an axis: two for the East Asian wide
    // and fullwidth ranges (Hangul, kana, CJK ideographs, fullwidth forms) and emoji, else one.
    function clusterCells(cluster) {
      const c = cluster.codePointAt(0);
      const wide = (c >= 0x1100 && c <= 0x115f) || (c >= 0x2e80 && c <= 0xa4cf) || (c >= 0xac00 && c <= 0xd7a3) ||
        (c >= 0xf900 && c <= 0xfaff) || (c >= 0xfe30 && c <= 0xfe4f) || (c >= 0xff00 && c <= 0xff60) ||
        (c >= 0xffe0 && c <= 0xffe6) || (c >= 0x1f300 && c <= 0x1faff) || (c >= 0x20000 && c <= 0x3fffd);
      return wide ? 2 : 1;
    }

    // A lane's name within `cells` monospace cells: whole when it fits, else its leading grapheme
    // clusters and an ellipsis (clusters from Intl.Segmenter, so a combining mark stays on its
    // base; code points where there is none, so a surrogate pair is never split).
    function laneName(name, cells) {
      const text = String(name ?? "");
      const parts = typeof Intl !== "undefined" && Intl.Segmenter
        ? Array.from(new Intl.Segmenter(undefined, {granularity: "grapheme"}).segment(text), part => part.segment)
        : Array.from(text);
      const widths = parts.map(clusterCells);
      if (widths.reduce((a, b) => a + b, 0) <= cells) return text;
      let used = 0, kept = 0;
      while (kept < parts.length && used + widths[kept] <= cells - 1) {
        used += widths[kept];
        kept += 1;
      }
      return parts.slice(0, kept).join("") + "…";
    }

    // What the lane charts share: names in the left margin (`cells` of 10px monospace, 18 unless a
    // chart asks for more), one lane per row on a 24px pitch, x = a rate in [0, 1]. A lane's two
    // marks sit 4px above and below its middle or on it, so marks of neighbouring lanes are at
    // least 8px apart.
    function laneFrame(count, cells) {
      const W = 460, ml = 18 + 6 * (cells === undefined ? 18 : cells), mr = 14, mt = 12, pitch = 24;
      const bottom = mt + pitch * count;
      return {W, H: bottom + 40, ml, mr, mt, bottom, x: scaleLinear(0, 1, ml, W - mr), mid: i => mt + pitch * i + pitch / 2};
    }

    function laneAxes(f, xName) {
      return svgAxes({x: f.x, y: () => 0, xTicks: niceTicks(0, 1, 5), yTicks: [], left: f.ml, right: f.W - f.mr, top: f.mt, bottom: f.bottom,
        digits: 1, xName, yName: ""});
    }

    function laneLabel(f, i, text) {
      return `<text x="${px(f.ml - 8)}" y="${px(f.mid(i) + 3)}" text-anchor="end">${esc(text)}</text>`;
    }

    // What a lane chart says when it draws fewer rows than its table holds (plain text).
    function laneLimitNote(total, what) {
      return total > laneLimit() ? " The first " + laneLimit() + " of " + total + " " + what + " are drawn; every one is in the table." : "";
    }

    // A proportion with its interval as percentages ("85.0% [64.0%, 94.8%]"); "N/A" for a non-number.
    function pctCi(v, ci) {
      const pct = n => typeof n === "number" && Number.isFinite(n) ? (n * 100).toFixed(1) + "%" : "N/A";
      const pair = Array.isArray(ci) ? ci : [null, null];
      return pct(v) + " [" + pct(pair[0]) + ", " + pct(pair[1]) + "]";
    }

    // The false discovery rate a response was asked with, as plain text. A request that named none
    // ran at the server's default, which the page does not know.
    function fdrText(fdrq) {
      return typeof fdrq === "number" && Number.isFinite(fdrq) ? "q ≤ " + fdrq.toFixed(2) : "q ≤ the server's default";
    }

    // When /api/slices tests a feature (its min_support and the one-item rest), as plain text.
    function testedRuleText() {
      return "A feature is tested when at least 5 of the group's items carry it and at least one does not.";
    }

    // A slice's tooltip (plain text: the chart kit escapes it).
    function sliceTip(m, minN) {
      return String(m.slice) + "\nn = " + fmtNum(m.n, 0) + "\naccuracy " + pctCi(m.accuracy, m.ci) +
        "\nnull (" + String(m.null_kind) + ") " + pctCi(m.null_accuracy, m.null_ci) + "\n" + answerabilityVerdict(m, minN).text;
    }

    // One lane per slice: its accuracy (circle) and its null baseline (square), each with its 95%
    // Wilson interval. A slice is answerable when the upper lane's interval lies wholly right of
    // the lower one's and it has enough items.
    function slicesForestHtml(g, minN, details) {
      const rows = (g.answerability || []).slice(0, laneLimit());
      const f = laneFrame(rows.length);
      let body = laneAxes(f, "accuracy");
      rows.forEach((m, i) => {
        const mid = f.mid(i), tip = sliceTip(m, minN);
        const ci = Array.isArray(m.ci) ? m.ci : [], nullCi = Array.isArray(m.null_ci) ? m.null_ci : [];
        body += laneLabel(f, i, laneName(m.slice, 18));
        body += svgWhiskersH([{y: mid - 4, x0: f.x(finite(ci[0])), x1: f.x(finite(ci[1]))}], "ser-1");
        body += svgWhiskersH([{y: mid + 4, x0: f.x(finite(nullCi[0])), x1: f.x(finite(nullCi[1]))}], "ser-2");
        body += svgDots([{x: f.x(finite(m.accuracy)), y: mid - 4, tip}], "ser-1", "circle");
        body += svgDots([{x: f.x(finite(m.null_accuracy)), y: mid + 4, tip}], "ser-2", "square");
      });
      // Plain text: svgFrame escapes the title and description.
      return svgFrame({w: f.W, h: f.H, details, title: "Answerability of " + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: "Per slice, the accuracy and the null baseline, each with its 95% Wilson interval."}, body);
    }

    // An error slice's tooltip (plain text: the chart kit escapes it).
    function errorSliceTip(e, fdrq) {
      const rate = (errors, n, r) => fmtNum(errors, 0) + " of " + fmtNum(n, 0) + " wrong (" + fmtRate(r) + ")";
      const odds = `${e.odds_ratio !== null ? e.odds_ratio.toFixed(2) : 'N/A'}`;
      return String(e.feature) + "\ninside: " + rate(e.slice_errors, e.slice_n, e.slice_error_rate) +
        "\noutside: " + rate(e.rest_errors, e.rest_n, e.rest_error_rate) + "\nodds ratio " + odds +
        "\np = " + pText(e.p_value) + ", q = " + pText(e.q_value) + "\n" + (e.significant ? "significant" : "not significant") + " at " + fdrText(fdrq);
    }

    // One lane per tested feature, in the served order: the error rate of the items that carry it
    // (circle) and of the rest (square), joined. " *" after a name is the server's `significant`.
    function slicesDumbbellHtml(g, fdrq, details) {
      const rows = (g.error_slices || []).slice(0, laneLimit());
      const f = laneFrame(rows.length);
      let body = laneAxes(f, "error rate");
      rows.forEach((e, i) => {
        const mid = f.mid(i), tip = errorSliceTip(e, fdrq);
        const inside = f.x(finite(e.slice_error_rate)), outside = f.x(finite(e.rest_error_rate));
        body += laneLabel(f, i, laneName(e.feature, 16) + (e.significant ? " *" : ""));
        if (Number.isFinite(inside) && Number.isFinite(outside)) {
          body += `<line class="link" x1="${px(inside)}" y1="${px(mid)}" x2="${px(outside)}" y2="${px(mid)}" />`;
        }
        body += svgDots([{x: outside, y: mid, tip}], "ser-2", "square");
        body += svgDots([{x: inside, y: mid, tip}], "ser-1", "circle");
      });
      return svgFrame({w: f.W, h: f.H, details, title: "Error slices of " + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: "Per tested feature, the error rate of the items that carry it and of the rest."}, body);
    }

    // A group's two tables, keyed by table id (the view, the table and the group key, so a sort or
    // filter survives a refetch). The percent and verdict columns are the page's text over the
    // served numbers, which are the export.
    function slicesGroupTables(g, minN, fdrq, index = 0) {
      const context = tableGroupContext(g, index);
      const key = JSON.stringify([g.question_id, g.model_served, g.primitive]);
      const groupCols = [
        {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
        {key: "model_served", name: "model_served", kind: "text", exportOnly: true},
        {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
      ];
      const ident = {question_id: g.question_id, model_served: g.model_served, primitive: g.primitive};
      const file = fileSafe([g.question_id, g.model_served, g.primitive].join("-"));
      const answerability = (g.answerability || []).map(m => ({
        ...ident, slice: m.slice, n: m.n, accuracy_text: pctCi(m.accuracy, m.ci), null_text: pctCi(m.null_accuracy, m.null_ci),
        null_kind: m.null_kind, verdict: answerabilityVerdict(m, minN).text,
        accuracy: m.accuracy, ci: m.ci, null_accuracy: m.null_accuracy, null_ci: m.null_ci, answerable: m.answerable,
      }));
      const errors = (g.error_slices || []).map(e => ({
        ...ident, feature: e.feature, slice_n: e.slice_n, slice_errors: e.slice_errors, slice_error_rate: e.slice_error_rate,
        rest_n: e.rest_n, rest_errors: e.rest_errors, rest_error_rate: e.rest_error_rate, odds_ratio: e.odds_ratio,
        p_value: e.p_value, q_value: e.q_value, significant_text: e.significant ? "yes" : "no", significant: e.significant,
      }));
      return {
        answerability: {
          spec: {id: "slices:answerability:" + key, context, caption: "Answerability by slice", file: `slices-answerability-${file}`, columns: [
            ...groupCols,
            {key: "slice", name: "Slice", kind: "text"},
            {key: "n", name: "n", kind: "num", digits: 0},
            {key: "accuracy_text", name: "Accuracy (95% CI)", kind: "text", sortBy: "accuracy", showOnly: true},
            {key: "null_text", name: "Null baseline (95% CI)", kind: "text", sortBy: "null_accuracy", showOnly: true},
            {key: "null_kind", name: "Baseline kind", kind: "text"},
            {key: "verdict", name: "Verdict", kind: "text", showOnly: true},
            {key: "accuracy", name: "accuracy", kind: "num", exportOnly: true},
            {key: "ci", name: "ci", kind: "range", exportOnly: true},
            {key: "null_accuracy", name: "null_accuracy", kind: "num", exportOnly: true},
            {key: "null_ci", name: "null_ci", kind: "range", exportOnly: true},
            {key: "answerable", name: "answerable", kind: "text", exportOnly: true},
          ]},
          rows: answerability,
        },
        errors: {
          spec: {id: "slices:errors:" + key, context, caption: "Error slices (Benjamini-Hochberg, " + fdrText(fdrq) + ")", file: `slices-errors-${file}`, columns: [
            ...groupCols,
            {key: "feature", name: "Feature", kind: "text"},
            {key: "slice_n", name: "Slice n", kind: "num", digits: 0},
            {key: "slice_errors", name: "Slice errors", kind: "num", digits: 0},
            {key: "slice_error_rate", name: "Slice error rate", kind: "num", digits: 3},
            {key: "rest_n", name: "Rest n", kind: "num", digits: 0},
            {key: "rest_errors", name: "Rest errors", kind: "num", digits: 0},
            {key: "rest_error_rate", name: "Rest error rate", kind: "num", digits: 3},
            {key: "odds_ratio", name: "Odds ratio", kind: "num", digits: 2},
            {key: "p_value", name: "p-value", kind: "p"},
            {key: "q_value", name: "q-value", kind: "p"},
            {key: "significant_text", name: "Significant", kind: "text", showOnly: true},
            {key: "significant", name: "significant", kind: "text", exportOnly: true},
          ]},
          rows: errors,
        },
      };
    }

    // The ranking's rows as served.
    function flagsTable(labels) {
      return {
        spec: {id: "slices:flags", caption: "Disagreement candidates", file: "label-audit-candidates", columns: [
          {key: "rank", name: "Rank", kind: "num", digits: 0},
          {key: "dataset", name: "Dataset", kind: "text"},
          {key: "item_id", name: "Item ID", kind: "text"},
          {key: "question_id", name: "Question ID", kind: "text"},
          {key: "label", name: "Given label", kind: "text"},
          {key: "predicted", name: "Model answer", kind: "text"},
          {key: "score", name: "Margin", kind: "num", digits: 4},
        ]},
        rows: labels && Array.isArray(labels.top_flags) ? labels.top_flags : [],
      };
    }

    // Every table the slices view shows for what it holds, by id: only the tables it draws, by the
    // renderer's own conditions (none of a report that failed, no ranking table where the card says
    // there is nothing to rank).
    function slicesTables(d) {
      const out = {};
      const add = t => { out[t.spec.id] = t; };
      if (d && d.list) {
        add(groupListTable(d.list, "slices"));
      } else {
        const s = (d && d.slices) || {};
        (s.groups || []).forEach((g, index) => Object.values(slicesGroupTables(g, s.min_n, d.fdrq, index)).forEach(add));
      }
      if (rankingDrawn(d && d.labels)) add(flagsTable(d.labels));
      return out;
    }

    // Whether the ranking's card draws its table: a labels report that names its distribution.
    function rankingDrawn(l) {
      return Boolean(l) && typeof l.distribution === "string";
    }

    // How many slices got each verdict, in the order the verdicts first appear.
    function answerabilitySummaryHtml(slices, minN) {
      const seen = [];
      slices.forEach(m => {
        const text = answerabilityVerdict(m, minN).text;
        const hit = seen.find(e => e.text === text);
        if (hit) hit.count += 1;
        else seen.push({text, count: 1, sample: m});
      });
      return seen.map(e => `${e.count} × ${answerabilityBadge(e.sample, minN)}`).join(" · ");
    }

    // `o.index` makes the DOM ids of the card unique within the view.
    function sliceCardHtml(g, o) {
      const slices = g.answerability || [], errors = g.error_slices || [];
      const tables = slicesGroupTables(g, o.minN, o.fdrq, o.index);
      const ids = {answerability: "slices-answerability-table-" + Number(o.index || 0), errors: "slices-errors-table-" + Number(o.index || 0)};
      const forest = chartFigure({
        legend: svgLegend([
          {name: "accuracy (95% Wilson CI)", cls: "ser-1", shape: "circle"},
          {name: "null baseline (95% Wilson CI)", cls: "ser-2", shape: "square"},
        ]),
        svg: slicesForestHtml(g, o.minN, ids.answerability),
        caption: "One lane per slice. The null baseline is what always answering the slice's most common label would score (majority; the Baseline kind column names it). " +
          "A slice is answerable when its accuracy interval lies wholly right of its null interval and it has enough items." +
          laneLimitNote(slices.length, "slices") + " Hover a mark for its numbers; the same values are in the Answerability by slice table.",
      });
      const dumbbell = errors.length ? chartFigure({
        legend: svgLegend([
          {name: "error rate inside the feature", cls: "ser-1", shape: "circle", noLine: true},
          {name: "error rate outside it", cls: "ser-2", shape: "square", noLine: true},
        ]),
        svg: slicesDumbbellHtml(g, o.fdrq, ids.errors),
        caption: "One lane per tested feature, significant ones first, then by q. Fisher's exact test, one-sided (more errors inside the feature than outside), " +
          "Benjamini-Hochberg over the features tested in this group; * marks a feature significant at " + fdrText(o.fdrq) + ". " + testedRuleText() +
          laneLimitNote(errors.length, "features") + " The same values are in the Error slices table.",
      }) : `<div class="sub">No feature was tested in this group. ${esc(testedRuleText())}</div>`;
      return `
        <div class="card">
          <h3>Group: <span class="badge badge-info badge-id">${esc(g.question_id)}</span> ·
            <span class="badge badge-info badge-id">${esc(g.model_served)}</span> ·
            <span class="badge badge-none badge-id">${esc(g.primitive)}</span> (n=${g.n})
          </h3>
          ${groupLinksHtml(g, "slices")}
          <div class="sub">Predictions from ${esc(o.dist || 'unknown')} probabilities. Answerable: n ≥ ${Number(o.minN)} and the accuracy CI's lower end above the null CI's upper end.</div>
          <div class="sub" style="margin:6px 0 12px">${slices.length} ${slices.length === 1 ? "slice" : "slices"}: ${answerabilitySummaryHtml(slices, o.minN)}</div>
          <div class="grid-2">
            <div>${forest}</div>
            <div>${dumbbell}</div>
          </div>
          <div class="panel-block scroll-table">${tableHtml({...tables.answerability.spec, domId: ids.answerability, allRows: true}, tables.answerability.rows, o.tstate)}</div>
          <div class="panel-block scroll-table">${tableHtml({...tables.errors.spec, domId: ids.errors, allRows: true}, tables.errors.rows, o.tstate)}</div>
        </div>`;
    }

    // The ranking's card. A response without `distribution` ranked nothing (no records).
    function labelAuditCardHtml(d, tstate) {
      const l = d.labels || {};
      const head = `<h3>Blind Label Audit: disagreement candidates (safe-v1: ids only, no state text)</h3>`;
      if (!rankingDrawn(l)) {
        return `<div class="card">${head}<div class="sub">The workspace has no records to rank.</div></div>`;
      }
      const t = flagsTable(l);
      const sk = l.skipped || {};
      let from = `Margins from ${esc(l.distribution)} probabilities.`;
      if (l.distribution === "calibrated") from = "Margins from calibrated probabilities (the fit file's fits).";
      if (l.distribution === "raw") from = "Margins from raw probabilities (no fit file was read).";
      const topk = typeof d.topk === "number" ? "top_k " + d.topk : "the server's default top_k";
      const left = d.grouped
        ? `Left out: ${fmtNum(sk.unlabeled, 0)} unlabeled. Records without a response have no served model, so they belong to no group and are not counted here.`
        : `Left out: ${fmtNum(sk.no_response, 0)} without a response, ${fmtNum(sk.unlabeled, 0)} unlabeled. Every group's records are ranked together, as <code>s1 labelaudit rank</code> without <code>--question</code>; choose a group to rank one.`;
      return `
        <div class="card">
          ${head}
          <div class="sub">${from} Showing ${t.rows.length} of ${fmtNum(l.n_total_candidates, 0)} labeled, answered records (${topk}). ${left}</div>
          <div class="panel-block scroll-table">
            ${tableHtml(t.spec, t.rows, tstate)}
            <div class="calib-note">Order: the given labels take turns, each label's records by margin, highest first, so rank is not margin order. Margin = p(model's answer) − p(given label) under those probabilities, never below 0, and 0 when the answer is the label.</div>
          </div>
        </div>`;
    }

    function renderSlices(d, opts) {
      const tstate = (opts && opts.tstate) || {};
      let slicePart;
      if (d.list) {
        const t = groupListTable(d.list, "slices");
        slicePart = `
          <div class="card">
            <h3>${d.list.length} labeled groups</h3>
            <div class="sub">More than ${slicesListLimit()} groups: each group renders two charts and two tables, so none is loaded until you choose one, here or in the group filter. The FDR setting applies once a group is chosen.</div>
            <div class="panel-block scroll-table">${tableHtml(t.spec, t.rows, tstate)}</div>
          </div>`;
      } else if (d.slicesError) {
        slicePart = errorHtml(d.slicesError, "Answerability and error slices");
      } else {
        const s = d.slices || {};
        const groups = s.groups || [];
        const cards = groups.map((g, index) => sliceCardHtml(g, {minN: s.min_n, dist: s.distribution, fdrq: d.fdrq, tstate, index})).join("");
        slicePart = groups.length ? cards : '<div class="card">No labeled groups found in workspace.</div>';
      }
      // Each report or its own error card: neither reads the other's files.
      const labelPart = d.labelsError ? errorHtml(d.labelsError, "Blind Label Audit") : labelAuditCardHtml(d, tstate);
      return slicePart + labelPart;
    }

