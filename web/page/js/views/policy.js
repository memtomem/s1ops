    // --- policy simulator -------------------------------------------------------------------------
    // Pure builders over one /api/simulate-policy response; loadPolicy places them. The page decides
    // nothing the server decided: the tuned point, the frontier and the recommended band are the
    // ones the response names.

    // A price per call as JavaScript prints it (0.00004, never 0.0000); "N/A" when not a number.
    function fmtPrice(v) {
      return typeof v === "number" && Number.isFinite(v) ? "$" + String(v) : "N/A";
    }

    // An amount in dollars to `digits` places (4 by default); "N/A" when not a number.
    function fmtUsd(v, digits) {
      return typeof v === "number" && Number.isFinite(v) ? "$" + v.toFixed(digits === undefined ? 4 : digits) : "N/A";
    }

    // The decimal places that tell these ticks apart: 0 for a step of 1 or more, 1 for 0.2, 2 for
    // 0.05 (at most 20; past 4, tickLabel writes the tick in scientific notation).
    function tickDigits(ticks) {
      const step = ticks.length > 1 ? ticks[1] - ticks[0] : NaN;
      if (!(step > 0) || !Number.isFinite(step)) return 2;
      return Math.min(20, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)));
    }

    // The largest finite value of the named fields over the rows; 0 when there is none.
    function peakOf(rows, keys) {
      return rows.reduce((m, r) => keys.reduce((mm, k) => (typeof r[k] === "number" && Number.isFinite(r[k]) && r[k] > mm ? r[k] : mm), m), 0);
    }

    // A curve longer than this offers the pointer evenly spaced points; shorter ones, every point.
    function curveHoverLimit() {
      return 400;
    }

    // A curve of at most this many points draws a marker at each.
    function curveDotLimit() {
      return 40;
    }

    // What every exported row of the simulator carries: the group and the distribution simulated.
    function policyIdent(d) {
      const g = (d && d.group) || {};
      return {question_id: g.question_id, model_served: g.model_served, primitive: g.primitive, distribution: d ? d.distribution : undefined};
    }

    // The curve's points as rows, and the index of the one the server tuned (-1 when it tuned
    // none): the point whose threshold is the served one, never one the page judges feasible.
    function policyCurve(d) {
      const t = d.tuned_threshold ? d.tuned_threshold.threshold : null;
      const ident = policyIdent(d);
      const points = Array.isArray(d.threshold_curve) ? d.threshold_curve : [];
      const tuned = typeof t === "number" ? points.findIndex(p => p.threshold === t) : -1;
      return {tuned, rows: points.map((p, i) => ({...ident, ...p, tuned: i === tuned ? "tuned" : ""}))};
    }

    function sameBand(a, b) {
      return Boolean(a && b) && a.lo === b.lo && a.hi === b.hi;
    }

    // Every band the Pareto chart draws, one row per distinct (lo, hi): the swept bands, and the
    // active band first when the sweep's grid does not hold it. `role` names every role a band
    // has; the frontier and the recommended band are the response's, matched by their ends.
    function policyBands(d) {
      const display = d.display || {};
      const swept = Array.isArray(display.swept_bands) ? display.swept_bands : [];
      const frontier = Array.isArray(d.pareto_frontier) ? d.pareto_frontier : [];
      const active = d.band_supported ? d.active_band : null;
      const recommended = d.recommended_band_under_35pct_esc || null;
      const all = active && !swept.some(s => sameBand(s, active)) ? [active, ...swept] : swept;
      const ident = policyIdent(d);
      return all.map(s => {
        const is = {active: sameBand(s, active), recommended: sameBand(s, recommended), frontier: frontier.some(f => sameBand(f, s))};
        return {...ident, ...s, ...is, role: ["active", "recommended", "frontier"].filter(k => is[k]).join(", ")};
      });
    }

    // The simulator's tables for one response: the curve, and for a noul group the bands. Their
    // ids hold the group key, so a sort or filter survives every slider move.
    function policyTables(d) {
      const g = (d && d.group) || {};
      const key = JSON.stringify([g.question_id, g.model_served, g.primitive]);
      const file = fileSafe([g.question_id, g.model_served, g.primitive].join("-"));
      const groupCols = [
        {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
        {key: "model_served", name: "model_served", kind: "text", exportOnly: true},
        {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
        {key: "distribution", name: "distribution", kind: "text", exportOnly: true},
      ];
      const out = {
        curve: {
          spec: {id: "policy:curve:" + key, domId: "policy-curve-table", allRows: true, caption: "Threshold operating curve", file: `policy-curve-${file}`, columns: [
            ...groupCols,
            {key: "threshold", name: "Threshold", kind: "num", digits: 4},
            {key: "tuned", name: "Tuned", kind: "text"},
            {key: "accepted", name: "Accepted", kind: "num", digits: 0},
            {key: "coverage", name: "Coverage", kind: "num", digits: 4},
            {key: "errors", name: "Errors", kind: "num", digits: 0},
            {key: "error_rate", name: "Error rate", kind: "num", digits: 4},
            {key: "cp_upper_95", name: "CP upper 95%", kind: "num", digits: 4},
            {key: "cost_per_1k_usd", name: "Cost / 1k ($)", kind: "num", digits: 4},
            {key: "s1_per_1k_usd", name: "System 1 / 1k ($)", kind: "num", digits: 4},
            {key: "delegate_per_1k_usd", name: "System 2 / 1k ($)", kind: "num", digits: 4},
            {key: "error_per_1k_usd", name: "Errors / 1k ($)", kind: "num", digits: 4},
          ]},
          rows: policyCurve(d).rows,
        },
      };
      if (d && d.band_supported) {
        out.bands = {
          spec: {id: "policy:bands:" + key, domId: "policy-bands-table", allRows: true, caption: "Bands: the 0.10 sweep and the active band", file: `policy-bands-${file}`, columns: [
            ...groupCols,
            {key: "band", name: "Band [lo, hi)", kind: "text"},
            {key: "lo", name: "lo", kind: "num", digits: 2, exportOnly: true},
            {key: "hi", name: "hi", kind: "num", digits: 2, exportOnly: true},
            {key: "role", name: "Role", kind: "text"},
            {key: "n", name: "n", kind: "num", digits: 0, exportOnly: true},
            {key: "escalated", name: "Escalated", kind: "num", digits: 0, exportOnly: true},
            {key: "escalation_rate", name: "Escalation rate", kind: "num", digits: 3},
            {key: "tp", name: "TP", kind: "num", digits: 0},
            {key: "fp", name: "FP", kind: "num", digits: 0},
            {key: "fn", name: "FN", kind: "num", digits: 0},
            {key: "tn", name: "TN", kind: "num", digits: 0},
            {key: "precision", name: "Precision", kind: "num", digits: 3},
            {key: "recall", name: "Recall", kind: "num", digits: 3},
            {key: "f1", name: "F1", kind: "num", digits: 3},
            {key: "accuracy", name: "Accuracy", kind: "num", digits: 3},
            {key: "cost_usd", name: "Batch cost ($)", kind: "num", digits: 4},
          ]},
          rows: policyBands(d),
        };
      }
      return out;
    }

    function curveTip(p) {
      return `threshold ${fmtNum(p.threshold, 4)}${p.tuned ? " (tuned)" : ""}\n` +
        `accepted ${fmtNum(p.accepted, 0)}, coverage ${fmtNum(p.coverage, 4)}\n` +
        `errors ${fmtNum(p.errors, 0)}, error rate ${fmtNum(p.error_rate, 4)}, CP upper 95% ${fmtNum(p.cp_upper_95, 4)}\n` +
        `per 1,000: ${fmtUsd(p.cost_per_1k_usd)} = System 1 ${fmtUsd(p.s1_per_1k_usd)} + System 2 ${fmtUsd(p.delegate_per_1k_usd)} + errors ${fmtUsd(p.error_per_1k_usd)}`;
    }

    // What the two curve charts share: the plot box and the x scale over coverage. The left margin
    // holds a seven-character tick label ("1.5e-10") and the axis name beside it.
    function curveFrame() {
      const W = 460, ml = 70, mr = 20, mt = 14, ph = 220;
      return {W, H: mt + ph + 40, left: ml, right: W - mr, top: mt, bottom: mt + ph, x: scaleLinear(0, 1, ml, W - mr), xTicks: niceTicks(0, 1, 5)};
    }

    // On either curve chart: the tuned point (a reference line at its coverage and a mark on the
    // line of `key`), and the hover layer.
    function curveMarks(curve, f, y, key) {
      const tuned = curve.tuned >= 0 ? curve.rows[curve.tuned] : null;
      let body = "";
      if (tuned) {
        const tx = f.x(finite(tuned.coverage));
        if (Number.isFinite(tx)) body += `<line class="ref" x1="${px(tx)}" y1="${px(f.top)}" x2="${px(tx)}" y2="${px(f.bottom)}" />`;
        body += svgDots([{x: tx, y: y(finite(tuned[key]))}], "mark", "diamond");
      }
      const hover = thinned(curve.rows, curveHoverLimit(), curve.tuned);
      return body + svgHoverPlot(hover.map(p => ({x: f.x(finite(p.coverage)), tip: curveTip(p)})), f);
    }

    // Error rate among accepted records against coverage, shaded up to the Clopper-Pearson bound,
    // with the budget the server tuned for as a reference line.
    function thresholdCurveChartHtml(d, curve, details) {
      const f = curveFrame();
      const rows = curve.rows;
      const budget = finite(d.tuned_threshold ? d.tuned_threshold.error_budget : NaN);
      const peak = Math.max(peakOf(rows, ["error_rate", "cp_upper_95"]), Number.isFinite(budget) ? budget : 0);
      const yTop = peak > 0 ? niceMax(peak, 5) : 1;
      const y = scaleLinear(0, yTop, f.bottom, f.top);
      const yTicks = niceTicks(0, yTop, 5);
      let body = svgAxes({x: f.x, y, xTicks: f.xTicks, yTicks, left: f.left, right: f.right, top: f.top, bottom: f.bottom,
        digits: tickDigits(f.xTicks), yDigits: tickDigits(yTicks), nameGap: 46, xName: "coverage (share of the group's records accepted)", yName: "error rate among accepted"});
      body += svgBand(rows.map(p => ({x: f.x(finite(p.coverage)), y0: y(finite(p.error_rate)), y1: y(finite(p.cp_upper_95))})), "ser-1");
      if (Number.isFinite(budget)) body += `<line class="ref" x1="${px(f.left)}" y1="${px(y(budget))}" x2="${px(f.right)}" y2="${px(y(budget))}" />`;
      const pts = rows.map(p => ({x: f.x(finite(p.coverage)), y: y(finite(p.error_rate))}));
      body += svgLine(pts, "ser-1", false);
      if (rows.length <= curveDotLimit()) body += svgDots(pts, "ser-1", "circle");
      body += curveMarks(curve, f, y, "error_rate");
      const g = d.group || {};
      return svgFrame({w: f.W, h: f.H, details, title: "Threshold operating curve of " + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: `Error rate among accepted records against coverage over ${rows.length} thresholds, shaded up to the Clopper-Pearson 95% upper bound, with the error budget ${fmtNum(budget, 2)}${curve.tuned >= 0 ? " and the tuned threshold" : ""}.`}, body);
    }

    // Cost per 1,000 decisions against coverage: the total and its two parts that vary.
    function costCurveChartHtml(d, curve, details) {
      const f = curveFrame();
      const rows = curve.rows;
      const peak = peakOf(rows, ["cost_per_1k_usd"]);
      const yTop = peak > 0 ? niceMax(peak, 5) : 1;
      const y = scaleLinear(0, yTop, f.bottom, f.top);
      const pts = key => rows.map(p => ({x: f.x(finite(p.coverage)), y: y(finite(p[key]))}));
      const yTicks = niceTicks(0, yTop, 5);
      let body = svgAxes({x: f.x, y, xTicks: f.xTicks, yTicks, left: f.left, right: f.right, top: f.top, bottom: f.bottom,
        digits: tickDigits(f.xTicks), yDigits: tickDigits(yTicks), nameGap: 50, xName: "coverage (share of the group's records accepted)", yName: "USD per 1,000 decisions"});
      body += svgLine(pts("delegate_per_1k_usd"), "ser-2", true);
      body += svgLine(pts("error_per_1k_usd"), "ser-3 dotted", false);
      body += svgLine(pts("cost_per_1k_usd"), "ser-1", false);
      if (rows.length <= curveDotLimit()) body += svgDots(pts("cost_per_1k_usd"), "ser-1", "circle");
      body += curveMarks(curve, f, y, "cost_per_1k_usd");
      const g = d.group || {};
      return svgFrame({w: f.W, h: f.H, details, title: "Cost per 1,000 decisions of " + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: `Total cost per 1,000 decisions against coverage over ${rows.length} thresholds, with its System 2 delegation part and its expected error part.`}, body);
    }

    // One band as a tooltip line. Plain concatenation: the builder that takes it escapes it.
    function bandTip(b) {
      return String(b.band ?? "") + (b.role ? " (" + b.role + ")" : "") + ": F1 " + fmtNum(b.f1, 3) + ", accuracy " + fmtNum(b.accuracy, 3) +
        ", escalated " + fmtRate(b.escalation_rate) + ", cost " + fmtUsd(b.cost_usd);
    }

    // Items grouped by where they are drawn ({x, y, items}), in first-seen order: items at one
    // pixel position are one hover target naming each, so none hides under another.
    function pointSpots(items, at) {
      const spots = [];
      const index = new Map();
      items.forEach(item => {
        const p = at(item);
        if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return;
        const key = px(p.x) + "," + px(p.y);
        if (!index.has(key)) {
          index.set(key, spots.length);
          spots.push({x: p.x, y: p.y, items: []});
        }
        spots[index.get(key)].items.push(item);
      });
      return spots;
    }

    // The bands grouped by where they are drawn ({x, y, bands}).
    function bandSpots(bands, at) {
      return pointSpots(bands, at).map(s => ({x: s.x, y: s.y, bands: s.items}));
    }

    // F1 against batch cost for every band of `bands` (policyBands): the swept bands as context,
    // the response's frontier as a line, the active and the recommended band each in a shape of
    // its own (a band that is both is drawn as the active one; its tooltip and row name both).
    function paretoChartHtml(d, bands, details) {
      const W = 460, ml = 52, mr = 24, mt = 14, ph = 240;
      const peak = peakOf(bands, ["cost_usd"]);
      const xTop = peak > 0 ? niceMax(peak, 5) : 1;
      const x = scaleLinear(0, xTop, ml, W - mr), y = scaleLinear(0, 1, mt + ph, mt);
      const at = b => ({x: x(finite(b.cost_usd)), y: y(finite(b.f1))});
      const xTicks = niceTicks(0, xTop, 5);
      let body = svgAxes({x, y, xTicks, yTicks: niceTicks(0, 1, 5), left: ml, right: W - mr, top: mt, bottom: mt + ph,
        digits: tickDigits(xTicks), yDigits: 1, xName: "batch cost (USD)", yName: "F1"});
      const frontier = bands.filter(b => b.frontier).sort((a, b) => finite(a.cost_usd) - finite(b.cost_usd));
      body += svgDots(bands.filter(b => !b.frontier && !b.active && !b.recommended).map(at), "ctx", "small");
      body += svgLine(frontier.map(at), "ser-1", false);
      body += svgDots(frontier.filter(b => !b.active && !b.recommended).map(at), "ser-1", "circle");
      body += svgDots(bands.filter(b => b.recommended && !b.active).map(at), "ser-3", "diamond");
      body += svgDots(bands.filter(b => b.active).map(at), "ser-2", "square");
      body += svgHits(bandSpots(bands, at).map(s => ({x: s.x, y: s.y,
        tip: s.bands.slice(0, 8).map(bandTip).join("\n") + (s.bands.length > 8 ? `\n+${s.bands.length - 8} more at this point (all are in the table)` : "")})));
      const g = d.group || {};
      return svgFrame({w: W, h: mt + ph + 40, details, title: "Bands of " + [g.question_id, g.model_served].join(" · ") + " by cost and F1",
        desc: `F1 against batch cost for ${bands.length} escalation bands: the 0.10 sweep, its Pareto frontier, the active band and the recommended band.`}, body);
    }

    // The threshold curve's two charts and its table: every primitive has them.
    function policyCurveHtml(d, tables, tstate) {
      const curve = policyCurve(d);
      if (!curve.rows.length) {
        return `
            <h3 class="section-head">Threshold Operating Curve</h3>
            <div class="sub">No curve: no record of this group can be accepted at any threshold (every one is a tie at the top, which an error-budget policy escalates).</div>`;
      }
      const costs = (d.display && d.display.costs) || {};
      const dom = tables.curve.spec.domId;
      const tuned = curve.tuned >= 0 ? curve.rows[curve.tuned] : null;
      const mark = tuned ? [{name: "tuned threshold", cls: "mark", shape: "diamond", noLine: true}] : [];
      const tunedNote = tuned
        ? `The marked point is the threshold the server tuned (${fmtNum(tuned.threshold, 4)}): the last point whose error rate is within the error budget, as s1 policy tune selects it.`
        : "No point is marked: no threshold meets the error budget.";
      const hoverNote = curve.rows.length > curveHoverLimit()
        ? ` Hover reads ${curveHoverLimit()} evenly spaced points and the tuned one; the table below holds all ${curve.rows.length}.`
        : " Hover a point for its numbers; the same values are in the table below.";
      const errLegend = svgLegend([
        {name: "error rate among accepted", cls: "ser-1"},
        {name: "up to its Clopper-Pearson 95% upper bound", cls: "ser-1", shape: "area", noLine: true},
        {name: `error budget (${fmtNum(d.tuned_threshold ? d.tuned_threshold.error_budget : NaN, 2)})`, cls: "ref"},
        ...mark,
      ]);
      const costLegend = svgLegend([
        {name: "total", cls: "ser-1"},
        {name: "System 2 delegation", cls: "ser-2", dashed: true},
        {name: "expected error cost", cls: "ser-3", dotted: true},
        ...mark,
      ]);
      const costNote = `Per 1,000 decisions at each threshold: System 1 on every record (${fmtPrice(costs.cost_s1)} a call, the same at every threshold and not drawn), ` +
        `System 2 on every record not accepted (${fmtPrice(costs.cost_sys2)} a call), and ${fmtPrice(costs.c_error)} per wrong answer, ` +
        `counting the accepted errors and System 2's own at an assumed accuracy of ${fmtNum(costs.delegate_accuracy, 2)}.`;
      return `
            <h3 class="section-head">Threshold Operating Curve</h3>
            <div class="grid-2 policy-charts">
              <div>${chartFigure({legend: errLegend, svg: thresholdCurveChartHtml(d, curve, dom), caption: `One point per distinct confidence, most confident first. ${tunedNote}${hoverNote}`})}</div>
              <div>${chartFigure({legend: costLegend, svg: costCurveChartHtml(d, curve, dom), caption: costNote})}</div>
            </div>
            <div class="panel-block scroll-table">${tableHtml(tables.curve.spec, tables.curve.rows, tstate)}</div>`;
    }

    // What only a noul group has: the active band's confusion table and cost parts, the
    // recommended band, and the sweep as a chart and a table.
    function policyBandHtml(d, tables, tstate) {
      const band = d.active_band || {};
      const costs = (d.display && d.display.costs) || {};
      const rec = d.recommended_band_under_35pct_esc || null;
      const rows = tables.bands.rows;
      const count = v => esc(fmtNum(v, 0));
      const s1 = finite(band.n) * finite(costs.cost_s1), s2 = finite(band.escalated) * finite(costs.cost_sys2);
      const legend = svgLegend([
        {name: "swept band (0.10 grid)", cls: "ctx", shape: "small", noLine: true},
        {name: "Pareto frontier", cls: "ser-1", shape: "circle"},
        {name: "active band", cls: "ser-2", shape: "square", noLine: true},
        ...(rec ? [{name: "recommended band", cls: "ser-3", shape: "diamond", noLine: true}] : []),
      ]);
      const bounds = bandSliderBounds();
      const recLo = rec ? finite(rec.lo) : NaN, recHi = rec ? finite(rec.hi) : NaN;
      const recAction = !rec ? ""
        : sameBand(rec, band) ? `<span class="badge badge-ok">Active in simulator</span>`
        : (recLo >= bounds.loMin && recLo <= bounds.loMax && recHi >= bounds.hiMin && recHi <= bounds.hiMax && recLo <= recHi)
          ? `<button type="button" class="tool" data-act="policy-apply-band" data-lo="${Number(recLo)}" data-hi="${Number(recHi)}">Apply recommended band</button>`
          : "";
      const recHtml = rec
        ? `<div class="kpi">${esc(rec.band)}</div>
                <div class="sub">F1 ${esc(fmtNum(rec.f1, 3))} · accuracy ${esc(fmtNum(rec.accuracy, 3))} · escalated ${esc(fmtRate(rec.escalation_rate))} · cost ${esc(fmtUsd(rec.cost_usd))}</div>
                ${recAction}`
        : `<div class="sub">No band of the 0.10 grid escalates 35% or less.</div>`;
      return `
          <div class="grid-2 policy-charts">
            <div>
              <h3>Confusion of the Active Band</h3>
              <table class="facts">
                <thead><tr><td></td><th scope="col">Answered true</th><th scope="col">Answered false</th></tr></thead>
                <tbody>
                  <tr><th scope="row">Label true</th><td class="mono num">${count(band.tp)}</td><td class="mono num">${count(band.fn)}</td></tr>
                  <tr><th scope="row">Label false</th><td class="mono num">${count(band.fp)}</td><td class="mono num">${count(band.tn)}</td></tr>
                </tbody>
              </table>
              <div class="sub">Precision ${esc(fmtNum(band.precision, 3))} · recall ${esc(fmtNum(band.recall, 3))} · unresolved ${count(band.unresolved)}. An escalated record counts as answered with its label (the simulation takes System 2 to be right), so every error here is a System 1 auto-answer.</div>
            </div>
            <div>
              <h3>Cost of the Active Band</h3>
              <table class="facts">
                <tbody>
                  <tr><th scope="row">System 1</th><td class="mono num">${count(band.n)} × ${esc(fmtPrice(costs.cost_s1))}</td><td class="mono num">${esc(fmtUsd(s1))}</td></tr>
                  <tr><th scope="row">System 2</th><td class="mono num">${count(band.escalated)} × ${esc(fmtPrice(costs.cost_sys2))}</td><td class="mono num">${esc(fmtUsd(s2))}</td></tr>
                  <tr><th scope="row">Total (as served)</th><td></td><td class="mono num">${esc(fmtUsd(band.cost_usd))}</td></tr>
                </tbody>
              </table>
              <div class="sub">Every record is answered by System 1; the escalated ones by System 2 as well. No error cost is counted here (the threshold curve's cost below counts one).</div>
            </div>
          </div>
          <h3 class="section-head">Pareto Frontier (Cost vs F1)</h3>
          <div class="grid-2 policy-charts">
            <div>${chartFigure({legend, svg: paretoChartHtml(d, rows, tables.bands.spec.domId),
              caption: "Every band of the 0.10 sweep, and the active band. The frontier: each band whose F1 no band of the sweep costing the same or less reaches. Hover a mark for its bands; the same values are in the Bands table below."})}</div>
            <div class="policy-rec">
              <div class="sub">Recommended band: the best F1 on the 0.10 grid with at most 35% escalated</div>
              ${recHtml}
            </div>
          </div>
          <div class="panel-block scroll-table">${tableHtml(tables.bands.spec, tables.bands.rows, tstate)}</div>`;
    }

    // A served difference with its sign; "N/A" when either side is not a number.
    function fmtChange(a, b, digits) {
      const v = finite(a) - finite(b);
      return Number.isFinite(v) ? (v > 0 ? "+" : v < 0 ? "\u2212" : "\u00b1") + Math.abs(v).toFixed(digits) : "N/A";
    }

    // Whether the band sliders can show this band: inside their ranges and on their 0.05 step.
    function bandOnSliders(lo, hi) {
      const b = bandSliderBounds();
      return typeof lo === "number" && typeof hi === "number" && lo <= hi &&
        lo >= b.loMin && lo <= b.loMax && hi >= b.hiMin && hi <= b.hiMax && bandStep(lo) === lo && bandStep(hi) === hi;
    }

    // The policy the workbench's policy file holds for the simulated group, beside the simulation
    // (`current_policy`). The page words the served facts: whether the policy routes the simulated
    // distribution is the server's `same_distribution`, and the band's numbers are its `band`, counted
    // as the active band is; the only arithmetic here is the change between the two served rows.
    function currentPolicyHtml(d) {
      const cp = d.current_policy;
      const head = `<h3 class="section-head">Current Policy</h3>`;
      if (!cp || typeof cp !== "object") {
        return `${head}<div class="sub">No policy file was read, so there is no current policy to compare with.</div>`;
      }
      const p = cp.policy;
      if (!p || typeof p !== "object") {
        return `${head}<div class="sub">${esc(cp.file)} has no policy for this group.</div>`;
      }
      const fitOf = sha => (sha ? ` (fit ${esc(sha)})` : "");
      const facts = `<div class="sub">${esc(cp.file)}: mode ${esc(p.mode)}, policy_sha256 <code>${esc(p.policy_sha256)}</code>, tuned on ${p.calibrated ? "calibrated" : "raw"} probabilities${p.calibrated ? fitOf(p.fit_sha256) : ""}.</div>`;
      if (cp.same_distribution !== true) {
        return `${head}${facts}
            <div><span class="badge badge-warn">Not compared</span> This simulation is on ${esc(d.distribution || "unknown")} probabilities${d.distribution === "calibrated" ? fitOf(cp.group_fit_sha256) : ""}, which the policy does not route, so its numbers are not set beside the simulator's.</div>`;
      }
      if (p.mode !== "escalation_band") {
        const t = d.tuned_threshold || {};
        return `${head}${facts}
            <table class="facts">
              <thead><tr><td></td><th scope="col">Current policy</th><th scope="col">Simulator</th></tr></thead>
              <tbody>
                <tr><th scope="row">Threshold</th><td class="mono num">${esc(fmtNum(p.threshold, 4))}</td><td class="mono num">${esc(fmtNum(t.threshold, 4))}</td></tr>
                <tr><th scope="row">Error budget</th><td class="mono num">${esc(fmtNum(p.error_budget, 2))}</td><td class="mono num">${esc(fmtNum(t.error_budget, 2))}</td></tr>
              </tbody>
            </table>
            <div class="sub">The policy routes by its threshold (mode error_budget); the simulator's is the one tuned for the budget set above.</div>`;
      }
      const cutoff = typeof p.band_lo === "number" && p.band_lo === p.band_hi;
      const what = cutoff
        ? `One cutoff at ${esc(fmtNum(p.band_lo, 4))} (as <code>--max-false-pass</code> writes it): it passes p &ge; ${esc(fmtNum(p.band_lo, 4))} and escalates nothing.`
        : `Band [${esc(fmtNum(p.band_lo, 4))}, ${esc(fmtNum(p.band_hi, 4))}): escalates p in it.`;
      const sliders = bandOnSliders(p.band_lo, p.band_hi)
        ? `<button type="button" class="tool" data-act="policy-apply-band" data-lo="${Number(p.band_lo)}" data-hi="${Number(p.band_hi)}">Set the sliders to the current band</button>`
        : `<div class="sub">The sliders cannot show this band: they cover lo 0.05 to 0.90 and hi 0.10 to 0.95 in steps of 0.05.</div>`;
      const cur = cp.band, act = d.active_band;
      if (!cur || typeof cur !== "object" || !act || typeof act !== "object") {
        return `${head}${facts}<div class="sub">${what}</div><div class="sub">No band result to compare.</div>${sliders}`;
      }
      const row = (name, key, digits, fmt) => `<tr><th scope="row">${name}</th><td class="mono num">${esc(fmt(cur[key]))}</td><td class="mono num">${esc(fmt(act[key]))}</td><td class="mono num">${esc(fmtChange(act[key], cur[key], digits))}</td></tr>`;
      const num = digits => v => fmtNum(v, digits);
      return `${head}${facts}
            <div class="sub">${what}</div>
            <table class="facts">
              <thead><tr><td></td><th scope="col">Current policy</th><th scope="col">Active band</th><th scope="col">Change</th></tr></thead>
              <tbody>
                <tr><th scope="row">Band [lo, hi)</th><td class="mono">${esc(cur.band)}</td><td class="mono">${esc(act.band)}</td><td></td></tr>
                ${row("Escalation rate", "escalation_rate", 3, num(3))}
                ${row("Escalated", "escalated", 0, num(0))}
                ${row("Accuracy", "accuracy", 3, num(3))}
                ${row("F1", "f1", 3, num(3))}
                ${row("Batch cost ($)", "cost_usd", 4, num(4))}
              </tbody>
            </table>
            <div class="sub">Both bands counted on this group's records at the costs set above; the change is the active band's value less the current policy's.</div>
            ${sliders}`;
    }

    // The served `s1 policy tune` command that writes this simulation's policy, with a button that
    // copies the command as shown. The page builds no part of it: the server quotes every value.
    function tuneCommandHtml(d) {
      const cmd = d.display && typeof d.display.tune_command === "string" ? d.display.tune_command : "";
      if (!cmd) return "";
      const what = d.band_supported ? "the active band" : "the error-budget threshold";
      return `
            <h3 class="section-head">Reproduce with the CLI</h3>
            <div class="sub">The command that writes ${what} of this simulation as a policy, from ${esc(d.distribution || "unknown")} probabilities at the costs and budget set above. It runs in a POSIX shell from the workspace and writes its own file there, not policy.json.</div>
            <pre class="cmd"><code id="policy-command">${esc(cmd)}</code></pre>
            <button type="button" class="tool" data-act="policy-copy-command">Copy command</button>
            <span id="policy-command-status" class="sub" role="status"></span>`;
    }

    // Copies the command on screen (the text of #policy-command, so it is what the viewer reads);
    // where the clipboard is refused, selects it instead.
    function copyPolicyCommand() {
      const code = document.getElementById("policy-command");
      const status = document.getElementById("policy-command-status");
      if (!code || !status) return Promise.resolve(false);
      const cmd = code.textContent;
      const fallback = () => {
        const range = document.createRange();
        range.selectNodeContents(code);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        status.textContent = "Could not copy: the command is selected instead.";
        return false;
      };
      if (!(navigator.clipboard && navigator.clipboard.writeText)) return Promise.resolve(fallback());
      return navigator.clipboard.writeText(cmd).then(() => {
        status.textContent = "Copied.";
        return true;
      }, fallback);
    }

    // Each simulator request takes a number; a response (or error) for an older request is
    // dropped, so a slow answer for the previous group never overwrites the current one.
    let policySeq = 0;

    async function loadPolicy(ctx = {}) {
      const seq = ++policySeq;
      // What is kept belongs to the request on screen: none while another is on its way.
      if (!ctx.inPlace) {
        delete viewData.policy;
      }
      const low = parseFloat(document.getElementById("inp-tau-low").value);
      const high = parseFloat(document.getElementById("inp-tau-high").value);
      const costS1 = parseFloat(document.getElementById("inp-cost-s1").value);
      const costS2 = parseFloat(document.getElementById("inp-cost-s2").value);
      const budget = parseFloat(document.getElementById("inp-err-budget").value);
      setBandLabels(low, high);

      const params = new URLSearchParams({tau_low: low, tau_high: high, cost_s1: costS1, cost_sys2: costS2, error_budget: budget});
      // Auto sends no use_calib: the server picks, and the response says which it used.
      const dist = document.getElementById("inp-dist").value;
      if (dist) params.set("use_calib", dist);
      const picked = GROUPS[parseInt(document.getElementById("inp-group").value, 10)];
      if (picked) {
        params.set("question_id", picked.question_id);
        params.set("model_served", picked.model_served);
        params.set("primitive", picked.primitive);
      }
      let d;
      try {
        d = await fetchJson(`/api/simulate-policy?${params}`, ctx.signal);
      } catch (err) {
        if (seq !== policySeq) return;
        throw err;
      }
      if (seq !== policySeq) return;
      const t = d.tuned_threshold;
      const distLine = `<div class="sub">On ${esc(d.distribution || 'unknown')} probabilities</div>`;
      // The simulator's threshold is the one `s1 policy tune` writes for the same group, budget and
      // distribution (by empirical error rate; the simulator has no --use-cp-upper). A noul policy
      // routes by it only under --noul-routing threshold; the default band is not bounded by it.
      const tuneFlags = (d.band_supported ? " --noul-routing threshold" : "") + (d.distribution === "calibrated" ? " --use-calib" : "");
      const thresholdNote = `The cutoff <code>s1 policy tune${tuneFlags}</code> writes for this group and budget (empirical error rate)${d.band_supported ? "; it does not bound the escalation band" : ""}.`;
      const thresholdHtml = `
            <div>
              <div class="sub">Error-Budget Threshold (budget ≤ ${(budget*100).toFixed(0)}%)</div>
              <div class="kpi">${t.threshold !== null ? 'τ = ' + t.threshold.toFixed(3) : 'Delegate All'}</div>
              <span class="badge ${t.threshold !== null ? 'badge-ok' : 'badge-warn'}">
                ${t.threshold !== null ? 'Feasible' : 'No threshold meets error budget'}
              </span>
              <div class="sub">${thresholdNote}</div>
            </div>`;
      const tables = policyTables(d);
      const curveHtml = policyCurveHtml(d, tables, TSTATE);
      const b = d.band_supported ? d.active_band : null;
      // The band sliders only mean something for a noul group.
      document.querySelectorAll(".band-control").forEach(el => { el.style.display = d.band_supported ? "" : "none"; });
      if (!b) {
        // Choice and score policies are error_budget only: show the threshold and its operating curve.
        document.getElementById("policy-container").innerHTML = `
          <div class="card">
            <h3>Error-Budget Threshold on ${esc(d.group.question_id)} (${esc(d.group.model_served)}, ${esc(d.group.primitive)})</h3>
            ${groupLinksHtml(d.group, "policy")}
            ${distLine}
            <div class="sub">${d.band_supported ? 'No band result for this group.' : 'Escalation bands are noul-only; this group routes by an error-budget threshold on its top probability.'}</div>
            <div class="grid-3">${thresholdHtml}</div>
            ${currentPolicyHtml(d)}
            ${tuneCommandHtml(d)}
            ${curveHtml}
          </div>
        `;
        // Kept only once it is on screen (both branches): a response a builder throws on leaves
        // nothing behind the error card for a table action to read.
        viewData.policy = d;
        return;
      }
      const escPct = (b.escalation_rate * 100).toFixed(1);
      const autoPct = (100 - b.escalation_rate * 100).toFixed(1);

      document.getElementById("policy-container").innerHTML = `
        <div class="card">
          <h3>Active Escalation Band ${esc(b.band)} on ${esc(d.group.question_id)} (${esc(d.group.model_served)})</h3>
          ${groupLinksHtml(d.group, "policy")}
          ${distLine}
          <div class="band-bar">
            <div class="band-seg band-auto" style="width:${autoPct}%">System 1 Auto (${autoPct}%)</div>
            <div class="band-seg band-escalate" style="width:${escPct}%">Escalate to System 2 (${escPct}%)</div>
          </div>
          <div class="grid-3">
            <div>
              <div class="sub">Hybrid System 1+2 Accuracy</div>
              <div class="kpi">${(b.accuracy * 100).toFixed(2)}%</div>
              <span class="sub">F1: ${b.f1.toFixed(3)}</span>
            </div>
            <div>
              <div class="sub">Total Batch Cost (${b.n} items)</div>
              <div class="kpi">$${b.cost_usd.toFixed(4)}</div>
              <span class="sub">Escalated: ${b.escalated} / ${b.n}</span>
            </div>
            ${thresholdHtml}
          </div>
          ${currentPolicyHtml(d)}
          ${tuneCommandHtml(d)}
          ${policyBandHtml(d, tables, TSTATE)}
          ${curveHtml}
        </div>
      `;
      viewData.policy = d;
    }

    // A simulator control requests only while the group is resolved, as the shell does.
    ["inp-tau-low", "inp-tau-high", "inp-cost-s1", "inp-cost-s2", "inp-err-budget"].forEach(id => {
      document.getElementById(id).addEventListener("input", () => {
        if (id === "inp-tau-low" || id === "inp-tau-high") pushBand(id);
        if (keepPolicyInputs() && policyReady()) runView("policy", true);
      });
    });
    ["inp-group", "inp-dist"].forEach(id => {
      document.getElementById(id).addEventListener("change", () => {
        if (id === "inp-group") {
          pickGroup(document.getElementById(id).value);
          return;
        }
        if (keepPolicyInputs() && policyReady()) runView("policy", true);
      });
    });

