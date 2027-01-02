    // --- policy simulator -------------------------------------------------------------------------
    // Pure builders over one /api/simulate-policy response; loadPolicy places them. The page decides
    // nothing the server decided: the tuned point, the frontier and the recommended band are the
    // ones the response names.

    // A price per call as JavaScript prints it (0.00004, never 0.0000); "N/A" when not a number.
    function fmtPrice(v) {
      return typeof v === "number" && Number.isFinite(v) ? "$" + String(v) : uiText("N/A", "해당 없음");
    }

    // An amount in dollars to `digits` places (4 by default); "N/A" when not a number.
    function fmtUsd(v, digits) {
      return typeof v === "number" && Number.isFinite(v) ? "$" + v.toFixed(digits === undefined ? 4 : digits) : uiText("N/A", "해당 없음");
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
          spec: {id: "policy:curve:" + key, domId: "policy-curve-table", allRows: true, caption: uiText("Threshold operating curve", "신뢰도 기준별 성능 곡선"), file: `policy-curve-${file}`, columns: [
            ...groupCols,
            {key: "threshold", name: uiText("Threshold", "신뢰도 기준"), kind: "num", digits: 4},
            {key: "tuned", name: uiText("Tuned", "최적 기준"), kind: "text", labels: {tuned: "선택됨"}},
            {key: "accepted", name: uiText("Accepted", "자동 분류"), kind: "num", digits: 0},
            {key: "coverage", name: uiText("Coverage", "자동 분류 비율"), kind: "num", digits: 4},
            {key: "errors", name: uiText("Errors", "오류"), kind: "num", digits: 0},
            {key: "error_rate", name: uiText("Error rate", "오류율"), kind: "num", digits: 4},
            {key: "cp_upper_95", name: uiText("CP upper 95%", "CP 95% 상한"), kind: "num", digits: 4},
            {key: "cost_per_1k_usd", name: uiText("Cost / 1k ($)", "천 건당 비용 ($)"), kind: "num", digits: 4},
            {key: "s1_per_1k_usd", name: uiText("System 1 / 1k ($)", "천 건당 System 1 ($)"), kind: "num", digits: 4},
            {key: "delegate_per_1k_usd", name: uiText("System 2 / 1k ($)", "천 건당 System 2 ($)"), kind: "num", digits: 4},
            {key: "error_per_1k_usd", name: uiText("Errors / 1k ($)", "천 건당 오류 비용 ($)"), kind: "num", digits: 4},
          ]},
          rows: policyCurve(d).rows,
        },
      };
      if (d && d.band_supported) {
        out.bands = {
          spec: {id: "policy:bands:" + key, domId: "policy-bands-table", allRows: true, caption: uiText("Bands: the 0.10 sweep and the active band", "0.10 간격 구간과 선택 구간"), file: `policy-bands-${file}`, columns: [
            ...groupCols,
            {key: "band", name: uiText("Band [lo, hi)", "구간 [하한, 상한)"), kind: "text"},
            {key: "lo", name: "lo", kind: "num", digits: 2, exportOnly: true},
            {key: "hi", name: "hi", kind: "num", digits: 2, exportOnly: true},
            {key: "role", name: uiText("Role", "역할"), kind: "text", labels: bandRoleLabels()},
            {key: "n", name: "n", kind: "num", digits: 0, exportOnly: true},
            {key: "escalated", name: uiText("Escalated", "이관"), kind: "num", digits: 0, exportOnly: true},
            {key: "escalation_rate", name: uiText("Escalation rate", "이관율"), kind: "num", digits: 3},
            {key: "tp", name: "TP", kind: "num", digits: 0},
            {key: "fp", name: "FP", kind: "num", digits: 0},
            {key: "fn", name: "FN", kind: "num", digits: 0},
            {key: "tn", name: "TN", kind: "num", digits: 0},
            {key: "precision", name: uiText("Precision", "정밀도"), kind: "num", digits: 3},
            {key: "recall", name: uiText("Recall", "재현율"), kind: "num", digits: 3},
            {key: "f1", name: "F1", kind: "num", digits: 3},
            {key: "accuracy", name: uiText("Accuracy", "정확도"), kind: "num", digits: 3},
            {key: "cost_usd", name: uiText("Batch cost ($)", "배치 비용 ($)"), kind: "num", digits: 4},
          ]},
          rows: policyBands(d),
        };
      }
      return out;
    }

    function curveTip(p) {
      return uiText("threshold {0}{1}\n", "기준 {0}{1}\n", fmtNum(p.threshold, 4), p.tuned ? uiText(" (tuned)", " (최적)") : "") +
        uiText("accepted {0}, coverage {1}\n", "자동 분류 {0}건, 비율 {1}\n", fmtNum(p.accepted, 0), fmtNum(p.coverage, 4)) +
        uiText("errors {0}, error rate {1}, CP upper 95% {2}\n", "오류 {0}건, 오류율 {1}, CP 95% 상한 {2}\n", fmtNum(p.errors, 0), fmtNum(p.error_rate, 4), fmtNum(p.cp_upper_95, 4)) +
        uiText("per 1,000: {0} = System 1 {1} + System 2 {2} + errors {3}", "천 건당 {0} = System 1 {1} + System 2 {2} + 오류 {3}", fmtUsd(p.cost_per_1k_usd), fmtUsd(p.s1_per_1k_usd), fmtUsd(p.delegate_per_1k_usd), fmtUsd(p.error_per_1k_usd));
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
        digits: tickDigits(f.xTicks), yDigits: tickDigits(yTicks), nameGap: 46, xName: uiText("coverage (share of the group's records accepted)", "자동 분류 비율"), yName: uiText("error rate among accepted", "자동 분류 오류율")});
      body += svgBand(rows.map(p => ({x: f.x(finite(p.coverage)), y0: y(finite(p.error_rate)), y1: y(finite(p.cp_upper_95))})), "ser-1");
      if (Number.isFinite(budget)) body += `<line class="ref" x1="${px(f.left)}" y1="${px(y(budget))}" x2="${px(f.right)}" y2="${px(y(budget))}" />`;
      const pts = rows.map(p => ({x: f.x(finite(p.coverage)), y: y(finite(p.error_rate))}));
      body += svgLine(pts, "ser-1", false);
      if (rows.length <= curveDotLimit()) body += svgDots(pts, "ser-1", "circle");
      body += curveMarks(curve, f, y, "error_rate");
      const g = d.group || {};
      return svgFrame({w: f.W, h: f.H, details, title: uiText("Threshold operating curve of ", "신뢰도 기준별 성능 곡선 ") + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: uiText("Error rate among accepted records against coverage over {0} thresholds, shaded up to the Clopper-Pearson 95% upper bound, with the error budget {1}{2}.", "기준 {0}개에 대한 자동 분류 비율과 오류율입니다. 음영은 Clopper-Pearson 95% 상한까지이며 허용 오류율은 {1}{2}입니다.", rows.length, fmtNum(budget, 2), curve.tuned >= 0 ? uiText(" and the tuned threshold", " 및 최적 기준") : "")}, body);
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
        digits: tickDigits(f.xTicks), yDigits: tickDigits(yTicks), nameGap: 50, xName: uiText("coverage (share of the group's records accepted)", "자동 분류 비율"), yName: uiText("USD per 1,000 decisions", "천 건당 비용 (USD)")});
      body += svgLine(pts("delegate_per_1k_usd"), "ser-2", true);
      body += svgLine(pts("error_per_1k_usd"), "ser-3 dotted", false);
      body += svgLine(pts("cost_per_1k_usd"), "ser-1", false);
      if (rows.length <= curveDotLimit()) body += svgDots(pts("cost_per_1k_usd"), "ser-1", "circle");
      body += curveMarks(curve, f, y, "cost_per_1k_usd");
      const g = d.group || {};
      return svgFrame({w: f.W, h: f.H, details, title: uiText("Cost per 1,000 decisions of ", "천 건당 비용 ") + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: uiText("Total cost per 1,000 decisions against coverage over {0} thresholds, with its System 2 delegation part and its expected error part.", "기준 {0}개에 대한 자동 분류 비율별 총비용과 System 2 이관 비용, 예상 오류 비용입니다.", rows.length)}, body);
    }

    // A band's roles in Korean, for the table and the chart's tooltip alike.
    function bandRoleLabels() {
      return {active: "선택", recommended: "추천", frontier: "파레토 경계"};
    }

    // One band as a tooltip line. Plain concatenation: the builder that takes it escapes it.
    function bandTip(b) {
      return String(b.band ?? "") + (b.role ? " (" + cellText({key: "role", labels: bandRoleLabels()}, b) + ")" : "") + ": F1 " + fmtNum(b.f1, 3) + uiText(", accuracy ", ", 정확도 ") + fmtNum(b.accuracy, 3) +
        uiText(", escalated ", ", 이관 ") + fmtRate(b.escalation_rate) + uiText(", cost ", ", 비용 ") + fmtUsd(b.cost_usd);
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
        digits: tickDigits(xTicks), yDigits: 1, xName: uiText("batch cost (USD)", "배치 비용 (USD)"), yName: "F1"});
      const frontier = bands.filter(b => b.frontier).sort((a, b) => finite(a.cost_usd) - finite(b.cost_usd));
      body += svgDots(bands.filter(b => !b.frontier && !b.active && !b.recommended).map(at), "ctx", "small");
      body += svgLine(frontier.map(at), "ser-1", false);
      body += svgDots(frontier.filter(b => !b.active && !b.recommended).map(at), "ser-1", "circle");
      body += svgDots(bands.filter(b => b.recommended && !b.active).map(at), "ser-3", "diamond");
      body += svgDots(bands.filter(b => b.active).map(at), "ser-2", "square");
      body += svgHits(bandSpots(bands, at).map(s => ({x: s.x, y: s.y,
        tip: s.bands.slice(0, 8).map(bandTip).join("\n") + (s.bands.length > 8 ? uiText("\n+{0} more at this point (all are in the table)", "\n외 {0}개 (표에서 모두 확인)", s.bands.length - 8) : "")})));
      const g = d.group || {};
      return svgFrame({w: W, h: mt + ph + 40, details, title: uiText("Bands of ", "이관 구간 ") + [g.question_id, g.model_served].join(" · ") + uiText(" by cost and F1", " 비용과 F1 기준"),
        desc: uiText("F1 against batch cost for {0} escalation bands: the 0.10 sweep, its Pareto frontier, the active band and the recommended band.", "{0}개 구간의 비용별 F1입니다. 0.10 간격 탐색, 파레토 경계, 선택 및 추천 구간을 표시합니다.", bands.length)}, body);
    }

    // The threshold curve's two charts and its table: every primitive has them.
    function policyCurveHtml(d, tables, tstate) {
      const curve = policyCurve(d);
      if (!curve.rows.length) {
        return `
            <h3 class="section-head">${uiText("Threshold Operating Curve", "신뢰도 기준별 성능 곡선")}</h3>
            <div class="sub">${uiText("No curve: no record of this group can be accepted at any threshold (every one is a tie at the top, which an error-budget policy escalates).", "모든 기록에서 최고점이 동점이므로 허용 오류율 정책이 전부 이관합니다. 곡선을 표시할 수 없습니다.")}</div>`;
      }
      const costs = (d.display && d.display.costs) || {};
      const dom = tables.curve.spec.domId;
      const tuned = curve.tuned >= 0 ? curve.rows[curve.tuned] : null;
      const mark = tuned ? [{name: uiText("tuned threshold", "최적 기준"), cls: "mark", shape: "diamond", noLine: true}] : [];
      const tunedNote = tuned
        ? uiText("The marked point is the threshold the server tuned ({0}): the last point whose error rate is within the error budget, as s1 policy tune selects it.", "표시한 점은 s1 policy tune이 허용 오류율 안에서 마지막으로 선택한 기준입니다 ({0}).", fmtNum(tuned.threshold, 4))
        : uiText("No point is marked: no threshold meets the error budget.", "허용 오류율을 만족하는 기준이 없습니다.");
      const hoverNote = curve.rows.length > curveHoverLimit()
        ? uiText(" Hover reads {0} evenly spaced points and the tuned one; the table below holds all {1}.", " 균등하게 고른 {0}개 점과 최적 기준에 마우스를 올려 보세요. 표에는 {1}개를 모두 표시합니다.", curveHoverLimit(), curve.rows.length)
        : uiText(" Hover a point for its numbers; the same values are in the table below.", " 점에 마우스를 올리거나 아래 표에서 값을 확인하세요.");
      const errLegend = svgLegend([
        {name: uiText("error rate among accepted", "자동 분류 오류율"), cls: "ser-1"},
        {name: uiText("up to its Clopper-Pearson 95% upper bound", "Clopper-Pearson 95% 상한까지"), cls: "ser-1", shape: "area", noLine: true},
        {name: uiText("error budget ({0})", "허용 오류율 ({0})", fmtNum(d.tuned_threshold ? d.tuned_threshold.error_budget : NaN, 2)), cls: "ref"},
        ...mark,
      ]);
      const costLegend = svgLegend([
        {name: uiText("total", "합계"), cls: "ser-1"},
        {name: uiText("System 2 delegation", "System 2 이관"), cls: "ser-2", dashed: true},
        {name: uiText("expected error cost", "예상 오류 비용"), cls: "ser-3", dotted: true},
        ...mark,
      ]);
      const costNote = uiText("Per 1,000 decisions at each threshold: System 1 on every record ({0} a call, the same at every threshold and not drawn), ", "천 건 기준으로 모든 기록의 System 1 비용 (호출당 {0}, 고정이므로 생략), ", fmtPrice(costs.cost_s1)) +
        uiText("System 2 on every record not accepted ({0} a call), and {1} per wrong answer, ", "이관된 기록의 System 2 비용 (호출당 {0}), 오답당 {1}을 합산합니다. ", fmtPrice(costs.cost_sys2), fmtPrice(costs.c_error)) +
        uiText("counting the accepted errors and System 2's own at an assumed accuracy of {0}.", "자동 분류 오류와 정확도를 {0}로 가정한 System 2 오류를 포함합니다.", fmtNum(costs.delegate_accuracy, 2));
      return `
            <h3 class="section-head">${uiText("Threshold Operating Curve", "신뢰도 기준별 성능 곡선")}</h3>
            <div class="grid-2 policy-charts">
              <div>${chartFigure({legend: errLegend, svg: thresholdCurveChartHtml(d, curve, dom), caption: uiText("One point per distinct confidence, most confident first. {0}{1}", "신뢰도가 높은 순으로 값마다 점 하나를 표시합니다. {0}{1}", tunedNote, hoverNote)})}</div>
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
        {name: uiText("swept band (0.10 grid)", "탐색 구간 (0.10 간격)"), cls: "ctx", shape: "small", noLine: true},
        {name: uiText("Pareto frontier", "파레토 경계"), cls: "ser-1", shape: "circle"},
        {name: uiText("active band", "선택 구간"), cls: "ser-2", shape: "square", noLine: true},
        ...(rec ? [{name: uiText("recommended band", "추천 구간"), cls: "ser-3", shape: "diamond", noLine: true}] : []),
      ]);
      const bounds = bandSliderBounds();
      const recLo = rec ? finite(rec.lo) : NaN, recHi = rec ? finite(rec.hi) : NaN;
      const recAction = !rec ? ""
        : sameBand(rec, band) ? `<span class="badge badge-ok">${uiText("Active in simulator", "시뮬레이터에서 사용 중")}</span>`
        : (recLo >= bounds.loMin && recLo <= bounds.loMax && recHi >= bounds.hiMin && recHi <= bounds.hiMax && recLo <= recHi)
          ? `<button type="button" class="tool" data-act="policy-apply-band" data-lo="${Number(recLo)}" data-hi="${Number(recHi)}">${uiText("Apply recommended band", "추천 구간 적용")}</button>`
          : "";
      const recHtml = rec
        ? `<div class="kpi">${esc(rec.band)}</div>
                <div class="sub">${uiText("F1 {0} · accuracy {1} · escalated {2} · cost {3}", "F1 {0} · 정확도 {1} · 이관 {2} · 비용 {3}", esc(fmtNum(rec.f1, 3)), esc(fmtNum(rec.accuracy, 3)), esc(fmtRate(rec.escalation_rate)), esc(fmtUsd(rec.cost_usd)))}</div>
                ${recAction}`
        : `<div class="sub">${uiText("No band of the 0.10 grid escalates 35% or less.", "0.10 간격 탐색에서 이관율 35% 이하인 구간이 없습니다.")}</div>`;
      return `
          <div class="grid-2 policy-charts">
            <div>
              <h3>${uiText("Confusion of the Active Band", "선택 구간의 혼동 행렬")}</h3>
              <table class="facts">
                <thead><tr><td></td><th scope="col">${uiText("Answered true", "참으로 응답")}</th><th scope="col">${uiText("Answered false", "거짓으로 응답")}</th></tr></thead>
                <tbody>
                  <tr><th scope="row">${uiText("Label true", "실제 참")}</th><td class="mono num">${count(band.tp)}</td><td class="mono num">${count(band.fn)}</td></tr>
                  <tr><th scope="row">${uiText("Label false", "실제 거짓")}</th><td class="mono num">${count(band.fp)}</td><td class="mono num">${count(band.tn)}</td></tr>
                </tbody>
              </table>
              <div class="sub">${uiText("Precision {0} · recall {1} · unresolved {2}. An escalated record counts as answered with its label (the simulation takes System 2 to be right), so every error here is a System 1 auto-answer.", "정밀도 {0} · 재현율 {1} · 미해결 {2}. 이관된 기록은 System 2가 정답을 맞힌다고 가정하므로 모든 오류는 System 1의 자동 응답에서 발생합니다.", esc(fmtNum(band.precision, 3)), esc(fmtNum(band.recall, 3)), count(band.unresolved))}</div>
            </div>
            <div>
              <h3>${uiText("Cost of the Active Band", "선택 구간 비용")}</h3>
              <table class="facts">
                <tbody>
                  <tr><th scope="row">System 1</th><td class="mono num">${count(band.n)} × ${esc(fmtPrice(costs.cost_s1))}</td><td class="mono num">${esc(fmtUsd(s1))}</td></tr>
                  <tr><th scope="row">System 2</th><td class="mono num">${count(band.escalated)} × ${esc(fmtPrice(costs.cost_sys2))}</td><td class="mono num">${esc(fmtUsd(s2))}</td></tr>
                  <tr><th scope="row">${uiText("Total (as served)", "총비용 (실제 처리 기준)")}</th><td></td><td class="mono num">${esc(fmtUsd(band.cost_usd))}</td></tr>
                </tbody>
              </table>
              <div class="sub">${uiText("Every record is answered by System 1; the escalated ones by System 2 as well. No error cost is counted here (the threshold curve's cost below counts one).", "모두 System 1이 응답하고 이관 시 System 2도 응답합니다. 이 값은 아래 곡선과 달리 오류 비용을 제외합니다.")}</div>
            </div>
          </div>
          <h3 class="section-head">${uiText("Pareto Frontier (Cost vs F1)", "파레토 경계 (비용과 F1)")}</h3>
          <div class="grid-2 policy-charts">
            <div>${chartFigure({legend, svg: paretoChartHtml(d, rows, tables.bands.spec.domId),
              caption: uiText("Every band of the 0.10 sweep, and the active band. The frontier: each band whose F1 no band of the sweep costing the same or less reaches. Hover a mark for its bands; the same values are in the Bands table below.", "선택 구간과 0.10 간격의 모든 구간입니다. 같은 비용 이하에서 F1이 가장 높은 구간이 경계를 이룹니다. 점에 마우스를 올리거나 아래 표를 확인하세요.")})}</div>
            <div class="policy-rec">
              <div class="sub">${uiText("Recommended band: the best F1 on the 0.10 grid with at most 35% escalated", "추천 구간은 이관율 35% 이하에서 F1이 가장 높은 구간입니다 (0.10 간격)")}</div>
              ${recHtml}
            </div>
          </div>
          <div class="panel-block scroll-table">${tableHtml(tables.bands.spec, tables.bands.rows, tstate)}</div>`;
    }

    // A served difference with its sign; "N/A" when either side is not a number.
    function fmtChange(a, b, digits) {
      const v = finite(a) - finite(b);
      return Number.isFinite(v) ? (v > 0 ? "+" : v < 0 ? "\u2212" : "\u00b1") + Math.abs(v).toFixed(digits) : uiText("N/A", "해당 없음");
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
      const head = `<h3 class="section-head">${uiText("Current Policy", "현재 정책")}</h3>`;
      if ((!cp || typeof cp !== "object") && unreadFiles(d, "policy").length) {
        return `${head}<div class="sub">${uiText("The policy file could not be read, so it is unknown whether there is a current policy for this group.", "정책 파일을 읽지 못해 이 그룹의 현재 정책이 있는지 알 수 없습니다.")}</div>`;
      }
      if (!cp || typeof cp !== "object") {
        const next = !(d.display && d.display.tuned_policy_is_read === true) ? ""
          : typeof d.display.tune_python === "string"
            ? uiText(" Run the command or the Python code below, then press Refresh to compare with the policy it writes.", " 아래 명령이나 Python 코드를 실행한 뒤 새로고침을 누르면 저장된 정책과 비교합니다.")
            : uiText(" Run the command below, then press Refresh to compare with the policy it writes.", " 아래 명령을 실행한 뒤 새로고침을 누르면 저장된 정책과 비교합니다.");
        return `${head}<div class="sub">${uiText("No policy file was read, so there is no current policy to compare with.", "정책 파일이 없어 비교할 수 없습니다.")}${next}</div>`;
      }
      const p = cp.policy;
      if (!p || typeof p !== "object") {
        return `${head}<div class="sub">${uiText("{0} has no policy for this group.", "{0}에 이 그룹의 정책이 없습니다.", esc(cp.file))}</div>`;
      }
      const fitOf = sha => (sha ? uiText(" (fit {0})", " (보정 {0})", esc(sha)) : "");
      const facts = `<div class="sub">${uiText("{0}: mode {1}, policy_sha256 ", "{0} 모드 {1}, policy_sha256 ", esc(cp.file), esc(p.mode))}<code>${esc(p.policy_sha256)}</code>${uiText(", tuned on {0} probabilities{1}.", ", 기준 확률 {0}{1}.", distributionName(p.calibrated ? "calibrated" : "raw"), p.calibrated ? fitOf(p.fit_sha256) : "")}</div>`;
      if (cp.same_distribution !== true) {
        return `${head}${facts}
            <div><span class="badge badge-warn">${uiText("Not compared", "비교 제외")}</span>${uiText(" This simulation is on {0} probabilities{1}, which the policy does not route, so its numbers are not set beside the simulator's.", " 시뮬레이션의 확률 유형({0}{1})이 정책과 달라 비교하지 않습니다.", esc(distributionName(d.distribution)), d.distribution === "calibrated" ? fitOf(cp.group_fit_sha256) : "")}</div>`;
      }
      if (p.mode !== "escalation_band") {
        const t = d.tuned_threshold || {};
        return `${head}${facts}
            <table class="facts">
              <thead><tr><td></td><th scope="col">${uiText("Current policy", "현재 정책")}</th><th scope="col">${uiText("Simulator", "자동 분류 시뮬레이터")}</th></tr></thead>
              <tbody>
                <tr><th scope="row">${uiText("Threshold", "신뢰도 기준")}</th><td class="mono num">${esc(fmtNum(p.threshold, 4))}</td><td class="mono num">${esc(fmtNum(t.threshold, 4))}</td></tr>
                <tr><th scope="row">${uiText("Error budget", "허용 오류율")}</th><td class="mono num">${esc(fmtNum(p.error_budget, 2))}</td><td class="mono num">${esc(fmtNum(t.error_budget, 2))}</td></tr>
              </tbody>
            </table>
            <div class="sub">${uiText("The policy routes by its threshold (mode error_budget); the simulator's is the one tuned for the budget set above.", "현재 정책은 error_budget 모드이며 시뮬레이터는 위 허용 오류율로 기준을 정합니다.")}</div>`;
      }
      const cutoff = typeof p.band_lo === "number" && p.band_lo === p.band_hi;
      const what = cutoff
        ? `${uiText("One cutoff at {0} (as ", "단일 기준 {0} ( ", esc(fmtNum(p.band_lo, 4)))}<code>--max-false-pass</code>${uiText(" writes it): it passes p &ge; {0} and escalates nothing.", " 적용). p ≥ {0}이면 통과하며 이관하지 않습니다.", esc(fmtNum(p.band_lo, 4)))}`
        : uiText("Band [{0}, {1}): escalates p in it.", "구간 [{0}, {1}) 안의 p를 이관합니다.", esc(fmtNum(p.band_lo, 4)), esc(fmtNum(p.band_hi, 4)));
      const sliders = bandOnSliders(p.band_lo, p.band_hi)
        ? `<button type="button" class="tool" data-act="policy-apply-band" data-lo="${Number(p.band_lo)}" data-hi="${Number(p.band_hi)}">${uiText("Set the sliders to the current band", "현재 구간으로 슬라이더 설정")}</button>`
        : `<div class="sub">${uiText("The sliders cannot show this band: they cover lo 0.05 to 0.90 and hi 0.10 to 0.95 in steps of 0.05.", "슬라이더 범위를 벗어났습니다. 하한 0.05~0.90, 상한 0.10~0.95, 간격 0.05입니다.")}</div>`;
      const cur = cp.band, act = d.active_band;
      if (!cur || typeof cur !== "object" || !act || typeof act !== "object") {
        return `${head}${facts}<div class="sub">${what}</div><div class="sub">${uiText("No band result to compare.", "비교할 구간 결과가 없습니다.")}</div>${sliders}`;
      }
      const row = (name, key, digits, fmt) => `<tr><th scope="row">${name}</th><td class="mono num">${esc(fmt(cur[key]))}</td><td class="mono num">${esc(fmt(act[key]))}</td><td class="mono num">${esc(fmtChange(act[key], cur[key], digits))}</td></tr>`;
      const num = digits => v => fmtNum(v, digits);
      return `${head}${facts}
            <div class="sub">${what}</div>
            <table class="facts">
              <thead><tr><td></td><th scope="col">${uiText("Current policy", "현재 정책")}</th><th scope="col">${uiText("Active band", "선택 구간")}</th><th scope="col">${uiText("Change", "변화")}</th></tr></thead>
              <tbody>
                <tr><th scope="row">${uiText("Band [lo, hi)", "구간 [하한, 상한)")}</th><td class="mono">${esc(cur.band)}</td><td class="mono">${esc(act.band)}</td><td></td></tr>
                ${row(uiText("Escalation rate", "이관율"), "escalation_rate", 3, num(3))}
                ${row(uiText("Escalated", "이관"), "escalated", 0, num(0))}
                ${row(uiText("Accuracy", "정확도"), "accuracy", 3, num(3))}
                ${row("F1", "f1", 3, num(3))}
                ${row(uiText("Batch cost ($)", "배치 비용 ($)"), "cost_usd", 4, num(4))}
              </tbody>
            </table>
            <div class="sub">${uiText("Both bands counted on this group's records at the costs set above; the change is the active band's value less the current policy's.", "같은 그룹과 비용에서 계산한 선택 구간 값에서 현재 정책 값을 뺀 차이입니다.")}</div>
            ${sliders}`;
    }

    // The served `s1 policy tune` command that writes this simulation's policy, with a button that
    // copies the command as shown. The page builds no part of it: the server quotes every value.
    function tuneCommandHtml(d) {
      const plain = d.display && typeof d.display.tune_command === "string" ? d.display.tune_command : "";
      if (!plain) return "";
      // A server in a container serves the same command as a `docker run` line for the host.
      const wrapped = typeof d.display.container_command === "string" ? d.display.container_command : "";
      const cmd = wrapped || plain;
      const where = wrapped
        ? uiText("This Workbench runs in a container, so the line starts the image again with your folder writable. Run it on your computer, in a POSIX shell, from the folder you mounted at /data. It writes its own file in the workspace, not policy.json.", "이 Workbench는 컨테이너에서 실행 중이므로, 아래 명령은 내 폴더를 쓰기 가능하게 연결해 이미지를 한 번 더 실행합니다. 내 컴퓨터의 POSIX 셸에서 /data에 연결한 폴더로 이동해 실행하세요. 작업 공간에 policy.json과 별도 파일로 저장합니다.")
        : uiText("It runs in a POSIX shell from the workspace and writes its own file there, not policy.json. Under Docker, run it in the image with the workspace mounted without :ro.", "작업 공간의 POSIX 셸에서 실행하면 policy.json과 별도 파일에 저장합니다. Docker에서는 작업 공간을 :ro 없이 연결한 이미지 안에서 실행하세요.");
      const what = d.band_supported ? uiText("the active band", "선택 구간") : uiText("the error-budget threshold", "허용 오류율 기준");
      const from = esc(distributionName(d.distribution));
      const writes = d.display.policy_budget === null
        ? uiText("The command that writes {0} of this simulation as a policy, from {1} probabilities at the costs set above, with no error budget.", "시뮬레이션의 {0} 정책을 {1} 확률과 위 비용으로, 허용 오류율 없이 저장합니다.", what, from)
        : uiText("The command that writes {0} of this simulation as a policy, from {1} probabilities at the costs and budget set above.", "시뮬레이션의 {0} 정책을 {1} 확률과 위 비용 및 허용 오류율로 저장합니다.", what, from);
      return `
            <h3 class="section-head">${uiText("Reproduce with the CLI", "CLI로 재현")}</h3>
            <div class="sub">${writes} ${where}</div>
            <pre class="cmd"><code id="policy-command">${esc(cmd)}</code></pre>
            <button type="button" class="tool" data-act="policy-copy-command">${uiText("Copy command", "명령 복사")}</button>
            <span id="policy-command-status" class="sub" role="status"></span>
            ${tunePythonHtml(d)}`;
    }

    // The same policy as served Python for the pip package, which has no `s1` command.
    function tunePythonHtml(d) {
      const code = typeof d.display.tune_python === "string" ? d.display.tune_python : "";
      if (!code) return "";
      const where = d.display.python_in_mount === true
        ? uiText(" This Workbench runs in a container, so run the code on your computer, from the folder you mounted at /data.", " 이 Workbench는 컨테이너에서 실행 중이므로, 내 컴퓨터에서 /data에 연결한 폴더로 이동해 실행하세요.") : "";
      return `
            <h3 class="section-head">${uiText("Reproduce in Python", "Python으로 재현")}</h3>
            <div class="sub">${uiText("Writes the same policy to the same file as the command. It needs the s1ops package of this Workbench's version, not the image.", "명령과 같은 정책을 같은 파일에 저장합니다. 이미지 없이 이 화면과 같은 버전의 s1ops 패키지만 있으면 됩니다.")}${where}</div>
            <pre class="cmd"><code id="policy-python">${esc(code)}</code></pre>
            <button type="button" class="tool" data-act="policy-copy-python">${uiText("Copy code", "코드 복사")}</button>
            <span id="policy-python-status" class="sub" role="status"></span>`;
    }

    // Copies the command or the code on screen (the text of its element, so it is what the viewer
    // reads); where the clipboard is refused, selects it instead.
    function copyPolicyCommand(id = "policy-command") {
      const code = document.getElementById(id);
      const status = document.getElementById(`${id}-status`);
      if (!code || !status) return Promise.resolve(false);
      const cmd = code.textContent;
      const fallback = () => {
        const range = document.createRange();
        range.selectNodeContents(code);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        status.textContent = id === "policy-python"
          ? uiText("Could not copy: the code is selected instead.", "복사하지 못해 코드를 선택했습니다.")
          : uiText("Could not copy: the command is selected instead.", "복사하지 못해 명령을 선택했습니다.");
        return false;
      };
      if (!(navigator.clipboard && navigator.clipboard.writeText)) return Promise.resolve(fallback());
      return navigator.clipboard.writeText(cmd).then(() => {
        status.textContent = uiText("Copied.", "복사했습니다.");
        return true;
      }, fallback);
    }

    // What inside `#policy-container` holds the focus before an in-place redraw replaces its markup,
    // so the matching control gets the focus back when the same group is drawn again.
    function policyFocusKey(el) {
      if (!el || !el.dataset) return null;
      const act = el.dataset.act || "";
      if (act === "open-group") {
        return {kind: "open-group", view: el.dataset.view, qid: el.dataset.qid, model: el.dataset.model, prim: el.dataset.prim};
      }
      if (act === "policy-apply-band") {
        return {kind: "apply-band", rec: Boolean(el.closest && el.closest(".policy-rec"))};
      }
      if (act === "chart-svg" || act === "chart-png") {
        return {kind: "chart", act, label: el.getAttribute ? el.getAttribute("aria-label") : ""};
      }
      if (act) {
        return {kind: "act", act, table: el.dataset.table || "", col: el.dataset.col || "", dir: el.dataset.dir || ""};
      }
      if (el.classList && el.classList.contains("tk-filter")) {
        return {kind: "filter", table: el.dataset.table || "", start: el.selectionStart, end: el.selectionEnd, dir: el.selectionDirection};
      }
      if (el.classList && el.classList.contains("tk-body")) {
        const tk = el.closest && el.closest(".tk");
        return tk && tk.dataset ? {kind: "body", table: tk.dataset.table || ""} : null;
      }
      return null;
    }

    function policyFocusMatch(a, b) {
      return Boolean(a && b) && a.kind === b.kind && a.act === b.act && a.view === b.view &&
        a.qid === b.qid && a.model === b.model && a.prim === b.prim && a.rec === b.rec &&
        a.label === b.label && a.table === b.table && a.col === b.col &&
        (a.kind === "filter" || a.dir === b.dir);
    }

    function policyTakeFocus(box) {
      const active = typeof document !== "undefined" ? document.activeElement : null;
      if (!box || !active || active === box || !(box.contains && box.contains(active))) return null;
      return policyFocusKey(active);
    }

    function policyRestoreFocus(box, saved) {
      if (!saved || !box || !box.querySelectorAll) return;
      const candidates = box.querySelectorAll("[data-act], input.tk-filter, .tk-body");
      const found = Array.from(candidates).find(el => !el.disabled && policyFocusMatch(saved, policyFocusKey(el)));
      if (!found || !found.focus) return;
      found.focus({preventScroll: true});
      if (saved.kind === "filter" && typeof saved.start === "number" && typeof saved.end === "number" && found.setSelectionRange) {
        try { found.setSelectionRange(saved.start, saved.end, saved.dir || "none"); } catch (_) {}
      }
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
      // No labeled group in the whole workspace (the request named none): nothing to simulate yet.
      if (d.group === null && !d.tuned_threshold) {
        delete viewData.policy;
        document.querySelectorAll(".band-control").forEach(el => { el.style.display = "none"; });
        document.getElementById("policy-container").innerHTML = noLabeledHtml(uiText("No labeled group to simulate yet.", "아직 시뮬레이션할 그룹이 없습니다."));
        return;
      }
      const t = d.tuned_threshold;
      const notRead = unreadFilesHtml(unreadFiles(d, "policy"), uiText("The simulation is shown without a current policy to compare with.", "비교할 현재 정책 없이 시뮬레이션을 표시합니다."));
      const partial = unreadOutcome(d, uiText("Simulator", "자동 분류 시뮬레이터"));
      const distLine = `<div class="sub">${uiText("On {0} probabilities", "확률 유형 {0}", esc(distributionName(d.distribution)))}</div>`;
      // The simulator's threshold is the one `s1 policy tune` writes for the same group, budget and
      // distribution (by empirical error rate; the simulator has no --use-cp-upper). A noul policy
      // routes by it only under --noul-routing threshold; the default band is not bounded by it.
      const tuneFlags = (d.band_supported ? " --noul-routing threshold" : "") + (d.distribution === "calibrated" ? " --use-calib" : "");
      const thresholdNote = `${uiText("The cutoff ", "결정 기준 ")}<code>s1 policy tune${tuneFlags}</code>${uiText(" writes for this group and budget (empirical error rate){0}.", " 에서 이 그룹의 허용 오류율에 맞춰 선택합니다 (경험적 오류율){0}.", d.band_supported ? uiText("; it does not bound the escalation band", ". 이관 구간을 제한하지 않습니다") : "")}`;
      const thresholdHtml = `
            <div>
              <div class="sub">${uiText("Error-Budget Threshold (budget ≤ {0}%)", "허용 오류율 기준 (≤ {0}%)", (budget*100).toFixed(0))}</div>
              <div class="kpi">${t.threshold !== null ? 'τ = ' + t.threshold.toFixed(3) : uiText("Delegate All", "모두 이관")}</div>
              <span class="badge ${t.threshold !== null ? 'badge-ok' : 'badge-warn'}">
                ${t.threshold !== null ? uiText("Feasible", "적용 가능") : uiText("No threshold meets error budget", "허용 오류율을 만족하는 기준이 없습니다")}
              </span>
              <div class="sub">${thresholdNote}</div>
            </div>`;
      const tables = policyTables(d);
      const curveHtml = policyCurveHtml(d, tables, TSTATE);
      const b = d.band_supported ? d.active_band : null;
      // The band sliders only mean something for a noul group.
      document.querySelectorAll(".band-control").forEach(el => { el.style.display = d.band_supported ? "" : "none"; });
      const box = document.getElementById("policy-container");
      const focused = policyTakeFocus(box);
      if (!b) {
        // Choice and score policies are error_budget only: show the threshold and its operating curve.
        box.innerHTML = `${notRead}
          <div class="card">
            <h3>${uiText("Error-Budget Threshold on {0} ({1}, {2})", "허용 오류율 기준 {0} ({1}, {2})", esc(d.group.question_id), esc(d.group.model_served), esc(d.group.primitive))}</h3>
            ${groupLinksHtml(d.group, "policy")}
            ${distLine}
            <div class="sub">${d.band_supported ? uiText("No band result for this group.", "그룹의 구간 결과가 없습니다.") : uiText("Escalation bands are noul-only; this group routes by an error-budget threshold on its top probability.", "이관 구간은 noul에만 적용됩니다. 이 그룹은 최고 확률에 허용 오류율 기준을 적용합니다.")}</div>
            <div class="grid-3">${thresholdHtml}</div>
            ${currentPolicyHtml(d)}
            ${tuneCommandHtml(d)}
            ${curveHtml}
          </div>
        `;
        policyRestoreFocus(box, focused);
        // Kept only once it is on screen (both branches): a response a builder throws on leaves
        // nothing behind the error card for a table action to read.
        viewData.policy = d;
        return partial;
      }
      const escPct = (b.escalation_rate * 100).toFixed(1);
      const autoPct = (100 - b.escalation_rate * 100).toFixed(1);

      box.innerHTML = `${notRead}
        <div class="card">
          <h3>${uiText("Active Escalation Band {0} on {1} ({2})", "선택 이관 구간 {0} · {1} ({2})", esc(b.band), esc(d.group.question_id), esc(d.group.model_served))}</h3>
          ${groupLinksHtml(d.group, "policy")}
          ${distLine}
          <div class="band-bar">
            <div class="band-seg band-auto" style="width:${autoPct}%">${uiText("System 1 Auto ({0}%)", "System 1 자동 분류 ({0}%)", autoPct)}</div>
            <div class="band-seg band-escalate" style="width:${escPct}%">${uiText("Escalate to System 2 ({0}%)", "System 2 이관 ({0}%)", escPct)}</div>
          </div>
          <div class="grid-3">
            <div>
              <div class="sub">${uiText("Hybrid System 1+2 Accuracy", "System 1+2 결합 정확도")}</div>
              <div class="kpi">${(b.accuracy * 100).toFixed(2)}%</div>
              <span class="sub">F1: ${b.f1.toFixed(3)}</span>
            </div>
            <div>
              <div class="sub">${uiText("Total Batch Cost ({0} items)", "배치 총비용 ({0}건)", b.n)}</div>
              <div class="kpi">$${b.cost_usd.toFixed(4)}</div>
              <span class="sub">${uiText("Escalated: {0} / {1}", "이관 {0} / {1}", b.escalated, b.n)}</span>
            </div>
            ${thresholdHtml}
          </div>
          ${currentPolicyHtml(d)}
          ${tuneCommandHtml(d)}
          ${policyBandHtml(d, tables, TSTATE)}
          ${curveHtml}
        </div>
      `;
      policyRestoreFocus(box, focused);
      viewData.policy = d;
      return partial;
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

