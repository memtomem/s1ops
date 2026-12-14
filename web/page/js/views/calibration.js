    // The calibration view. With no group chosen and more than auditListLimit() labeled groups
    // (ctx.mode "list"), it lists ctx.groups instead of requesting /api/audit, which bootstraps
    // every group it returns. The payload is kept for re-rendering (bins, tables) only by the
    // request still current, and is rendered with the options in force when it arrives.
    async function loadAudit(ctx = {}) {
      const el = document.getElementById("calib-container");
      if (ctx.mode === "list") {
        const kept = {list: ctx.groups || []};
        el.innerHTML = renderCalib(kept, ctx.opts ? ctx.opts() : {});
        if (ctx.keep) ctx.keep(kept);
        return;
      }
      const data = await fetchJson(apiUrl("/api/audit", {...(ctx.params || {}), n_boot: ctx.nboot}), ctx.signal);
      if (isStale(ctx)) return;
      // Kept only once it is on screen: a payload the renderer throws on leaves nothing behind
      // the error card for a later re-render or table action to read.
      el.innerHTML = renderCalib(data, ctx.opts ? ctx.opts() : {});
      if (ctx.keep) ctx.keep(data);
    }

    // The bins one strategy draws, per side, each with its Wilson interval and success count
    // (`display.reliability_ci`, aligned with the reliability table by position).
    function reliabilitySeries(g, strategy) {
      const ci = (g.display && g.display.reliability_ci) || {};
      const side = (table, cis, spec) => {
        const bins = table && Array.isArray(table[strategy]) ? table[strategy] : [];
        const rows = cis && Array.isArray(cis[strategy]) ? cis[strategy] : [];
        return {...spec, bins: bins.map((b, i) => ({
          ...b,
          successes: rows[i] ? rows[i].successes : null,
          ci: rows[i] && Array.isArray(rows[i].ci) ? rows[i].ci : null,
        }))};
      };
      const out = [side(g.reliability, ci.before, {name: "before fit", lane: "before", cls: "ser-1", shape: "circle", dashed: false})];
      if (g.reliability_after) out.push(side(g.reliability_after, ci.after, {name: "after fit", lane: "after", cls: "ser-2", shape: "square", dashed: true}));
      return out;
    }

    function binTip(s, b) {
      const ci = b.ci ? `[${fmtNum(b.ci[0])}, ${fmtNum(b.ci[1])}]` : "N/A";
      return `${s.name}, bin [${fmtNum(b.lo)}, ${fmtNum(b.hi)}]\nn = ${fmtNum(b.n, 0)}, successes = ${fmtNum(b.successes, 0)}\n` +
        `mean score ${fmtNum(b.mean_score)}, observed ${fmtNum(b.observed)}\n95% Wilson CI ${ci}`;
    }

    // A side's count bars: one per bin over its score range, except that bins drawn over the same
    // range (equal-mass bins of one tied score) are one bar of their summed count, its tooltip
    // naming each, so no bin hides under another.
    function countStrip(s, x) {
      const out = [];
      const at = {};
      s.bins.forEach(b => {
        const x0 = x(finite(b.lo)), x1 = x(finite(b.hi)), n = finite(b.n);
        if (![x0, x1, n].every(Number.isFinite)) return;
        const key = px(x0) + "," + px(x1);
        if (key in at) {
          const bar = out[at[key]];
          bar.n += n;
          bar.bins += 1;
          bar.tip += "\n\n" + binTip(s, b);
        } else {
          at[key] = out.length;
          out.push({x0, x1, n, bins: 1, tip: binTip(s, b)});
        }
      });
      out.forEach(bar => {
        if (bar.bins > 1) bar.tip = `${bar.bins} bins over one score range, ${fmtNum(bar.n, 0)} records:\n\n` + bar.tip;
      });
      return out;
    }

    // Observed rate against mean score per bin, on the y = x line of perfect calibration, each bin
    // with its Wilson 95% interval; under it, one lane per side with each bin's count as a bar over
    // the bin's score range.
    function reliabilityChartHtml(g, series, strategy, details) {
      const W = 460, ml = 52, mr = 14, mt = 12, ph = 270, gap = 64, lane = 24;
      const lanesTop = mt + ph + gap;
      const H = lanesTop + lane * series.length + 6;
      const x = scaleLinear(0, 1, ml, W - mr), y = scaleLinear(0, 1, mt + ph, mt);
      const noul = g.primitive === "noul";
      const ticks = niceTicks(0, 1, 5);
      let body = svgAxes({x, y, xTicks: ticks, yTicks: ticks, left: ml, right: W - mr, top: mt, bottom: mt + ph,
        xName: noul ? "mean predicted p (true)" : "mean top-class probability",
        yName: noul ? "observed share true" : "observed accuracy"});
      body += `<line class="ref" x1="${px(x(0))}" y1="${px(y(0))}" x2="${px(x(1))}" y2="${px(y(1))}" />`;
      series.forEach(s => {
        const pts = s.bins.map(b => ({x: x(finite(b.mean_score)), y: y(finite(b.observed)), tip: binTip(s, b)}));
        body += svgWhiskers(s.bins.filter(b => b.ci).map(b => ({x: x(finite(b.mean_score)), y0: y(finite(b.ci[0])), y1: y(finite(b.ci[1]))})), s.cls);
        body += svgLine(pts, s.cls, s.dashed);
      });
      series.forEach(s => {
        body += svgDots(s.bins.map(b => ({x: x(finite(b.mean_score)), y: y(finite(b.observed)), tip: binTip(s, b)})), s.cls, s.shape);
      });
      const strips = series.map(s => countStrip(s, x));
      const maxN = Math.max(1, ...strips.flat().map(b => b.n));
      body += `<text class="axis-name" x="${px(ml)}" y="${px(lanesTop - 8)}">records per score range (tallest ${fmtNum(maxN, 0)})</text>`;
      series.forEach((s, i) => {
        const base = lanesTop + lane * (i + 1) - 3;
        body += `<line class="axis" x1="${px(ml)}" y1="${px(base)}" x2="${px(W - mr)}" y2="${px(base)}" />`;
        body += `<text x="${px(ml - 6)}" y="${px(base - 4)}" text-anchor="end">${esc(s.lane)}</text>`;
        body += svgBars(strips[i].map(b => ({x0: b.x0, x1: b.x1, y0: base, y1: base - (lane - 6) * b.n / maxN, tip: b.tip})), s.cls);
      });
      const what = strategy === "width" ? "10 equal-width bins" : "10 equal-mass bins";
      // Plain text: svgFrame escapes the title and description.
      return svgFrame({w: W, h: H, details, title: "Reliability of " + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: `Observed rate against mean predicted probability in ${what}, ${series.map(s => s.name).join(" and ")}, with each bin's 95% Wilson interval and record count.`}, body);
    }

    // The group's tables for one strategy: its bins and its metrics, keyed by table id (the
    // view, the table and the group key, so a sort or filter survives a refetch of the group).
    function auditTables(g, strategy, index = 0) {
      const context = tableGroupContext(g, index);
      const key = JSON.stringify([g.question_id, g.model_served, g.primitive]);
      const groupCols = [
        {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
        {key: "model_served", name: "model_served", kind: "text", exportOnly: true},
        {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
      ];
      const ident = {question_id: g.question_id, model_served: g.model_served, primitive: g.primitive};
      const file = fileSafe([g.question_id, g.model_served, g.primitive].join("-"));
      const bins = reliabilitySeries(g, strategy).flatMap(s => s.bins.map(b => ({
        ...ident, strategy, series: s.lane, lo: b.lo, hi: b.hi, n: b.n, successes: b.successes,
        mean_score: b.mean_score, observed: b.observed, gap: b.gap, ci: b.ci,
      })));
      const before = g.before || {}, after = g.after || null;
      const pair = (section, k) => section && Array.isArray(section[k]) ? section[k] : null;
      const metrics = Object.keys(before).map(k => ({
        ...ident, metric: k, before: before[k], before_ci: pair(g.before_ci, k),
        after: after ? after[k] : null, after_ci: pair(g.after_ci, k), delta_ci: pair(g.delta_ci, k),
      }));
      return {
        bins: {
          spec: {id: "calib:bins:" + key, context, caption: "Reliability bins", file: `calibration-bins-${strategy}-${file}`, columns: [
            ...groupCols,
            {key: "strategy", name: "strategy", kind: "text", exportOnly: true},
            {key: "series", name: "Side", kind: "text"},
            {key: "lo", name: "Lo", kind: "num", digits: 3},
            {key: "hi", name: "Hi", kind: "num", digits: 3},
            {key: "n", name: "n", kind: "num", digits: 0},
            {key: "successes", name: "Successes", kind: "num", digits: 0},
            {key: "mean_score", name: "Mean score", kind: "num", digits: 3},
            {key: "observed", name: "Observed", kind: "num", digits: 3},
            {key: "gap", name: "Gap", kind: "num", digits: 3},
            {key: "ci", name: "95% Wilson CI", kind: "range", digits: 3},
          ]},
          rows: bins,
        },
        metrics: {
          spec: {id: "calib:metrics:" + key, context, caption: "Metrics with bootstrap 95% CIs", file: `calibration-metrics-${file}`, columns: [
            ...groupCols,
            {key: "metric", name: "Metric", kind: "text"},
            {key: "before", name: "Before", kind: "num", digits: 4},
            {key: "before_ci", name: "Before 95% CI", kind: "range", digits: 4},
            {key: "after", name: "After", kind: "num", digits: 4},
            {key: "after_ci", name: "After 95% CI", kind: "range", digits: 4},
            {key: "delta_ci", name: "Δ (after − before) 95% CI", kind: "range", digits: 4},
          ]},
          rows: metrics,
        },
      };
    }

    // The labeled groups, listed when there are too many to audit or render at once.
    function groupListTable(groups, view = "calib") {
      const slices = view === "slices";
      return {
        spec: {
          id: slices ? "slices:groups" : "calib:groups",
          caption: "Labeled groups",
          file: slices ? "slices-groups" : "calibration-groups",
          columns: [
            {key: "question_id", name: "Question ID", kind: "text"},
            {key: "model_served", name: "Model served", kind: "text"},
            {key: "primitive", name: "Primitive", kind: "text"},
            {key: "n", name: "Labeled records", kind: "num", digits: 0},
            {key: "open", name: "Open", kind: "button", act: "open-group", text: slices ? "Inspect this group" : "Audit this group",
              labelKey: "label", data: {qid: "question_id", model: "model_served", prim: "primitive", view: "view"}},
          ],
        },
        rows: groups.map(g => ({
          question_id: g.question_id,
          model_served: g.model_served,
          primitive: g.primitive,
          n: g.n,
          view: slices ? "slices" : "calib",
          label: [g.question_id, g.model_served, g.primitive].join(" · "),
        })),
      };
    }

    // Every table the calibration view shows for what it holds, by id (the shell's sort, filter
    // and export look a table up here).
    function calibTables(d, opts) {
      if (d && d.list) {
        const t = groupListTable(d.list);
        return {[t.spec.id]: t};
      }
      const strategy = opts && opts.cbins === "width" ? "width" : "mass";
      const out = {};
      ((d && d.groups) || []).forEach((g, index) => {
        Object.values(auditTables(g, strategy, index)).forEach(t => { out[t.spec.id] = t; });
      });
      return out;
    }

    function renderCalib(d, opts) {
      const tstate = (opts && opts.tstate) || {};
      if (d.list) {
        const t = groupListTable(d.list);
        return `
          <div class="card">
            <h3>${d.list.length} labeled groups</h3>
            <div class="sub">More than ${auditListLimit()} groups: the audit bootstraps every group it reports, so none is audited until you choose one, here or in the group filter.</div>
            ${tableHtml(t.spec, t.rows, tstate)}
          </div>`;
      }
      const groups = d.groups || [];
      if (!groups.length) return `<div class="card">No labeled records found in workspace.</div>`;
      const strategy = opts && opts.cbins === "width" ? "width" : "mass";
      return groups.map((g, i) => auditCardHtml(g, strategy, tstate, i)).join("");
    }

    // `index` makes the DOM ids of the card unique within the view.
    function auditCardHtml(g, strategy, tstate, index) {
        const bef = g.before;
        const aft = g.after || null;
        const {floor, above: aboveFloor} = rawFloorVerdict(g);
        const tie = g.tie_mass || {max_tie_share: 0, max_tie_value: 0};
        const series = reliabilitySeries(g, strategy);
        const tables = auditTables(g, strategy, index);
        const binsDomId = "calib-bins-table-" + Number(index || 0);
        const legend = svgLegend([
          ...series.map(s => ({name: s.name, cls: s.cls, shape: s.shape, dashed: s.dashed})),
          {name: "y = x (perfectly calibrated)", cls: "ref"},
        ]);
        const boot = g.bootstrap || {};
        const warnings = (g.warnings || []).map(w => `<div class="warn-row"><span class="badge badge-warn">WARN</span> ${esc(w)}</div>`).join("");
        const binNote = strategy === "width" ? "Equal-width bins (empty bins are not drawn)." : "Equal-mass bins (each a tenth of the records; a bin's range is its lowest to highest score; bins of one tied score share one count bar).";
        return `
          <div class="card">
            <h3>Group: <span class="badge badge-info badge-id">${esc(g.question_id)}</span> ·
              <span class="badge badge-info badge-id">${esc(g.model_served)}</span> ·
              <span class="badge badge-none badge-id">${esc(g.primitive)}</span> (n=${g.n})
            </h3>
            ${groupLinksHtml(g, "calib")}
            ${warnings}
            <div class="grid-2 calib-top">
              <div>${chartFigure({legend, svg: reliabilityChartHtml(g, series, strategy, binsDomId),
                caption: `${binNote} Whiskers: each bin's 95% Wilson interval, counted from its labels. Hover a point or bar for its numbers; the same values are in the Reliability bins table below.`})}</div>
              <div>
                <div class="grid-3 kpi-stack">
                  <div>
                    <div class="sub">Raw ECE (mass) vs Noise Floor (p95)</div>
                    <div class="kpi">${bef.ece_mass.toFixed(4)} <span class="sub">/ floor ${floor.p95.toFixed(4)}</span></div>
                    <span class="badge ${ aboveFloor ? 'badge-warn' : 'badge-ok' }">
                      ${ aboveFloor ? `Miscalibrated (${esc(g.direction || 'over-confident')})` : 'Within Binomial Noise Floor' }
                    </span>
                  </div>
                  <div>
                    <div class="sub">Calibrated ECE / Brier / LogLoss</div>
                    <div class="kpi">${aft ? aft.ece_mass.toFixed(4) : 'N/A'} <span class="sub">/ Brier ${aft ? aft.brier.toFixed(4) : 'N/A'} / LogLoss ${aft ? aft.log_loss.toFixed(4) : 'N/A'}</span></div>
                    <span class="sub">${g.fit ? `Fit: ${esc(g.fit.method)} (NLL ${g.fit.nll_before.toFixed(3)} → ${g.fit.nll_after.toFixed(3)})` : 'No fit applied'}</span>
                    ${fitVerdictHtml(g)}
                  </div>
                  <div>
                    <div class="sub">Tie-Mass / Rounding Detector</div>
                    <div class="kpi">${(tie.max_tie_share * 100).toFixed(1)}% <span class="sub">at p=${tie.max_tie_value.toFixed(3)}</span></div>
                    <span class="badge badge-info">Unique values: ${tie.unique_values}</span>
                  </div>
                </div>
              </div>
            </div>
            <div class="panel-block">
              ${tableHtml(tables.metrics.spec, tables.metrics.rows, tstate)}
              <div class="calib-note">Bootstrap: ${fmtNum(boot.reps, 0)} resamples of the group's records (seed ${fmtNum(boot.seed, 0)}); Δ is the paired difference on the same resamples. The ECE badges use equal-mass bins whichever bins the diagram shows.</div>
            </div>
            <div class="panel-block">${tableHtml({...tables.bins.spec, domId: binsDomId, allRows: true}, tables.bins.rows, tstate)}</div>
          </div>
        `;
    }

