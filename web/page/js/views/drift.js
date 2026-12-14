    // --- drift monitor ----------------------------------------------------------------------------
    // Pure builders over one /api/drift/histograms response: `report` is the drift report (what
    // /api/drift and `s1 drift` answer) and `histograms` its binned scores, both from one read of
    // the files. The page computes no drift statistic: PSI, its p-value, the status and the
    // quantiles are the report's, the bins and PSI terms the histograms'.

    async function loadDrift(ctx = {}) {
      const d = await fetchJson("/api/drift/histograms", ctx.signal);
      if (isStale(ctx)) return;
      // Kept only once it is on screen: a payload the renderer throws on leaves nothing behind the
      // error card for a later re-render or table action to read.
      document.getElementById("drift-container").innerHTML = renderDrift(d.report, ctx.dq ? ctx.dq() : "", driftOpts(d, ctx.opts ? ctx.opts() : {}));
      if (ctx.keep) ctx.keep(d);
    }

    // The renderer's options for a kept /api/drift/histograms response: the one place its keys are
    // read, for the loader, a re-render and the table actions alike.
    function driftOpts(d, base) {
      return {...(base || {}), hist: d && d.histograms ? d.histograms : null};
    }

    // A latency as served (milliseconds, 0 included); "N/A" when there is none.
    function fmtMs(v) {
      return typeof v === "number" && Number.isFinite(v) ? String(v) + " ms" : "N/A";
    }

    // A side's statistic of its answered records, or null when it has none: the report serves
    // zeros for the quantiles and entropy of an empty side, which are not measurements.
    function sideStat(q, side, value) {
      const n = side === "ref" ? q.n_ref_answered : q.n_cur_answered;
      return typeof n === "number" && n > 0 ? value : null;
    }

    // A drift question's status badge class, from its served status.
    function driftStatusClass(status) {
      return status === 'CRITICAL' ? 'badge-err' : (status === 'WARN' ? 'badge-warn' : 'badge-ok');
    }

    function driftSeverity(status) {
      return status === "CRITICAL" ? 2 : (status === "WARN" ? 1 : (status === "OK" ? 0 : -1));
    }

    // The report's PSI test settings as plain text (the caller escapes it).
    function psiTestText(t) {
      if (!t || t.method === "none") return "PSI test off: a PSI over its threshold alerts on its own.";
      return "PSI test: " + String(t.method) + ", " + fmtNum(t.resamples, 0) + " resamples (seed " + fmtNum(t.seed, 0) + "); WARN needs PSI ≥ 0.10 and p < " +
        fmtNum(t.alpha_warn, 2) + ", CRITICAL PSI ≥ 0.25 and p < " + fmtNum(t.alpha_critical, 2) + ".";
    }

    // Every question of the report, most severe first (then the report's order, by question id).
    function driftQuestionsTable(d) {
      const rows = (d.questions || []).map((q, i) => ({
        i, severity: driftSeverity(q.status), status: q.status, question_id: q.question_id, primitive: q.primitive,
        n_ref: q.n_ref, n_cur: q.n_cur, n_ref_answered: q.n_ref_answered, n_cur_answered: q.n_cur_answered,
        psi: q.psi, psi_p_value: q.psi_p_value, js_divergence: q.js_divergence,
        failure_rate_ref: q.failure_rate_ref, failure_rate_cur: q.failure_rate_cur,
        escalation_rate_ref: q.escalation_rate_ref, escalation_rate_cur: q.escalation_rate_cur,
        p50_ref: sideStat(q, "ref", q.quantiles_ref && q.quantiles_ref.p50),
        p50_cur: sideStat(q, "cur", q.quantiles_cur && q.quantiles_cur.p50),
        p95_ms_ref: q.latency_ref ? q.latency_ref.p95_ms : null, p95_ms_cur: q.latency_cur ? q.latency_cur.p95_ms : null,
        model_changed: q.model_drift_detected ? "yes" : "no", model_mismatch_count_cur: q.model_mismatch_count_cur,
        alerts: (q.alerts || []).length, notes: (q.notes || []).length,
      })).sort((a, b) => b.severity - a.severity || a.i - b.i);
      return {
        spec: {id: "drift:questions", caption: "Questions, most severe first", file: "drift-questions", columns: [
          {key: "status", name: "Status", kind: "text", sortBy: "severity"},
          {key: "severity", name: "severity", kind: "num", digits: 0, exportOnly: true},
          {key: "question_id", name: "Question ID", kind: "text"},
          {key: "show", name: "Show", kind: "button", act: "drift-show", text: "Show", labelKey: "question_id", data: {qid: "question_id"}},
          {key: "primitive", name: "Primitive", kind: "text"},
          {key: "n_ref", name: "n ref", kind: "num", digits: 0},
          {key: "n_cur", name: "n cur", kind: "num", digits: 0},
          {key: "n_ref_answered", name: "Answered ref", kind: "num", digits: 0},
          {key: "n_cur_answered", name: "Answered cur", kind: "num", digits: 0},
          {key: "psi", name: "PSI", kind: "num", digits: 4},
          {key: "psi_p_value", name: "p", kind: "num", digits: 3},
          {key: "js_divergence", name: "JSD", kind: "num", digits: 4},
          {key: "failure_rate_ref", name: "Failure ref", kind: "num", digits: 3},
          {key: "failure_rate_cur", name: "Failure cur", kind: "num", digits: 3},
          {key: "escalation_rate_ref", name: "Escalation ref", kind: "num", digits: 3},
          {key: "escalation_rate_cur", name: "Escalation cur", kind: "num", digits: 3},
          {key: "p50_ref", name: "p50 ref", kind: "num", digits: 3},
          {key: "p50_cur", name: "p50 cur", kind: "num", digits: 3},
          {key: "p95_ms_ref", name: "p95 ms ref", kind: "num", digits: 2},
          {key: "p95_ms_cur", name: "p95 ms cur", kind: "num", digits: 2},
          {key: "model_changed", name: "Model changed", kind: "text"},
          {key: "model_mismatch_count_cur", name: "Requested ≠ served", kind: "num", digits: 0},
          {key: "alerts", name: "Alerts", kind: "num", digits: 0},
          {key: "notes", name: "Notes", kind: "num", digits: 0},
        ]},
        rows,
      };
    }

    // The histogram of one question by id, or null.
    function driftHistFor(hist, qid) {
      const qs = hist && Array.isArray(hist.questions) ? hist.questions : [];
      return qs.find(h => h.question_id === qid) || null;
    }

    // One row per bin: both sides' counts and shares (null for a side without answered records)
    // and the bin's PSI term.
    function driftBinRows(h) {
      const edges = Array.isArray(h.edges) ? h.edges : [];
      const side = s => (h[s] && Array.isArray(h[s].counts) ? h[s].counts : []);
      const total = s => (h[s] && typeof h[s].n_answered === "number" ? h[s].n_answered : 0);
      return edges.slice(0, -1).map((lo, i) => {
        const rc = side("ref")[i], cc = side("cur")[i];
        return {
          bin: i + 1, lo, hi: edges[i + 1], closed: i === edges.length - 2,
          ref_count: rc, ref_share: total("ref") > 0 ? rc / total("ref") : null,
          cur_count: cc, cur_share: total("cur") > 0 ? cc / total("cur") : null,
          psi_term: Array.isArray(h.psi_terms) ? h.psi_terms[i] : null,
        };
      });
    }

    function driftQuestionContext(q, index) {
      return "question " + (index + 1) + ": " + q.question_id;
    }

    function driftBinsTable(q, h, context) {
      const ident = {question_id: q.question_id, primitive: q.primitive};
      return {
        spec: {id: "drift:bins:" + q.question_id, context, caption: "Score bins, reference and current", file: "drift-bins-" + fileSafe(q.question_id), columns: [
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
          {key: "bin", name: "Bin", kind: "num", digits: 0},
          {key: "lo", name: "Lo", kind: "num", digits: 1},
          {key: "hi", name: "Hi", kind: "num", digits: 1},
          {key: "ref_count", name: "Ref count", kind: "num", digits: 0},
          {key: "ref_share", name: "Ref share", kind: "num", digits: 3},
          {key: "cur_count", name: "Cur count", kind: "num", digits: 0},
          {key: "cur_share", name: "Cur share", kind: "num", digits: 3},
          {key: "psi_term", name: "PSI term", kind: "num", digits: 4},
        ]},
        rows: h ? driftBinRows(h).map(r => ({...ident, ...r})) : [],
      };
    }

    // Reference against current for every per-side statistic the report serves.
    function driftMetricsTable(q, context) {
      const qr = q.quantiles_ref || {}, qc = q.quantiles_cur || {}, lr = q.latency_ref || {}, lc = q.latency_cur || {};
      const diff = (a, b) => typeof a === "number" && typeof b === "number" ? b - a : null;
      const row = (metric, ref, cur, digits, change) => ({question_id: q.question_id, metric, ref, cur, digits,
        change: change === undefined ? diff(ref, cur) : change});
      const both = (v1, v2) => [sideStat(q, "ref", v1), sideStat(q, "cur", v2)];
      const [er, ec] = both(q.mean_entropy_ref, q.mean_entropy_cur);
      const rows = [
        row("records", q.n_ref, q.n_cur, 0),
        row("answered", q.n_ref_answered, q.n_cur_answered, 0),
        row("failure rate", q.failure_rate_ref, q.failure_rate_cur, 4),
        row("escalation rate", q.escalation_rate_ref, q.escalation_rate_cur, 4),
        ...["p10", "p50", "p90", "mean"].map(k => row("score " + k, ...both(qr[k], qc[k]), 4)),
        row("mean entropy (bits)", er, ec, 4, er === null || ec === null ? null : q.entropy_delta),
        row("latency p50 (ms)", lr.p50_ms, lc.p50_ms, 2),
        row("latency p95 (ms)", lr.p95_ms, lc.p95_ms, 2),
        row("latency mean (ms)", lr.mean_ms, lc.mean_ms, 2),
      ];
      return {
        spec: {id: "drift:metrics:" + q.question_id, context, caption: "Reference and current", file: "drift-metrics-" + fileSafe(q.question_id), columns: [
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "metric", name: "Statistic", kind: "text"},
          {key: "ref", name: "Reference", kind: "num", digitsKey: "digits"},
          {key: "cur", name: "Current", kind: "num", digitsKey: "digits"},
          {key: "change", name: "Change (cur − ref)", kind: "num", digitsKey: "digits"},
          {key: "digits", name: "digits", kind: "num", digits: 0, exportOnly: true},
        ]},
        rows,
      };
    }

    // Per-model histogram entries for one side ("ref" or "cur") of a question's histogram.
    function driftModelGroups(h, sideKey) {
      const key = sideKey === "ref" ? "ref_by_model" : "cur_by_model";
      return h && Array.isArray(h[key]) ? h[key].filter(m => m && typeof m === "object") : [];
    }

    // Whether either side mixes more than one model_served, so a per-model split adds information
    // beyond the pooled overlay.
    function hasDriftModelSplit(h) {
      return driftModelGroups(h, "cur").length > 1 || driftModelGroups(h, "ref").length > 1;
    }

    // One row per (side, model_served, bin) for each side that has more than one served model.
    function driftModelBinRows(h) {
      if (!h) return [];
      const edges = Array.isArray(h.edges) ? h.edges : [];
      const rows = [];
      [["ref", "reference"], ["cur", "current"]].forEach(([sideKey, sideName]) => {
        const models = driftModelGroups(h, sideKey);
        if (models.length <= 1) return;
        models.forEach(m => {
          const counts = Array.isArray(m.counts) ? m.counts : [];
          const n = typeof m.n_answered === "number" ? m.n_answered : null;
          edges.slice(0, -1).forEach((lo, i) => {
            const count = typeof counts[i] === "number" ? counts[i] : null;
            rows.push({
              side: sideName,
              model_served: m.model_served,
              n_answered: n,
              bin: i + 1,
              lo,
              hi: edges[i + 1],
              closed: i === edges.length - 2,
              count,
              share: n !== null && n > 0 && count !== null ? count / n : null,
            });
          });
        });
      });
      return rows;
    }

    function driftModelBinsTable(q, h, context) {
      const ident = {question_id: q.question_id, primitive: q.primitive};
      return {
        spec: {id: "drift:model-bins:" + q.question_id, context, caption: "Score bins by served model", file: "drift-model-bins-" + fileSafe(q.question_id), columns: [
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
          {key: "side", name: "Side", kind: "text"},
          {key: "model_served", name: "Model served", kind: "text"},
          {key: "n_answered", name: "Answered", kind: "num", digits: 0},
          {key: "bin", name: "Bin", kind: "num", digits: 0},
          {key: "lo", name: "Lo", kind: "num", digits: 1},
          {key: "hi", name: "Hi", kind: "num", digits: 1},
          {key: "count", name: "Count", kind: "num", digits: 0},
          {key: "share", name: "Share", kind: "num", digits: 3},
        ]},
        rows: driftModelBinRows(h).map(r => ({...ident, ...r})),
      };
    }

    // Every table the drift view can show, by id, for what it holds.
    function driftTables(d, opts) {
      const report = d && d.report ? d.report : {};
      const hist = driftOpts(d, opts).hist;
      const out = {};
      const add = t => { out[t.spec.id] = t; };
      add(driftQuestionsTable(report));
      (report.questions || []).forEach((q, index) => {
        const context = driftQuestionContext(q, index);
        const h = driftHistFor(hist, q.question_id);
        add(driftBinsTable(q, h, context));
        if (hasDriftModelSplit(h)) add(driftModelBinsTable(q, h, context));
        add(driftMetricsTable(q, context));
      });
      return out;
    }

    function driftBinTip(side, r, n) {
      // The edges as the PSI uses them (0.30000000000000004 is the third): a score of 0.3 is below it.
      const range = `[${String(r.lo)}, ${String(r.hi)}${r.closed ? "]" : ")"}`;
      const count = side === "reference" ? r.ref_count : r.cur_count;
      const share = side === "reference" ? r.ref_share : r.cur_share;
      return `${side}, bin ${range}\n${fmtNum(count, 0)} of ${fmtNum(n, 0)} answered (${fmtNum(share === null ? NaN : share * 100, 1)}%)\nPSI term ${fmtNum(r.psi_term, 4)}`;
    }

    // Both sides' share of answered records per bin, reference left and current right in each bin.
    // A bin a side has no record in has no bar of that side (its row in the table says 0).
    function driftHistogramHtml(q, h, details) {
      const W = 460, ml = 52, mr = 14, mt = 12, ph = 200, H = mt + ph + 40;
      const rows = driftBinRows(h);
      const shares = rows.flatMap(r => [r.ref_share, r.cur_share]).filter(v => typeof v === "number" && Number.isFinite(v));
      const top = niceMax(Math.max(0.05, ...shares), 5);
      const x = scaleLinear(0, 1, ml, W - mr), y = scaleLinear(0, top, mt + ph, mt);
      const noul = q.primitive === "noul";
      let body = svgAxes({x, y, xTicks: niceTicks(0, 1, 5), yTicks: niceTicks(0, top, 5), left: ml, right: W - mr, top: mt, bottom: mt + ph,
        digits: 1, yDigits: tickDigits(niceTicks(0, top, 5)), xName: noul ? "p (true)" : "top-class probability", yName: "share of answered"});
      [["reference", "ref", "ser-1", 0], ["current", "cur", "ser-2", 1]].forEach(([side, key, cls, half]) => {
        const n = h[key] ? h[key].n_answered : 0;
        if (!(n > 0)) return;
        body += svgBars(rows.filter(r => r[key + "_count"] > 0).map(r => {
          const mid = (finite(r.lo) + finite(r.hi)) / 2;
          return {x0: x(half ? mid : finite(r.lo)), x1: x(half ? finite(r.hi) : mid), y0: y(0), y1: y(r[key + "_share"]), tip: driftBinTip(side, r, n)};
        }), cls);
      });
      return svgFrame({w: W, h: H, details, title: "Score distribution of " + q.question_id,
        desc: `Share of each side's answered records in ${rows.length} equal-width bins of ${noul ? "p" : "the top-class probability"}, reference and current.`}, body);
    }

    // p10 to p90 as a bar, p50 as a tick and the mean as a diamond, one lane per side.
    function driftQuantilesHtml(q, details) {
      const W = 460, ml = 76, mr = 14, mt = 8, lane = 30, H = mt + lane * 2 + 40;
      const x = scaleLinear(0, 1, ml, W - mr);
      let body = svgAxes({x, y: () => 0, xTicks: niceTicks(0, 1, 5), yTicks: [], left: ml, right: W - mr, top: mt, bottom: mt + lane * 2,
        digits: 1, xName: q.primitive === "noul" ? "p (true)" : "top-class probability", yName: ""});
      [["reference", "ref", q.quantiles_ref, "ser-1"], ["current", "cur", q.quantiles_cur, "ser-2"]].forEach(([side, key, qs, cls], i) => {
        const mid = mt + lane * i + lane / 2;
        body += `<text x="${px(ml - 6)}" y="${px(mid + 3)}" text-anchor="end">${esc(side)}</text>`;
        const v = k => sideStat(q, key, qs ? qs[k] : null);
        if (v("p50") === null) {
          body += `<text class="axis-name" x="${px(ml + 8)}" y="${px(mid + 3)}">No answered records</text>`;
          return;
        }
        const tip = `${side}: p10 ${fmtNum(v("p10"))}, p50 ${fmtNum(v("p50"))}, p90 ${fmtNum(v("p90"))}, mean ${fmtNum(v("mean"))}`;
        body += svgBars([{x0: x(finite(v("p10"))), x1: x(finite(v("p90"))), y0: mid + 6, y1: mid - 6, tip}], cls);
        body += svgLine([{x: x(finite(v("p50"))), y: mid - 10}, {x: x(finite(v("p50"))), y: mid + 10}], cls, false);
        body += svgDots([{x: x(finite(v("mean"))), y: mid, tip}], cls, "diamond");
      });
      return svgFrame({w: W, h: H, details, title: "Score quantiles of " + q.question_id,
        desc: "The 10th to 90th percentile of each side's scores as a bar, the median as a tick and the mean as a diamond."}, body);
    }

    function driftModelBinTip(label, lo, hi, closed, count, n, share) {
      const range = `[${String(lo)}, ${String(hi)}${closed ? "]" : ")"}`;
      return `${label}, bin ${range}\n${fmtNum(count, 0)} of ${fmtNum(n, 0)} answered (${fmtNum(share === null ? NaN : share * 100, 1)}%)`;
    }

    // Stacked shared-scale histogram lanes, one per model_served for a split side ("cur" or "ref").
    // For current models, when the reference side has answered records, pooled reference bars sit
    // on the left half of each bin so a shifted model stands out directly against reference.
    function driftModelHistogramHtml(q, h, sideKey, details) {
      const allModels = driftModelGroups(h, sideKey);
      const models = allModels.slice(0, laneLimit());
      const edges = Array.isArray(h.edges) ? h.edges : [];
      const refCounts = h.ref && Array.isArray(h.ref.counts) ? h.ref.counts : [];
      const refN = h.ref && typeof h.ref.n_answered === "number" ? h.ref.n_answered : 0;
      const compareRef = sideKey === "cur" && refN > 0;
      const shares = [];
      if (compareRef) refCounts.forEach(c => { if (typeof c === "number" && c > 0) shares.push(c / refN); });
      models.forEach(m => {
        const n = typeof m.n_answered === "number" ? m.n_answered : 0;
        if (!(n > 0)) return;
        (m.counts || []).forEach(c => { if (typeof c === "number" && c > 0) shares.push(c / n); });
      });
      const top = niceMax(Math.max(0.05, ...shares), 5);
      const yDigits = tickDigits([0, top]);
      const W = 460, ml = 52, mr = 14, mt = 20, laneH = 68, laneGap = 28, mb = 36;
      const H = mt + models.length * laneH + Math.max(0, models.length - 1) * laneGap + mb;
      const x = scaleLinear(0, 1, ml, W - mr);
      const xTicks = niceTicks(0, 1, 5);
      const noul = q.primitive === "noul";
      const sideLabel = sideKey === "cur" ? "current" : "reference";
      const cls = sideKey === "cur" ? "ser-2" : "ser-1";
      let body = "";
      models.forEach((m, li) => {
        const laneTop = mt + li * (laneH + laneGap);
        const laneBottom = laneTop + laneH;
        const y = scaleLinear(0, top, laneBottom, laneTop);
        const n = typeof m.n_answered === "number" ? m.n_answered : 0;
        body += `<text class="axis-name" x="${px(ml)}" y="${px(laneTop - 5)}">${esc(laneName(m.model_served, 42))} (n=${esc(fmtNum(n, 0))})</text>`;
        xTicks.forEach(t => {
          const tx = px(x(t));
          body += `<line class="grid" x1="${tx}" y1="${px(laneTop)}" x2="${tx}" y2="${px(laneBottom)}" />`;
        });
        body += `<line class="grid" x1="${px(ml)}" y1="${px(laneTop)}" x2="${px(W - mr)}" y2="${px(laneTop)}" />`;
        body += `<line class="axis" x1="${px(ml)}" y1="${px(laneBottom)}" x2="${px(W - mr)}" y2="${px(laneBottom)}" />`;
        body += `<line class="axis" x1="${px(ml)}" y1="${px(laneTop)}" x2="${px(ml)}" y2="${px(laneBottom)}" />`;
        body += `<text x="${px(ml - 6)}" y="${px(laneTop + 3)}" text-anchor="end">${esc(fmtNum(top, yDigits))}</text>`;
        body += `<text x="${px(ml - 6)}" y="${px(laneBottom + 3)}" text-anchor="end">${esc(fmtNum(0, yDigits))}</text>`;
        if (compareRef) {
          const refBars = [];
          edges.slice(0, -1).forEach((lo, i) => {
            const c = refCounts[i];
            if (!(c > 0)) return;
            const hi = edges[i + 1], mid = (finite(lo) + finite(hi)) / 2, share = c / refN;
            refBars.push({x0: x(finite(lo)), x1: x(mid), y0: y(0), y1: y(share),
              tip: driftModelBinTip("reference (pooled)", lo, hi, i === edges.length - 2, c, refN, share)});
          });
          body += svgBars(refBars, "ser-1");
        }
        if (n > 0) {
          const mBars = [];
          const counts = Array.isArray(m.counts) ? m.counts : [];
          edges.slice(0, -1).forEach((lo, i) => {
            const c = counts[i];
            if (!(c > 0)) return;
            const hi = edges[i + 1], mid = (finite(lo) + finite(hi)) / 2, share = c / n;
            mBars.push({x0: x(compareRef ? mid : finite(lo)), x1: x(finite(hi)), y0: y(0), y1: y(share),
              tip: driftModelBinTip(m.model_served + " (" + sideLabel + ")", lo, hi, i === edges.length - 2, c, n, share)});
          });
          body += svgBars(mBars, cls);
        }
      });
      const axisY = H - mb;
      xTicks.forEach(t => {
        const tx = px(x(t));
        body += `<text x="${tx}" y="${px(axisY + 14)}" text-anchor="middle">${esc(fmtNum(t, 1))}</text>`;
      });
      body += `<text class="axis-name" x="${px((ml + W - mr) / 2)}" y="${px(H - 4)}" text-anchor="middle">${esc(noul ? "p (true)" : "top-class probability")}</text>`;
      const titlePrefix = sideKey === "cur" ? "Current score distribution by served model of " : "Reference score distribution by served model of ";
      return svgFrame({w: W, h: H, details, title: titlePrefix + q.question_id,
        desc: `Per-model ${sideLabel} score distribution across ${Math.max(0, edges.length - 1)} equal-width bins on a shared y-scale; pooled PSI and status remain on the question summary.`}, body);
    }

    // Per-model breakdown figures, drawn only when a side holds more than one model_served.
    function driftModelChartsHtml(q, h, ids) {
      if (!hasDriftModelSplit(h)) return "";
      const figs = [];
      const curModels = driftModelGroups(h, "cur");
      const refModels = driftModelGroups(h, "ref");
      const refN = h.ref && typeof h.ref.n_answered === "number" ? h.ref.n_answered : 0;
      if (curModels.length > 1) {
        const legend = svgLegend(refN > 0
          ? [{name: "reference (pooled, left)", cls: "ser-1", shape: "square", noLine: true},
             {name: "served model (current, right)", cls: "ser-2", shape: "square", noLine: true}]
          : [{name: "served model (current)", cls: "ser-2", shape: "square", noLine: true}]);
        figs.push(`<div>${chartFigure({legend, svg: driftModelHistogramHtml(q, h, "cur", ids.modelBins),
          caption: `Current window split across ${curModels.length} served models on one shared y-scale${refN > 0 ? ", each beside the pooled reference distribution" : ""}.${laneLimitNote(curModels.length, "models")} Histogram counts and shares only; official PSI and status stay on the pooled question distribution. The same values are in the Score bins by served model table.`})}</div>`);
      }
      if (refModels.length > 1) {
        const legend = svgLegend([{name: "served model (reference)", cls: "ser-1", shape: "square", noLine: true}]);
        figs.push(`<div>${chartFigure({legend, svg: driftModelHistogramHtml(q, h, "ref", ids.modelBins),
          caption: `Reference window split across ${refModels.length} served models on one shared y-scale.${laneLimitNote(refModels.length, "models")} Histogram counts and shares only; official PSI and status stay on the pooled question distribution. The same values are in the Score bins by served model table.`})}</div>`);
      }
      return figs.length > 1 ? `<div class="panel-block grid-2">${figs.join("")}</div>` : `<div class="panel-block">${figs[0]}</div>`;
    }

    // The distribution section of a question's card: both charts, or why there are none.
    function driftChartsHtml(q, h, ids) {
      if (!h) return `<div class="sub">No distribution for this question in the response.</div>`;
      if (!(q.n_ref_answered > 0) && !(q.n_cur_answered > 0)) return `<div class="sub">Neither side has an answered record.</div>`;
      const choiceNote = q.primitive === "noul" ? "" : " The top-class probability of K options is at least 1/K, so the bins below it are empty by construction.";
      const legend = svgLegend([
        {name: "reference (left in each bin)", cls: "ser-1", shape: "square", noLine: true},
        {name: "current (right in each bin)", cls: "ser-2", shape: "square", noLine: true},
      ]);
      const qLegend = svgLegend([
        {name: "p10 to p90", cls: "ser-1", shape: "square", noLine: true},
        {name: "p50", cls: "ser-1"},
        {name: "mean", cls: "ser-1", shape: "diamond", noLine: true},
      ]);
      return `
            <div class="grid-2">
              <div>${chartFigure({legend, svg: driftHistogramHtml(q, h, ids.bins),
                caption: `Share of each side's answered records per bin (half-open bins, the last one closed, as the PSI counts them); a bin a side has no record in has no bar of that side. The table rounds the edges to one place; tooltips and exports give them exactly. Models pooled per question, as the report.${choiceNote} The same values, with each bin's PSI term, are in the Score bins table.`})}</div>
              <div>${chartFigure({legend: qLegend, svg: driftQuantilesHtml(q, ids.metrics),
                caption: "The report's quantiles of each side's answered scores; the same values are in the Reference and current table."})}</div>
            </div>`;
    }

    function renderDrift(d, dq, opts) {
      const all = d.questions || [];
      if (all.length === 0) {
        return `<div class="card">No canary drift records found.</div>`;
      }
      const tstate = (opts && opts.tstate) || {};
      const hist = opts ? opts.hist : undefined;
      const qs = dq ? all.filter(q => q.question_id === dq) : all;
      const sm = d.summary || {};
      const summary = `<div class="sub" style="margin:0 0 12px">Every question in the report: ${Number(sm.ok)} OK · ${Number(sm.warn)} WARN · ${Number(sm.critical)} CRITICAL.</div>`;
      const picker = questionPickerHtml("drift-question", all, dq, "All drift questions");
      const qt = driftQuestionsTable(d);
      const overview = `<div class="card">${tableHtml(qt.spec, qt.rows, tstate)}<div class="calib-note">${esc(psiTestText(d.psi_test))} Show opens one question; the picker above does the same.</div></div>`;
      if (dq && !qs.length) return picker + summary + overview + questionMissingHtml(dq, "drift report");
      return picker + summary + overview + qs.map((q, index) => {
        const badgeCls = driftStatusClass(q.status);
        const alertsHtml = (q.alerts || []).map(a => `<div style="margin:4px 0;"><span class="badge ${badgeCls}">${esc(q.status)}</span> ${esc(a)}</div>`).join('')
          + (q.notes || []).map(n => `<div class="sub" style="margin:4px 0;">${esc(n)}</div>`).join('');
        const psiP = (q.psi_p_value === null || q.psi_p_value === undefined) ? 'N/A' : q.psi_p_value.toFixed(3);
        const h = hist === undefined || hist === null ? undefined : driftHistFor(hist, q.question_id);
        const ids = {bins: "drift-bins-table-" + index, metrics: "drift-metrics-table-" + index, modelBins: "drift-model-bins-table-" + index};
        const context = driftQuestionContext(q, dq ? all.indexOf(q) : index);
        const bins = driftBinsTable(q, h || null, context), metrics = driftMetricsTable(q, context);
        const modelSplit = h && hasDriftModelSplit(h);
        const modelBins = modelSplit ? driftModelBinsTable(q, h, context) : null;
        const charts = h === undefined ? `<div class="sub">Distribution not loaded.</div>` : driftChartsHtml(q, h, ids);
        const modelCharts = h ? driftModelChartsHtml(q, h, ids) : "";
        const modelTableHtml = modelBins ? `<div class="panel-block scroll-table">${tableHtml({...modelBins.spec, allRows: true, domId: ids.modelBins}, modelBins.rows, tstate)}</div>` : "";
        return `
          <div class="card">
            <h3${dq ? ' tabindex="-1"' : ''}>Drift Monitor: <span class="badge badge-info badge-id">${esc(q.question_id)}</span> (${esc(q.primitive)}, ref n=${q.n_ref} vs cur n=${q.n_cur})
              · <span class="badge ${badgeCls}">${esc(q.status)}</span>
            </h3>
            ${driftLinksHtml(q)}
            <div style="margin-bottom:12px;">${alertsHtml}</div>
            <div class="grid-4">
              <div>
                <div class="sub">Population Stability Index (PSI) &amp; JSD on ${esc(d.distribution || 'unknown')} probabilities</div>
                <div class="kpi">PSI = ${q.psi.toFixed(4)}</div>
                <span class="sub">permutation p = ${psiP} (answered n=${q.n_ref_answered} vs ${q.n_cur_answered}) · JS Divergence: ${q.js_divergence.toFixed(4)}</span>
              </div>
              <div>
                <div class="sub">Served Model Lineage (Ref → Cur)</div>
                <div class="kpi">${esc(q.ref_models.join(','))} → ${esc(q.cur_models.join(','))}</div>
                <span class="badge ${q.model_drift_detected ? 'badge-err' : 'badge-ok'}">
                  ${q.model_drift_detected ? `Model Drift (${q.model_mismatch_count_cur} mismatches)` : 'Lineage Stable'}
                </span>
              </div>
              <div>
                <div class="sub">Median Probability (p50) &amp; Latency Shift</div>
                <div class="kpi">${fmtNum(sideStat(q, "ref", q.quantiles_ref.p50), 3)} → ${fmtNum(sideStat(q, "cur", q.quantiles_cur.p50), 3)}</div>
                <span class="sub">p95 Latency: ${esc(fmtMs(q.latency_ref.p95_ms))} → ${esc(fmtMs(q.latency_cur.p95_ms))}</span>
              </div>
              <div>
                <div class="sub">Escalation Rate under the policy file (Ref → Cur)</div>
                <div class="kpi">${fmtRate(q.escalation_rate_ref)} → ${fmtRate(q.escalation_rate_cur)}</div>
                <span class="sub">${q.escalation_rate_ref === null || q.escalation_rate_ref === undefined ? 'No policy for this group' : 'Share of answers the policy sends to System 2'}</span>
              </div>
            </div>
            <div class="panel-block">${charts}</div>
            ${modelCharts}
            <div class="panel-block">${tableHtml({...bins.spec, domId: ids.bins, allRows: true}, bins.rows, tstate)}</div>
            ${modelTableHtml}
            <div class="panel-block">${tableHtml({...metrics.spec, domId: ids.metrics, allRows: true}, metrics.rows, tstate)}</div>
          </div>
        `;
      }).join('');
    }

    // After Show, the button that had the focus is re-rendered away: the chosen question's card
    // takes it (its heading, focusable by script only) and is scrolled to just below the sticky
    // filter bar, which would cover it at the top of the page.
    function focusDriftCard() {
      focusChosenCard("drift-container");
    }

    // The same for any view whose Show opens one card (`containerId` is the page's own id).
    function focusChosenCard(containerId) {
      const h = document.querySelector("#" + containerId + " .card h3[tabindex]");
      if (!h) return;
      h.focus({preventScroll: true});
      const bar = document.getElementById("filter-bar");
      const top = h.getBoundingClientRect().top + window.scrollY - (bar ? bar.offsetHeight : 0) - 12;
      window.scrollTo({top: Math.max(0, top)});
    }

