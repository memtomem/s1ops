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
      return unreadOutcome(d, uiText("Drift", "드리프트"));
    }

    // The renderer's options for a kept /api/drift/histograms response: the one place its keys are
    // read, for the loader, a re-render and the table actions alike. `unread` is the policy file
    // the report was computed without, if any: its escalation rates are then unknown, not absent.
    function driftOpts(d, base) {
      return {...(base || {}), hist: d && d.histograms ? d.histograms : null, unread: unreadFiles(d, "policy")};
    }

    // The export's column saying the policy file was not read, only in a table of such a report:
    // a null escalation rate there is not "no policy for this group".
    function driftUnreadColumn(unread) {
      return unread && unread.length ? [{key: "policy_file", name: "policy_file", kind: "text", exportOnly: true}] : [];
    }

    // A latency as served (milliseconds, 0 included); "N/A" when there is none.
    function fmtMs(v) {
      return typeof v === "number" && Number.isFinite(v) ? String(v) + " ms" : uiText("N/A", "해당 없음");
    }

    // PSI and JSD compare the two sides: with no answered record on one, nothing was measured, and the
    // report's 0 is a placeholder.
    function shiftStat(q, value) {
      return q.n_ref_answered > 0 && q.n_cur_answered > 0 ? value : null;
    }

    // A side's statistic of its answered records, or null when it has none: the report serves
    // zeros for the quantiles and entropy of an empty side, which are not measurements.
    function sideStat(q, side, value) {
      const n = side === "ref" ? q.n_ref_answered : q.n_cur_answered;
      return typeof n === "number" && n > 0 ? value : null;
    }

    // Whether the served models changed, as the report says: null when a side has no answered record,
    // which names no model, so nothing was compared (the report's flag is then of a list and an empty one).
    function modelChange(q) {
      return q.n_ref_answered > 0 && q.n_cur_answered > 0 ? Boolean(q.model_drift_detected) : null;
    }

    // The models a side's answered records name, or the word for none.
    function sideModels(models) {
      return Array.isArray(models) && models.length ? esc(models.join(",")) : uiText("none", "없음");
    }

    function lineageBadge(q) {
      const changed = modelChange(q);
      if (changed === null) return `<span class="badge badge-none">${uiText("Not compared: a side has no answered record", "비교 불가 · 응답 기록이 없는 쪽이 있음")}</span>`;
      return `<span class="badge ${changed ? "badge-err" : "badge-ok"}">
                  ${changed ? uiText("Model Drift ({0} mismatches)", "모델 변경 (불일치 {0}건)", esc(q.model_mismatch_count_cur)) : uiText("Lineage Stable", "동일 모델")}
                </span>`;
    }

    // What stands under the two escalation rates. A rate is null for a side without an answered record, and
    // for one no policy covers (a policy is of one model, so one side may have one and the other none): each
    // is said of its own side. A policy file that was not read says nothing of coverage.
    function escalationNote(q, unread) {
      const sides = [
        {answered: q.n_ref_answered > 0, rate: q.escalation_rate_ref,
          empty: uiText("The reference side has no answered record", "기준 쪽에 응답 기록이 없음"),
          uncovered: uiText("No policy covers the reference records", "기준 기록에 적용되는 정책이 없음")},
        {answered: q.n_cur_answered > 0, rate: q.escalation_rate_cur,
          empty: uiText("The current side has no answered record", "현재 쪽에 응답 기록이 없음"),
          uncovered: uiText("No policy covers the current records", "현재 기록에 적용되는 정책이 없음")},
      ];
      const answered = sides.filter(s => s.answered);
      const empty = answered.length ? sides.filter(s => !s.answered).map(s => s.empty)
        : [uiText("Neither side has an answered record", "양쪽 모두 응답 기록이 없음")];
      if (unread.length) return [uiText("Policy file not read", "정책 파일을 읽지 못함")].concat(empty).join(" · ");
      const uncovered = answered.filter(s => s.rate === null || s.rate === undefined);
      const policy = uncovered.length && uncovered.length === answered.length
        ? [uiText("No policy for this group", "그룹 정책 없음")] : uncovered.map(s => s.uncovered);
      const parts = policy.concat(empty);
      return parts.length ? parts.join(" · ") : uiText("Share of answers the policy sends to System 2", "정책에 따라 System 2로 이관하는 응답 비율");
    }

    // A drift question's status badge class, from its served status.
    function driftStatusClass(status) {
      return status === 'CRITICAL' ? 'badge-err' : (status === 'WARN' ? 'badge-warn' : 'badge-ok');
    }

    // A side's name as the page shows it; "reference" / "current" stay the keys in rows and exports.
    function driftSideName(side) {
      return side === "reference" ? uiText("reference", "기준") : uiText("current", "현재");
    }

    // The report's PSI test by name; a method this page does not know keeps its served name.
    function psiMethodName(method) {
      return method === "permutation-by-bin-counts" ? uiText(method, "구간별 건수 순열") : String(method);
    }

    function driftSeverity(status) {
      return status === "CRITICAL" ? 2 : (status === "WARN" ? 1 : (status === "OK" ? 0 : -1));
    }

    // The report's PSI test settings as plain text (the caller escapes it).
    function psiTestText(t) {
      if (!t || t.method === "none") return uiText("PSI test off: a PSI over its threshold alerts on its own.", "PSI 검정 꺼짐. 기준을 넘으면 바로 경보를 표시합니다.");
      return uiText("PSI test: ", "PSI 검정 · ") + psiMethodName(t.method) + ", " + fmtNum(t.resamples, 0) + uiText(" resamples (seed ", "회 재표집 (시드 ") + fmtNum(t.seed, 0) + uiText("); WARN needs PSI ≥ 0.10 and p < ", "). 경고 기준 PSI ≥ 0.10 및 p < ") +
        fmtNum(t.alpha_warn, 2) + uiText(", CRITICAL PSI ≥ 0.25 and p < ", ", 심각 기준 PSI ≥ 0.25 및 p < ") + fmtNum(t.alpha_critical, 2) + ".";
    }

    // The report's KS rule as plain text; nothing for a report without one (s1ops 0.25.0 or earlier).
    function ksTestText(t) {
      if (!t) return "";
      if (!t.alerts) return uiText(" The KS test is shown and does not alert.", " KS 검정은 표시만 하고 경보를 내지 않습니다.");
      return uiText(" Where PSI does not alert, a KS D ≥ {0} with p < {1} is a WARN.", " PSI 경보가 없어도 KS D ≥ {0} 및 p < {1}이면 경고합니다.", fmtNum(t.min_statistic, 2), fmtNum(t.alpha, 2));
    }

    // Every question of the report, most severe first (then the report's order, by question id).
    function driftQuestionsTable(d, unread) {
      const rows = (d.questions || []).map((q, i) => ({
        ...(unread && unread.length ? {policy_file: "not read"} : {}),
        i, severity: driftSeverity(q.status), status: q.status, question_id: q.question_id, primitive: q.primitive,
        n_ref: q.n_ref, n_cur: q.n_cur, n_ref_answered: q.n_ref_answered, n_cur_answered: q.n_cur_answered,
        psi: shiftStat(q, q.psi), psi_p_value: q.psi_p_value, js_divergence: shiftStat(q, q.js_divergence),
        ks_statistic: q.ks_statistic === undefined ? null : q.ks_statistic, ks_p_value: q.ks_p_value === undefined ? null : q.ks_p_value,
        failure_rate_ref: q.failure_rate_ref, failure_rate_cur: q.failure_rate_cur,
        escalation_rate_ref: q.escalation_rate_ref, escalation_rate_cur: q.escalation_rate_cur,
        p50_ref: sideStat(q, "ref", q.quantiles_ref && q.quantiles_ref.p50),
        p50_cur: sideStat(q, "cur", q.quantiles_cur && q.quantiles_cur.p50),
        p95_ms_ref: q.latency_ref ? q.latency_ref.p95_ms : null, p95_ms_cur: q.latency_cur ? q.latency_cur.p95_ms : null,
        model_changed: modelChange(q) === null ? null : modelChange(q) ? "yes" : "no", model_mismatch_count_cur: q.model_mismatch_count_cur,
        alerts: (q.alerts || []).length, notes: (q.notes || []).length,
      })).sort((a, b) => b.severity - a.severity || a.i - b.i);
      return {
        spec: {id: "drift:questions", caption: uiText("Questions, most severe first", "심각도순 질문"), file: "drift-questions", columns: [
          {key: "status", name: uiText("Status", "상태"), kind: "text", sortBy: "severity"},
          {key: "severity", name: "severity", kind: "num", digits: 0, exportOnly: true},
          {key: "question_id", name: uiText("Question ID", "질문 ID"), kind: "text"},
          {key: "show", name: uiText("Show", "보기"), kind: "button", act: "drift-show", text: uiText("Show", "보기"), labelKey: "question_id", data: {qid: "question_id"}},
          {key: "primitive", name: uiText("Primitive", "예측 방식"), kind: "text"},
          {key: "n_ref", name: uiText("n ref", "기준 표본"), kind: "num", digits: 0},
          {key: "n_cur", name: uiText("n cur", "현재 표본"), kind: "num", digits: 0},
          {key: "n_ref_answered", name: uiText("Answered ref", "기준 응답"), kind: "num", digits: 0},
          {key: "n_cur_answered", name: uiText("Answered cur", "현재 응답"), kind: "num", digits: 0},
          {key: "psi", name: "PSI", kind: "num", digits: 4},
          {key: "psi_p_value", name: "PSI p", kind: "num", digits: 3},
          // Six places, as D is reported and compared: at four, 0.049988 would read as the limit it is under.
          {key: "ks_statistic", name: "KS D", kind: "num", digits: 6},
          {key: "ks_p_value", name: "KS p", kind: "p", digits: 6},
          {key: "js_divergence", name: "JSD", kind: "num", digits: 4},
          {key: "failure_rate_ref", name: uiText("Failure ref", "기준 실패"), kind: "num", digits: 3},
          {key: "failure_rate_cur", name: uiText("Failure cur", "현재 실패"), kind: "num", digits: 3},
          {key: "escalation_rate_ref", name: uiText("Escalation ref", "기준 이관"), kind: "num", digits: 3},
          {key: "escalation_rate_cur", name: uiText("Escalation cur", "현재 이관"), kind: "num", digits: 3},
          {key: "p50_ref", name: uiText("p50 ref", "기준 p50"), kind: "num", digits: 3},
          {key: "p50_cur", name: uiText("p50 cur", "현재 p50"), kind: "num", digits: 3},
          {key: "p95_ms_ref", name: uiText("p95 ms ref", "기준 p95 (ms)"), kind: "num", digits: 2},
          {key: "p95_ms_cur", name: uiText("p95 ms cur", "현재 p95 (ms)"), kind: "num", digits: 2},
          {key: "model_changed", name: uiText("Model changed", "모델 변경"), kind: "text", labels: yesNoLabels()},
          {key: "model_mismatch_count_cur", name: uiText("Requested ≠ served", "요청과 응답 모델 불일치"), kind: "num", digits: 0},
          {key: "alerts", name: uiText("Alerts", "경보"), kind: "num", digits: 0},
          {key: "notes", name: uiText("Notes", "참고"), kind: "num", digits: 0},
          ...driftUnreadColumn(unread),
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
      return uiText("question ", "질문 ") + (index + 1) + ": " + q.question_id;
    }

    function driftBinsTable(q, h, context) {
      const ident = {question_id: q.question_id, primitive: q.primitive};
      return {
        spec: {id: "drift:bins:" + q.question_id, context, caption: uiText("Score bins, reference and current", "기준 및 현재 점수 구간"), file: "drift-bins-" + fileSafe(q.question_id), columns: [
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
          {key: "bin", name: uiText("Bin", "구간"), kind: "num", digits: 0},
          {key: "lo", name: uiText("Lo", "하한"), kind: "num", digits: 1},
          {key: "hi", name: uiText("Hi", "상한"), kind: "num", digits: 1},
          {key: "ref_count", name: uiText("Ref count", "기준 건수"), kind: "num", digits: 0},
          {key: "ref_share", name: uiText("Ref share", "기준 비율"), kind: "num", digits: 3},
          {key: "cur_count", name: uiText("Cur count", "현재 건수"), kind: "num", digits: 0},
          {key: "cur_share", name: uiText("Cur share", "현재 비율"), kind: "num", digits: 3},
          {key: "psi_term", name: uiText("PSI term", "PSI 기여도"), kind: "num", digits: 4},
        ]},
        rows: h ? driftBinRows(h).map(r => ({...ident, ...r})) : [],
      };
    }

    // Reference against current for every per-side statistic a raw comparison serves (its expected accuracy is null).
    function driftMetricsTable(q, context, unread) {
      const qr = q.quantiles_ref || {}, qc = q.quantiles_cur || {}, lr = q.latency_ref || {}, lc = q.latency_cur || {};
      const diff = (a, b) => typeof a === "number" && typeof b === "number" ? b - a : null;
      const row = (metric, ref, cur, digits, change) => ({...(unread && unread.length ? {policy_file: "not read"} : {}), question_id: q.question_id, metric, ref, cur, digits,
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
        spec: {id: "drift:metrics:" + q.question_id, context, caption: uiText("Reference and current", "기준과 현재"), file: "drift-metrics-" + fileSafe(q.question_id), columns: [
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "metric", name: uiText("Statistic", "통계량"), kind: "text", labels: {
              "records": "기록",
              "answered": "응답",
              "failure rate": "실패율",
              "escalation rate": "이관율",
              "score p10": "점수 p10",
              "score p50": "점수 p50",
              "score p90": "점수 p90",
              "score mean": "평균 점수",
              "mean entropy (bits)": "평균 엔트로피 (비트)",
              "latency p50 (ms)": "지연 시간 p50 (ms)",
              "latency p95 (ms)": "지연 시간 p95 (ms)",
              "latency mean (ms)": "평균 지연 시간 (ms)"
            }},
          {key: "ref", name: uiText("Reference", "기준 데이터"), kind: "num", digitsKey: "digits"},
          {key: "cur", name: uiText("Current", "현재"), kind: "num", digitsKey: "digits"},
          {key: "change", name: uiText("Change (cur − ref)", "변화 (현재 − 기준)"), kind: "num", digitsKey: "digits"},
          ...driftUnreadColumn(unread),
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
        spec: {id: "drift:model-bins:" + q.question_id, context, caption: uiText("Score bins by served model", "응답 모델별 점수 구간"), file: "drift-model-bins-" + fileSafe(q.question_id), columns: [
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
          {key: "side", name: uiText("Side", "구분"), kind: "text", labels: {current: "현재", reference: "기준 데이터"}},
          {key: "model_served", name: uiText("Model served", "응답 모델"), kind: "text"},
          {key: "n_answered", name: uiText("Answered", "응답"), kind: "num", digits: 0},
          {key: "bin", name: uiText("Bin", "구간"), kind: "num", digits: 0},
          {key: "lo", name: uiText("Lo", "하한"), kind: "num", digits: 1},
          {key: "hi", name: uiText("Hi", "상한"), kind: "num", digits: 1},
          {key: "count", name: uiText("Count", "건수"), kind: "num", digits: 0},
          {key: "share", name: uiText("Share", "비율"), kind: "num", digits: 3},
        ]},
        rows: driftModelBinRows(h).map(r => ({...ident, ...r})),
      };
    }

    // With no question chosen, a report of more questions than this is listed, not opened: each card
    // holds two charts and two tables, or more.
    function driftCardLimit() {
      return 6;
    }

    // The questions whose cards are open: the chosen one (none when the report lacks it); else every
    // question while they are few, and none (the questions table is the list) when they are many.
    function driftOpenQuestions(all, dq) {
      if (dq) return all.filter(q => q.question_id === dq);
      return all.length > driftCardLimit() ? [] : all;
    }

    // Every table the drift view shows with `dq` chosen ("" for none), by id, for what it holds.
    function driftTables(d, opts, dq) {
      const report = d && d.report ? d.report : {};
      const {hist, unread} = driftOpts(d, opts);
      const out = {};
      const add = t => { out[t.spec.id] = t; };
      add(driftQuestionsTable(report, unread));
      const all = report.questions || [];
      driftOpenQuestions(all, dq).forEach(q => {
        const context = driftQuestionContext(q, all.indexOf(q));
        const h = driftHistFor(hist, q.question_id);
        add(driftBinsTable(q, h, context));
        if (hasDriftModelSplit(h)) add(driftModelBinsTable(q, h, context));
        add(driftMetricsTable(q, context, unread));
      });
      return out;
    }

    function driftBinTip(side, r, n) {
      // The edges as the PSI uses them (0.30000000000000004 is the third): a score of 0.3 is below it.
      const range = `[${String(r.lo)}, ${String(r.hi)}${r.closed ? "]" : ")"}`;
      const count = side === "reference" ? r.ref_count : r.cur_count;
      const share = side === "reference" ? r.ref_share : r.cur_share;
      return uiText("{0}, bin {1}\n{2} of {3} answered ({4}%)\nPSI term {5}", "{0}, 구간 {1}\n응답 {3}건 중 {2}건 ({4}%)\nPSI 기여도 {5}", driftSideName(side), range, fmtNum(count, 0), fmtNum(n, 0), fmtNum(share === null ? NaN : share * 100, 1), fmtNum(r.psi_term, 4));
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
        digits: 1, yDigits: tickDigits(niceTicks(0, top, 5)), xName: noul ? uiText("p (true)", "p (참)") : uiText("top-class probability", "최상위 분류 확률"), yName: uiText("share of answered", "응답 중 비율")});
      [["reference", "ref", "ser-1", 0], ["current", "cur", "ser-2", 1]].forEach(([side, key, cls, half]) => {
        const n = h[key] ? h[key].n_answered : 0;
        if (!(n > 0)) return;
        body += svgBars(rows.filter(r => r[key + "_count"] > 0).map(r => {
          const mid = (finite(r.lo) + finite(r.hi)) / 2;
          return {x0: x(half ? mid : finite(r.lo)), x1: x(half ? finite(r.hi) : mid), y0: y(0), y1: y(r[key + "_share"]), tip: driftBinTip(side, r, n)};
        }), cls);
      });
      return svgFrame({w: W, h: H, details, title: uiText("Score distribution of ", "점수 분포 ") + q.question_id,
        desc: uiText("Share of each side's answered records in {0} equal-width bins of {1}, reference and current.", "기준과 현재의 응답을 동일 너비 {0}개 구간으로 나눈 비율입니다 ({1}).", rows.length, noul ? "p" : uiText("the top-class probability", "최상위 분류 확률"))}, body);
    }

    // p10 to p90 as a bar, p50 as a tick and the mean as a diamond, one lane per side.
    function driftQuantilesHtml(q, details) {
      const W = 460, ml = 76, mr = 14, mt = 8, lane = 30, H = mt + lane * 2 + 40;
      const x = scaleLinear(0, 1, ml, W - mr);
      let body = svgAxes({x, y: () => 0, xTicks: niceTicks(0, 1, 5), yTicks: [], left: ml, right: W - mr, top: mt, bottom: mt + lane * 2,
        digits: 1, xName: q.primitive === "noul" ? uiText("p (true)", "p (참)") : uiText("top-class probability", "최상위 분류 확률"), yName: ""});
      [["reference", "ref", q.quantiles_ref, "ser-1"], ["current", "cur", q.quantiles_cur, "ser-2"]].forEach(([side, key, qs, cls], i) => {
        const mid = mt + lane * i + lane / 2;
        body += `<text x="${px(ml - 6)}" y="${px(mid + 3)}" text-anchor="end">${esc(driftSideName(side))}</text>`;
        const v = k => sideStat(q, key, qs ? qs[k] : null);
        if (v("p50") === null) {
          body += `<text class="axis-name" x="${px(ml + 8)}" y="${px(mid + 3)}">${uiText("No answered records", "응답 기록 없음")}</text>`;
          return;
        }
        const tip = uiText("{0}: p10 {1}, p50 {2}, p90 {3}, mean {4}", "{0} · p10 {1}, p50 {2}, p90 {3}, 평균 {4}", driftSideName(side), fmtNum(v("p10")), fmtNum(v("p50")), fmtNum(v("p90")), fmtNum(v("mean")));
        body += svgBars([{x0: x(finite(v("p10"))), x1: x(finite(v("p90"))), y0: mid + 6, y1: mid - 6, tip}], cls);
        body += svgLine([{x: x(finite(v("p50"))), y: mid - 10}, {x: x(finite(v("p50"))), y: mid + 10}], cls, false);
        body += svgDots([{x: x(finite(v("mean"))), y: mid, tip}], cls, "diamond");
      });
      return svgFrame({w: W, h: H, details, title: uiText("Score quantiles of ", "점수 분위수 ") + q.question_id,
        desc: uiText("The 10th to 90th percentile of each side's scores as a bar, the median as a tick and the mean as a diamond.", "막대는 10~90백분위, 눈금은 중앙값, 마름모는 평균입니다.")}, body);
    }

    function driftModelBinTip(label, lo, hi, closed, count, n, share) {
      const range = `[${String(lo)}, ${String(hi)}${closed ? "]" : ")"}`;
      return uiText("{0}, bin {1}\n{2} of {3} answered ({4}%)", "{0}, 구간 {1}\n응답 {3}건 중 {2}건 ({4}%)", label, range, fmtNum(count, 0), fmtNum(n, 0), fmtNum(share === null ? NaN : share * 100, 1));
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
      const sideLabel = driftSideName(sideKey === "cur" ? "current" : "reference");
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
              tip: driftModelBinTip(uiText("reference (pooled)", "기준 (전체)"), lo, hi, i === edges.length - 2, c, refN, share)});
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
      body += `<text class="axis-name" x="${px((ml + W - mr) / 2)}" y="${px(H - 4)}" text-anchor="middle">${esc(noul ? uiText("p (true)", "p (참)") : uiText("top-class probability", "최상위 분류 확률"))}</text>`;
      const titlePrefix = sideKey === "cur" ? uiText("Current score distribution by served model of ", "응답 모델별 현재 점수 분포 ") : uiText("Reference score distribution by served model of ", "응답 모델별 기준 점수 분포 ");
      return svgFrame({w: W, h: H, details, title: titlePrefix + q.question_id,
        desc: uiText("Per-model {0} score distribution across {1} equal-width bins on a shared y-scale; pooled PSI and status remain on the question summary.", "모델별 {0} 점수를 동일 너비 {1}개 구간과 공통 세로축으로 비교합니다. 전체 PSI와 상태는 질문 요약에 표시합니다.", sideLabel, Math.max(0, edges.length - 1))}, body);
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
          ? [{name: uiText("reference (pooled, left)", "기준 (전체, 왼쪽)"), cls: "ser-1", shape: "square", noLine: true},
             {name: uiText("served model (current, right)", "응답 모델 (현재, 오른쪽)"), cls: "ser-2", shape: "square", noLine: true}]
          : [{name: uiText("served model (current)", "응답 모델 (현재)"), cls: "ser-2", shape: "square", noLine: true}]);
        figs.push(`<div>${chartFigure({legend, svg: driftModelHistogramHtml(q, h, "cur", ids.modelBins),
          caption: uiText("Current window split across {0} served models on one shared y-scale{1}.{2} Histogram counts and shares only; official PSI and status stay on the pooled question distribution. The same values are in the Score bins by served model table.", "현재 응답 모델 {0}개의 분포를 공통 세로축에 {1}표시합니다.{2} 건수와 비율은 모델별 점수 구간 표에도 있습니다. PSI와 상태는 질문 전체 기준입니다.", curModels.length, refN > 0 ? uiText(", each beside the pooled reference distribution", "전체 기준 분포와 나란히 ") : "", laneLimitNote(curModels.length, "models"))})}</div>`);
      }
      if (refModels.length > 1) {
        const legend = svgLegend([{name: uiText("served model (reference)", "응답 모델 (기준)"), cls: "ser-1", shape: "square", noLine: true}]);
        figs.push(`<div>${chartFigure({legend, svg: driftModelHistogramHtml(q, h, "ref", ids.modelBins),
          caption: uiText("Reference window split across {0} served models on one shared y-scale.{1} Histogram counts and shares only; official PSI and status stay on the pooled question distribution. The same values are in the Score bins by served model table.", "기준 응답 모델 {0}개의 분포를 공통 세로축에 표시합니다.{1} 건수와 비율은 모델별 점수 구간 표에도 있습니다. PSI와 상태는 질문 전체 기준입니다.", refModels.length, laneLimitNote(refModels.length, "models"))})}</div>`);
      }
      return figs.length > 1 ? `<div class="panel-block grid-2">${figs.join("")}</div>` : `<div class="panel-block">${figs[0]}</div>`;
    }

    // The distribution section of a question's card: both charts, or why there are none.
    function driftChartsHtml(q, h, ids) {
      if (!h) return `<div class="sub">${uiText("No distribution for this question in the response.", "응답에 이 질문의 분포가 없습니다.")}</div>`;
      if (!(q.n_ref_answered > 0) && !(q.n_cur_answered > 0)) return `<div class="sub">${uiText("Neither side has an answered record.", "양쪽 모두 응답 기록이 없습니다.")}</div>`;
      const choiceNote = q.primitive === "noul" ? "" : uiText(" The top-class probability of K options is at least 1/K, so the bins below it are empty by construction.", " 선택지 K개의 최고 확률은 1/K 이상이므로 그 아래 구간은 비어 있습니다.");
      const legend = svgLegend([
        {name: uiText("reference (left in each bin)", "기준 데이터 (왼쪽)"), cls: "ser-1", shape: "square", noLine: true},
        {name: uiText("current (right in each bin)", "현재 데이터 (오른쪽)"), cls: "ser-2", shape: "square", noLine: true},
      ]);
      const qLegend = svgLegend([
        {name: uiText("p10 to p90", "p10~p90"), cls: "ser-1", shape: "square", noLine: true},
        {name: "p50", cls: "ser-1"},
        {name: uiText("mean", "평균"), cls: "ser-1", shape: "diamond", noLine: true},
      ]);
      return `
            <div class="grid-2">
              <div>${chartFigure({legend, svg: driftHistogramHtml(q, h, ids.bins),
                caption: uiText("Share of each side's answered records per bin (half-open bins, the last one closed, as the PSI counts them); a bin a side has no record in has no bar of that side. The table rounds the edges to one place; tooltips and exports give them exactly. Models pooled per question, as the report.{0} The same values, with each bin's PSI term, are in the Score bins table.", "구간별 응답 비율입니다. 마지막 구간만 상한을 포함하며 빈 구간은 막대가 없습니다. 표는 경계를 소수 첫째 자리로 반올림합니다. 도구 설명과 내보내기는 원래 값을 사용합니다. 질문별로 모델을 합산합니다.{0} 점수 구간 표에 PSI 기여도도 표시합니다.", choiceNote)})}</div>
              <div>${chartFigure({legend: qLegend, svg: driftQuantilesHtml(q, ids.metrics),
                caption: uiText("The report's quantiles of each side's answered scores; the same values are in the Reference and current table.", "응답 점수의 분위수입니다. 기준과 현재 표에서도 확인하세요.")})}</div>
            </div>`;
    }

    // A report without a question: a records file is missing or empty, or the two share no question.
    function driftEmptyHtml() {
      return emptyViewHtml(uiText("Nothing to compare yet", "아직 비교할 기록이 없습니다"),
        uiText("Drift compares the questions found in both the reference records (records.jsonl) and the current ones (records_canary.jsonl). A file is missing or empty, or the two share no question ID.", "드리프트는 기준 기록(records.jsonl)과 현재 기록(records_canary.jsonl)에 모두 있는 질문을 비교합니다. 파일이 없거나 비어 있거나, 두 파일에 같은 질문 ID가 없습니다."));
    }

    function renderDrift(d, dq, opts) {
      const all = d.questions || [];
      const unread = (opts && opts.unread) || [];
      const notRead = unreadFilesHtml(unread, uiText("This report is computed without a policy: escalation rates are not shown.", "정책 없이 계산한 보고서입니다. 이관율은 표시하지 않습니다."));
      if (all.length === 0) {
        return notRead + driftEmptyHtml();
      }
      const tstate = (opts && opts.tstate) || {};
      const hist = opts ? opts.hist : undefined;
      const qs = driftOpenQuestions(all, dq);
      const sm = d.summary || {};
      const summary = `<div class="sub" style="margin:0 0 12px">${uiText("Every question in the report: {0} OK · {1} WARN · {2} CRITICAL.", "전체 질문 · 정상 {0} · 경고 {1} · 심각 {2}", Number(sm.ok), Number(sm.warn), Number(sm.critical))}</div>`;
      const picker = questionPickerHtml("drift-question", all, dq, uiText("All drift questions", "모든 드리프트 질문"));
      const qt = driftQuestionsTable(d, unread);
      const listed = !dq && !qs.length
        ? `<div class="sub" style="margin-top:8px">${uiText("{0} questions: choose one (Show, or the picker) to open its details.", "질문 {0}개 중 하나를 선택하거나 보기 버튼을 누르세요.", all.length)}</div>`
        : "";
      const overview = `<div class="card">${tableHtml(qt.spec, qt.rows, tstate)}<div class="calib-note">${uiText("{0} Show opens one question; the picker above does the same.", "{0} 보기 버튼이나 위 목록에서 질문을 여세요.", esc(psiTestText(d.psi_test) + ksTestText(d.ks_test)))}</div>${listed}</div>`;
      if (dq && !qs.length) return notRead + picker + summary + overview + questionMissingHtml(dq, uiText("drift report", "드리프트 보고서"));
      return notRead + picker + summary + overview + qs.map((q, index) => {
        const badgeCls = driftStatusClass(q.status);
        // No badge per alert: the status is the question's worst, which one alert alone may not be.
        const alertsHtml = (q.alerts || []).map(a => `<div style="margin:4px 0;">${esc(a)}</div>`).join('')
          + (q.notes || []).map(n => `<div class="sub" style="margin:4px 0;">${esc(n)}</div>`).join('');
        const psiP = (q.psi_p_value === null || q.psi_p_value === undefined) ? uiText("N/A", "해당 없음") : q.psi_p_value.toFixed(3);
        const h = hist === undefined || hist === null ? undefined : driftHistFor(hist, q.question_id);
        const ids = {bins: "drift-bins-table-" + index, metrics: "drift-metrics-table-" + index, modelBins: "drift-model-bins-table-" + index};
        const context = driftQuestionContext(q, all.indexOf(q));
        const bins = driftBinsTable(q, h || null, context), metrics = driftMetricsTable(q, context, unread);
        const modelSplit = h && hasDriftModelSplit(h);
        const modelBins = modelSplit ? driftModelBinsTable(q, h, context) : null;
        const charts = h === undefined ? `<div class="sub">${uiText("Distribution not loaded.", "분포를 불러오지 않았습니다.")}</div>` : driftChartsHtml(q, h, ids);
        const modelCharts = h ? driftModelChartsHtml(q, h, ids) : "";
        const modelTableHtml = modelBins ? `<div class="panel-block scroll-table">${tableHtml({...modelBins.spec, allRows: true, domId: ids.modelBins}, modelBins.rows, tstate)}</div>` : "";
        return `
          <div class="card">
            <h3${dq ? ' tabindex="-1"' : ''}>${uiText("Drift Monitor: ", "드리프트 모니터 ")}<span class="badge badge-info badge-id">${esc(q.question_id)}</span>${uiText(" ({0}, ref n={1} vs cur n={2})\n              · ", " ({0}, 기준 n={1} 대 현재 n={2}) · ", esc(q.primitive), q.n_ref, q.n_cur)}<span class="badge ${badgeCls}">${esc(q.status)}</span>
            </h3>
            ${driftLinksHtml(q)}
            <div style="margin-bottom:12px;">${alertsHtml}</div>
            <div class="grid-4">
              <div>
                <div class="sub">${uiText("Population Stability Index (PSI) &amp; JSD on {0} probabilities", "모집단 안정성 지수(PSI)와 JSD · {0} 확률", esc(distributionName(d.distribution)))}</div>
                <div class="kpi">PSI = ${fmtNum(shiftStat(q, q.psi), 4)}</div>
                <span class="sub">${uiText("permutation p = {0} (answered n={1} vs {2}) · JS Divergence: {3}", "순열 검정 p = {0} (응답 n={1} 대 {2}) · JS 발산 {3}", psiP, q.n_ref_answered, q.n_cur_answered, fmtNum(shiftStat(q, q.js_divergence), 4))}</span>
                <div class="sub">KS D = ${fmtNum(q.ks_statistic, 6)} · p = ${fmtP(q.ks_p_value, 6)}</div>
              </div>
              <div>
                <div class="sub">${uiText("Served Model Lineage (Ref → Cur)", "응답 모델 변경 (기준 → 현재)")}</div>
                <div class="kpi">${sideModels(q.ref_models)} → ${sideModels(q.cur_models)}</div>
                ${lineageBadge(q)}
              </div>
              <div>
                <div class="sub">${uiText("Median Probability (p50) &amp; Latency Shift", "확률 중앙값(p50)과 지연 시간 변화")}</div>
                <div class="kpi">${fmtNum(sideStat(q, "ref", q.quantiles_ref.p50), 3)} → ${fmtNum(sideStat(q, "cur", q.quantiles_cur.p50), 3)}</div>
                <span class="sub">${uiText("p95 Latency: {0} → {1}", "지연 시간 p95 {0} → {1}", esc(fmtMs(q.latency_ref.p95_ms)), esc(fmtMs(q.latency_cur.p95_ms)))}</span>
              </div>
              <div>
                <div class="sub">${uiText("Escalation Rate under the policy file (Ref → Cur)", "정책에 따른 이관율 (기준 → 현재)")}</div>
                <div class="kpi">${fmtRate(q.escalation_rate_ref)} → ${fmtRate(q.escalation_rate_cur)}</div>
                <span class="sub">${escalationNote(q, unread)}</span>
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

