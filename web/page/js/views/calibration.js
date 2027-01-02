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
      return unreadOutcome(data, uiText("Calibration", "신뢰도 보정"));
    }

    // A Korean reading of a served audit warning (eval/audit.py), shown after the original, which
    // keeps its source text: the two sentences the audit writes are matched whole; anything else,
    // and every warning in English, gets none.
    function auditWarningGloss(w) {
      if (uiText.language !== "ko" || typeof w !== "string") return "";
      let m = /^n=(\d+) is below (\d+)x(\d+) bins: ECE is biased upward and the reliability table is noisy; compare against ece_floor$/.exec(w);
      if (m) return `n=${m[1]}건은 구간 ${m[3]}개 × ${m[2]}건보다 적습니다. ECE가 높게 나오고 구간 표의 변동이 크니 잡음 기준(ece_floor)과 비교하세요.`;
      m = /^tie cluster: (\d+)\/(\d+) \(([^)]+)\) answers tied at (\S+)$/.exec(w);
      if (m) return `동점 묶음: 응답 ${m[2]}건 중 ${m[1]}건(${m[3]})이 ${m[4]}로 같습니다.`;
      return "";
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
      const out = [side(g.reliability, ci.before, {name: uiText("before fit", "보정 전"), lane: "before", cls: "ser-1", shape: "circle", dashed: false})];
      if (g.reliability_after) out.push(side(g.reliability_after, ci.after, {name: uiText("after fit", "보정 후"), lane: "after", cls: "ser-2", shape: "square", dashed: true}));
      return out;
    }

    function binTip(s, b) {
      const ci = b.ci ? `[${fmtNum(b.ci[0])}, ${fmtNum(b.ci[1])}]` : uiText("N/A", "해당 없음");
      return uiText("{0}, bin [{1}, {2}]\nn = {3}, successes = {4}\n", "{0}, 구간 [{1}, {2}]\nn = {3}, 정답 = {4}\n", s.name, fmtNum(b.lo), fmtNum(b.hi), fmtNum(b.n, 0), fmtNum(b.successes, 0)) +
        uiText("mean score {0}, observed {1}\n95% Wilson CI {2}", "평균 점수 {0}, 관측값 {1}\n95% 윌슨 신뢰구간 {2}", fmtNum(b.mean_score), fmtNum(b.observed), ci);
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
        if (bar.bins > 1) bar.tip = uiText("{0} bins over one score range, {1} records:\n\n", "같은 점수 범위에 구간 {0}개, 기록 {1}건\n\n", bar.bins, fmtNum(bar.n, 0)) + bar.tip;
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
        xName: noul ? uiText("mean predicted p (true)", "평균 예측 확률 (참)") : uiText("mean top-class probability", "최상위 분류의 평균 확률"),
        yName: noul ? uiText("observed share true", "실제 참 비율") : uiText("observed accuracy", "실제 정확도")});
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
      body += `<text class="axis-name" x="${px(ml)}" y="${px(lanesTop - 8)}">${uiText("records per score range (tallest {0})", "점수 구간별 기록 수 (최대 {0})", fmtNum(maxN, 0))}</text>`;
      series.forEach((s, i) => {
        const base = lanesTop + lane * (i + 1) - 3;
        body += `<line class="axis" x1="${px(ml)}" y1="${px(base)}" x2="${px(W - mr)}" y2="${px(base)}" />`;
        body += `<text x="${px(ml - 6)}" y="${px(base - 4)}" text-anchor="end">${esc(s.lane === "after" ? uiText("after", "보정 후") : uiText("before", "보정 전"))}</text>`;
        body += svgBars(strips[i].map(b => ({x0: b.x0, x1: b.x1, y0: base, y1: base - (lane - 6) * b.n / maxN, tip: b.tip})), s.cls);
      });
      const what = strategy === "width" ? uiText("10 equal-width bins", "동일 너비 10구간") : uiText("10 equal-mass bins", "동일 표본 수 10구간");
      // Plain text: svgFrame escapes the title and description.
      return svgFrame({w: W, h: H, details, title: uiText("Reliability of ", "신뢰도 ") + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: uiText("Observed rate against mean predicted probability in {0}, {1}, with each bin's 95% Wilson interval and record count.", "평균 예측 확률과 실제 비율 비교 ({0}, {1}). 구간별 95% 윌슨 신뢰구간과 기록 수를 표시합니다.", what, series.map(s => s.name).join(uiText(" and ", ", ")))}, body);
    }

    // The group's tables for one strategy: its bins and its metrics, keyed by table id (the
    // view, the table and the group key, so a sort or filter survives a refetch of the group).
    // `unread` is the fit file when it could not be read: the metrics' export says so on every row,
    // since an empty `after` is also what a group without a fit has.
    function auditTables(g, strategy, index = 0, unread = []) {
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
        ...ident, ...(unread.length ? {fit_file: "not read"} : {}), metric: k, before: before[k], before_ci: pair(g.before_ci, k),
        after: after ? after[k] : null, after_ci: pair(g.after_ci, k), delta_ci: pair(g.delta_ci, k),
      }));
      return {
        bins: {
          spec: {id: "calib:bins:" + key, allRows: true, context, caption: uiText("Reliability bins", "신뢰도 구간"), file: `calibration-bins-${strategy}-${file}`, columns: [
            ...groupCols,
            {key: "strategy", name: "strategy", kind: "text", exportOnly: true},
            {key: "series", name: uiText("Side", "구분"), kind: "text", labels: {before: "보정 전", after: "보정 후"}},
            {key: "lo", name: uiText("Lo", "하한"), kind: "num", digits: 3},
            {key: "hi", name: uiText("Hi", "상한"), kind: "num", digits: 3},
            {key: "n", name: "n", kind: "num", digits: 0},
            {key: "successes", name: uiText("Successes", "정답 수"), kind: "num", digits: 0},
            {key: "mean_score", name: uiText("Mean score", "평균 점수"), kind: "num", digits: 3},
            {key: "observed", name: uiText("Observed", "관측값"), kind: "num", digits: 3},
            {key: "gap", name: uiText("Gap", "차이"), kind: "num", digits: 3},
            {key: "ci", name: uiText("95% Wilson CI", "95% 윌슨 신뢰구간"), kind: "range", digits: 3},
          ]},
          rows: bins,
        },
        metrics: {
          spec: {id: "calib:metrics:" + key, context, caption: uiText("Metrics with bootstrap 95% CIs", "부트스트랩 95% 신뢰구간과 지표"), file: `calibration-metrics-${file}`, columns: [
            ...groupCols,
            {key: "metric", name: uiText("Metric", "지표"), kind: "text", labels: {
              accuracy: "정확도", brier: "Brier 점수", log_loss: "로그 손실", ece_width: "ECE (동일 너비)",
              ece_mass: "ECE (동일 표본 수)", confidence_gap: "신뢰도 차이", mae: "평균 절대 오차 (MAE)",
            }},
            {key: "before", name: uiText("Before", "보정 전"), kind: "num", digits: 4},
            {key: "before_ci", name: uiText("Before 95% CI", "보정 전 95% 신뢰구간"), kind: "range", digits: 4},
            {key: "after", name: uiText("After", "보정 후"), kind: "num", digits: 4},
            {key: "after_ci", name: uiText("After 95% CI", "보정 후 95% 신뢰구간"), kind: "range", digits: 4},
            {key: "delta_ci", name: uiText("Δ (after − before) 95% CI", "Δ (후 − 전) 95% 신뢰구간"), kind: "range", digits: 4},
            ...fitUnreadColumn(unread),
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
          caption: uiText("Labeled groups", "정답이 있는 그룹"),
          file: slices ? "slices-groups" : "calibration-groups",
          columns: [
            {key: "question_id", name: uiText("Question ID", "질문 ID"), kind: "text"},
            {key: "model_served", name: uiText("Model served", "응답 모델"), kind: "text"},
            {key: "primitive", name: uiText("Primitive", "예측 방식"), kind: "text"},
            {key: "n", name: uiText("Labeled records", "정답이 있는 기록"), kind: "num", digits: 0},
            {key: "open", name: uiText("Open", "열기"), kind: "button", act: "open-group", text: slices ? uiText("Inspect this group", "이 그룹 확인") : uiText("Audit this group", "이 그룹 분석"),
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
        Object.values(auditTables(g, strategy, index, unreadFiles(d, "fits"))).forEach(t => { out[t.spec.id] = t; });
      });
      return out;
    }

    function renderCalib(d, opts) {
      const tstate = (opts && opts.tstate) || {};
      if (d.list) {
        const t = groupListTable(d.list);
        return `
          <div class="card">
            <h3>${uiText("{0} labeled groups", "정답이 있는 그룹 {0}개", d.list.length)}</h3>
            <div class="sub">${uiText("More than {0} groups: the audit bootstraps every group it reports, so none is audited until you choose one, here or in the group filter.", "그룹이 {0}개를 초과합니다. 재표집할 그룹을 목록이나 필터에서 선택하세요.", auditListLimit())}</div>
            ${tableHtml(t.spec, t.rows, tstate)}
          </div>`;
      }
      const groups = d.groups || [];
      const unread = unreadFiles(d, "fits");
      const notRead = unreadFilesHtml(unread, uiText("The figures are computed without a fit: whether this file has one for a group is unknown.", "보정 함수 없이 계산한 값입니다. 이 파일에 그룹별 보정 함수가 있는지 알 수 없습니다."));
      if (!groups.length) return notRead + noLabeledHtml(uiText("No labeled records found in workspace.", "작업 공간에 정답이 있는 기록이 없습니다."));
      const strategy = opts && opts.cbins === "width" ? "width" : "mass";
      return notRead + groups.map((g, i) => auditCardHtml(g, strategy, tstate, i, unread)).join("");
    }

    // `index` makes the DOM ids of the card unique within the view.
    function auditCardHtml(g, strategy, tstate, index, unread = []) {
        const bef = g.before;
        const aft = g.after || null;
        const {floor, above: aboveFloor} = rawFloorVerdict(g);
        const tie = g.tie_mass || {max_tie_share: 0, max_tie_value: 0};
        const series = reliabilitySeries(g, strategy);
        const tables = auditTables(g, strategy, index, unread);
        const binsDomId = "calib-bins-table-" + Number(index || 0);
        const legend = svgLegend([
          ...series.map(s => ({name: s.name, cls: s.cls, shape: s.shape, dashed: s.dashed})),
          {name: uiText("y = x (perfectly calibrated)", "y = x (완벽한 보정)"), cls: "ref"},
        ]);
        const boot = g.bootstrap || {};
        const warnings = (g.warnings || []).map(w => `<div class="warn-row"><span class="badge badge-warn">WARN</span> ${esc(w)}${auditWarningGloss(w) ? ` <span class="sub">${esc(auditWarningGloss(w))}</span>` : ""}</div>`).join("");
        const binNote = strategy === "width" ? uiText("Equal-width bins (empty bins are not drawn).", "동일 너비 구간입니다. 빈 구간은 생략합니다.") : uiText("Equal-mass bins (each a tenth of the records; a bin's range is its lowest to highest score; bins of one tied score share one count bar).", "기록을 같은 수로 10등분합니다. 각 구간은 최저점부터 최고점까지이며 점수가 같은 구간은 하나의 막대로 표시합니다.");
        return `
          <div class="card">
            <h3>${uiText("Group: ", "그룹 ")}<span class="badge badge-info badge-id">${esc(g.question_id)}</span> ·
              <span class="badge badge-info badge-id">${esc(g.model_served)}</span> ·
              <span class="badge badge-none badge-id">${esc(g.primitive)}</span> (n=${g.n})
            </h3>
            ${groupLinksHtml(g, "calib")}
            ${warnings}
            <div class="grid-2 calib-top">
              <div>${chartFigure({legend, svg: reliabilityChartHtml(g, series, strategy, binsDomId),
                caption: uiText("{0} Whiskers: each bin's 95% Wilson interval, counted from its labels. Hover a point or bar for its numbers; the same values are in the Reliability bins table below.", "{0} 수염은 각 구간의 정답으로 계산한 95% 윌슨 신뢰구간입니다. 점이나 막대에 마우스를 올리거나 아래 표에서 값을 확인하세요.", binNote)})}</div>
              <div>
                <div class="grid-3 kpi-stack">
                  <div>
                    <div class="sub">${uiText("Raw ECE (mass) vs Noise Floor (p95)", "보정 전 ECE (동일 표본 수)와 잡음 기준 (p95)")}</div>
                    <div class="kpi">${bef.ece_mass.toFixed(4)} <span class="sub">${uiText("/ floor {0}", "/ 잡음 기준 {0}", floor.p95.toFixed(4))}</span></div>
                    <span class="badge ${ aboveFloor ? 'badge-warn' : 'badge-ok' }">
                      ${ aboveFloor ? uiText("Miscalibrated", "보정 오차 큼") + (g.direction ? ` (${esc(g.direction)})` : "") : uiText("Within Binomial Noise Floor", "이항 잡음 범위 내") }
                    </span>
                    <div class="sub kpi-gloss">${uiText("ECE is the average gap between confidence and accuracy (0 is a perfect match). The noise floor is the gap chance alone could produce with this many records.", "ECE는 신뢰도와 실제 정확도의 평균 차이입니다 (0이면 완전히 일치). 잡음 기준은 이 건수에서 우연만으로 생길 수 있는 차이입니다.")}</div>
                  </div>
                  <div>
                    <div class="sub">${uiText("Calibrated ECE / Brier / LogLoss", "보정 후 ECE / Brier / LogLoss")}</div>
                    <div class="kpi">${aft ? aft.ece_mass.toFixed(4) : uiText("N/A", "해당 없음")} <span class="sub">/ Brier ${aft ? aft.brier.toFixed(4) : uiText("N/A", "해당 없음")} / LogLoss ${aft ? aft.log_loss.toFixed(4) : uiText("N/A", "해당 없음")}</span></div>
                    <span class="sub">${g.fit ? uiText("Fit: {0} (NLL {1} → {2})", "보정 {0} (NLL {1} → {2})", esc(g.fit.method), g.fit.nll_before.toFixed(3), g.fit.nll_after.toFixed(3)) : uiText("No fit applied", "보정 미적용")}</span>
                    ${fitVerdictHtml(g)}
                    <div class="sub kpi-gloss">${uiText("Brier and LogLoss score the probabilities themselves. Lower is better for all three.", "Brier와 LogLoss는 확률 자체의 점수입니다. 셋 모두 낮을수록 좋습니다.")}</div>
                  </div>
                  <div>
                    <div class="sub">${uiText("Tie-Mass / Rounding Detector", "동점 및 반올림 탐지")}</div>
                    <div class="kpi">${(tie.max_tie_share * 100).toFixed(1)}% <span class="sub">${uiText("at p={0}", "p={0}에서", tie.max_tie_value.toFixed(3))}</span></div>
                    <span class="badge badge-info">${uiText("Unique values: {0}", "고유 값 {0}개", tie.unique_values)}</span>
                  </div>
                </div>
              </div>
            </div>
            <div class="panel-block">
              ${tableHtml(tables.metrics.spec, tables.metrics.rows, tstate)}
              <div class="calib-note">${uiText("Bootstrap: {0} resamples of the group's records (seed {1}); Δ is the paired difference on the same resamples. The ECE badges use equal-mass bins whichever bins the diagram shows.", "그룹 기록을 {0}회 재표집합니다 (시드 {1}). Δ는 동일 표본의 전후 차이입니다. ECE 표시는 항상 동일 표본 수 구간을 사용합니다.", fmtNum(boot.reps, 0), fmtNum(boot.seed, 0))}</div>
            </div>
            <div class="panel-block">${tableHtml({...tables.bins.spec, domId: binsDomId}, tables.bins.rows, tstate)}</div>
          </div>
        `;
    }

