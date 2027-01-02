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
      const failures = [[uiText("Slices", "구간 분석"), d.slicesError], [uiText("Label audit", "정답 감사"), d.labelsError]].filter(([, err]) => err);
      if (failures.length) {
        const details = failures.map(([name, err]) => name + ": " + err.message.split(/\r?\n/)[0]).join(". ");
        if (failures.length === 2) return {failure: details};
        const names = unreadNames(slicesUnread(d));
        return {partial: uiText("Partially loaded Slices. Failed to load ", "구간 분석 일부만 표시합니다. 로드 실패 ") + details +
          (names ? uiText(". Not read: ", ". 읽지 못한 파일 ") + names : "")};
      }
      return unreadOutcome(slicesUnread(d), uiText("Slices", "구간 분석"));
    }

    // The unread files of both reports, as one response's: the features of /api/slices, the fits of
    // /api/labelaudit. A report that failed, or was not requested, has none.
    function slicesUnread(d) {
      return {unread_files: [...unreadFiles(d.slices), ...unreadFiles(d.labels)]};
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
    // base; code points where there is none, so a surrogate pair is never split). Measured as it is
    // shown: a directional control takes the six cells of its escape.
    function laneName(name, cells) {
      const text = shownText(name);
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
      if (total <= laneLimit()) return "";
      const label = ({models: "모델", features: "특성", slices: "구간"})[what] || what;
      return uiText(" The first {0} of {1} {2} are drawn; every one is in the table.",
        " {3} {1}개 중 처음 {0}개를 표시합니다. 표에는 모두 포함합니다.", laneLimit(), total, what, label);
    }

    // A proportion with its interval as percentages ("85.0% [64.0%, 94.8%]"); "N/A" for a non-number.
    function pctCi(v, ci) {
      const pct = n => typeof n === "number" && Number.isFinite(n) ? (n * 100).toFixed(1) + "%" : uiText("N/A", "해당 없음");
      const pair = Array.isArray(ci) ? ci : [null, null];
      return pct(v) + " [" + pct(pair[0]) + ", " + pct(pair[1]) + "]";
    }

    // The false discovery rate a response was asked with, as plain text. A request that named none
    // ran at the server's default, which the page does not know.
    function fdrText(fdrq) {
      return typeof fdrq === "number" && Number.isFinite(fdrq) ? "q ≤ " + fdrq.toFixed(2) : uiText("q ≤ the server's default", "q ≤ 서버 기본값");
    }

    // When /api/slices tests a feature (its min_support and the one-item rest), as plain text.
    function testedRuleText() {
      return uiText("A feature is tested when at least 5 of the group's items carry it and at least one does not.", "그룹에서 특성이 있는 항목이 5개 이상이고 없는 항목도 있어야 검사합니다.");
    }

    // A slice's tooltip (plain text: the chart kit escapes it).
    function sliceTip(m, minN) {
      return String(m.slice) + "\nn = " + fmtNum(m.n, 0) + uiText("\naccuracy ", "\n정확도 ") + pctCi(m.accuracy, m.ci) +
        uiText("\nnull (", "\n귀무 기준 (") + String(m.null_kind) + ") " + pctCi(m.null_accuracy, m.null_ci) + "\n" + answerabilityVerdict(m, minN).text;
    }

    // One lane per slice: its accuracy (circle) and its null baseline (square), each with its 95%
    // Wilson interval. A slice is answerable when the upper lane's interval lies wholly right of
    // the lower one's and it has enough items.
    function slicesForestHtml(g, minN, details) {
      const rows = (g.answerability || []).slice(0, laneLimit());
      const f = laneFrame(rows.length);
      let body = laneAxes(f, uiText("accuracy", "정확도"));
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
      return svgFrame({w: f.W, h: f.H, details, title: uiText("Answerability of ", "응답 가능성 ") + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: uiText("Per slice, the accuracy and the null baseline, each with its 95% Wilson interval.", "구간별 정확도와 귀무 기준 및 각각의 95% 윌슨 신뢰구간입니다.")}, body);
    }

    // An error slice's tooltip (plain text: the chart kit escapes it).
    function errorSliceTip(e, fdrq) {
      const rate = (errors, n, r) => uiText("{0} of {1} wrong ({2})", "{1}건 중 {0}건 오답 ({2})", fmtNum(errors, 0), fmtNum(n, 0), fmtRate(r));
      const odds = `${e.odds_ratio !== null ? e.odds_ratio.toFixed(2) : uiText("N/A", "해당 없음")}`;
      return String(e.feature) + uiText("\ninside: ", "\n구간 안 ") + rate(e.slice_errors, e.slice_n, e.slice_error_rate) +
        uiText("\noutside: ", "\n구간 밖 ") + rate(e.rest_errors, e.rest_n, e.rest_error_rate) + uiText("\nodds ratio ", "\n오즈비 ") + odds +
        "\np = " + pText(e.p_value) + ", q = " + pText(e.q_value) + "\n" + (e.significant ? uiText("significant", "유의함") : uiText("not significant", "유의하지 않음")) + uiText(" at ", " · ") + fdrText(fdrq);
    }

    // One lane per tested feature, in the served order: the error rate of the items that carry it
    // (circle) and of the rest (square), joined. " *" after a name is the server's `significant`.
    function slicesDumbbellHtml(g, fdrq, details) {
      const rows = (g.error_slices || []).slice(0, laneLimit());
      const f = laneFrame(rows.length);
      let body = laneAxes(f, uiText("error rate", "오류율"));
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
      return svgFrame({w: f.W, h: f.H, details, title: uiText("Error slices of ", "오류 구간 ") + [g.question_id, g.model_served, g.primitive].join(" · "),
        desc: uiText("Per tested feature, the error rate of the items that carry it and of the rest.", "검사한 특성의 유무에 따라 오류율을 비교합니다.")}, body);
    }

    // A group's two tables, keyed by table id (the view, the table and the group key, so a sort or
    // filter survives a refetch). The percent and verdict columns are the page's text over the
    // served numbers, which are the export. `unread` is the features file when it could not be read:
    // the answerability export says so on its row, whose slice "default" a read file can hold too,
    // and there is no error-slices table, whose empty export would read as nothing found.
    function slicesGroupTables(g, minN, fdrq, index = 0, unread = []) {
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
        ...(unread.length ? {features_file: "not read"} : {}),
      }));
      const errors = (g.error_slices || []).map(e => ({
        ...ident, feature: e.feature, slice_n: e.slice_n, slice_errors: e.slice_errors, slice_error_rate: e.slice_error_rate,
        rest_n: e.rest_n, rest_errors: e.rest_errors, rest_error_rate: e.rest_error_rate, odds_ratio: e.odds_ratio,
        p_value: e.p_value, q_value: e.q_value, significant_text: e.significant ? "yes" : "no", significant: e.significant,
      }));
      return {
        answerability: {
          spec: {id: "slices:answerability:" + key, allRows: true, context, caption: uiText("Answerability by slice", "구간별 응답 가능성"), file: `slices-answerability-${file}`, columns: [
            ...groupCols,
            {key: "slice", name: uiText("Slice", "구간"), kind: "text"},
            {key: "n", name: "n", kind: "num", digits: 0},
            {key: "accuracy_text", name: uiText("Accuracy (95% CI)", "정확도 (95% 신뢰구간)"), kind: "text", sortBy: "accuracy", showOnly: true},
            {key: "null_text", name: uiText("Null baseline (95% CI)", "귀무 기준 (95% 신뢰구간)"), kind: "text", sortBy: "null_accuracy", showOnly: true},
            {key: "null_kind", name: uiText("Baseline kind", "기준 유형"), kind: "text"},
            {key: "verdict", name: uiText("Verdict", "판정"), kind: "text", showOnly: true},
            {key: "accuracy", name: "accuracy", kind: "num", exportOnly: true},
            {key: "ci", name: "ci", kind: "range", exportOnly: true},
            {key: "null_accuracy", name: "null_accuracy", kind: "num", exportOnly: true},
            {key: "null_ci", name: "null_ci", kind: "range", exportOnly: true},
            {key: "answerable", name: "answerable", kind: "text", exportOnly: true},
            ...(unread.length ? [{key: "features_file", name: "features_file", kind: "text", exportOnly: true}] : []),
          ]},
          rows: answerability,
        },
        ...(unread.length ? {} : {errors: {
          spec: {id: "slices:errors:" + key, allRows: true, context, caption: uiText("Error slices (Benjamini-Hochberg, ", "오류 구간 (Benjamini-Hochberg, ") + fdrText(fdrq) + ")", file: `slices-errors-${file}`, columns: [
            ...groupCols,
            {key: "feature", name: uiText("Feature", "특성"), kind: "text"},
            {key: "slice_n", name: uiText("Slice n", "구간 표본 수"), kind: "num", digits: 0},
            {key: "slice_errors", name: uiText("Slice errors", "구간 오류"), kind: "num", digits: 0},
            {key: "slice_error_rate", name: uiText("Slice error rate", "구간 오류율"), kind: "num", digits: 3},
            {key: "rest_n", name: uiText("Rest n", "나머지 표본 수"), kind: "num", digits: 0},
            {key: "rest_errors", name: uiText("Rest errors", "나머지 오류"), kind: "num", digits: 0},
            {key: "rest_error_rate", name: uiText("Rest error rate", "나머지 오류율"), kind: "num", digits: 3},
            {key: "odds_ratio", name: uiText("Odds ratio", "오즈비"), kind: "num", digits: 2},
            {key: "p_value", name: uiText("p-value", "p값"), kind: "p"},
            {key: "q_value", name: uiText("q-value", "q값"), kind: "p"},
            {key: "significant_text", name: uiText("Significant", "유의함"), kind: "text", showOnly: true, labels: yesNoLabels()},
            {key: "significant", name: "significant", kind: "text", exportOnly: true},
          ]},
          rows: errors,
        }}),
      };
    }

    // The ranking's rows as served; with an unread fit file each exported row says so, since its
    // score is then from raw probabilities.
    function flagsTable(labels) {
      const unread = unreadFiles(labels, "fits");
      const flags = labels && Array.isArray(labels.top_flags) ? labels.top_flags : [];
      return {
        spec: {id: "slices:flags", caption: uiText("Disagreement candidates", "불일치 후보"), file: "label-audit-candidates", columns: [
          {key: "rank", name: uiText("Rank", "순위"), kind: "num", digits: 0},
          {key: "dataset", name: uiText("Dataset", "데이터셋"), kind: "text"},
          {key: "item_id", name: uiText("Item ID", "항목 ID"), kind: "text"},
          {key: "question_id", name: uiText("Question ID", "질문 ID"), kind: "text"},
          {key: "label", name: uiText("Given label", "주어진 정답"), kind: "text"},
          {key: "predicted", name: uiText("Model answer", "모델 응답"), kind: "text"},
          {key: "score", name: uiText("Score", "점수"), kind: "num", digits: 4},
          {key: "score_rule", name: "score_rule", kind: "text", exportOnly: true},
          ...fitUnreadColumn(unread),
        ]},
        rows: unread.length ? flags.map(f => ({...f, fit_file: "not read"})) : flags,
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
        (s.groups || []).forEach((g, index) => Object.values(slicesGroupTables(g, s.min_n, d.fdrq, index, unreadFiles(s, "features"))).forEach(add));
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

    // `o.index` makes the DOM ids of the card unique within the view. With `o.unread`, the features
    // file that could not be read, the card has no chart: a downloaded one would show the lone
    // "default" lane as a slice, without the view's words.
    function sliceCardHtml(g, o) {
      const slices = g.answerability || [], errors = g.error_slices || [];
      const unread = o.unread || [];
      const tables = slicesGroupTables(g, o.minN, o.fdrq, o.index, unread);
      const ids = {answerability: "slices-answerability-table-" + Number(o.index || 0), errors: "slices-errors-table-" + Number(o.index || 0)};
      const forest = chartFigure({
        legend: svgLegend([
          {name: uiText("accuracy (95% Wilson CI)", "정확도 (95% 윌슨 신뢰구간)"), cls: "ser-1", shape: "circle"},
          {name: uiText("null baseline (95% Wilson CI)", "귀무 기준 (95% 윌슨 신뢰구간)"), cls: "ser-2", shape: "square"},
        ]),
        svg: slicesForestHtml(g, o.minN, ids.answerability),
        caption: uiText("One lane per slice. The null baseline is what always answering the slice's most common label would score (majority; the Baseline kind column names it). ", "한 줄이 한 구간입니다. 귀무 기준은 구간의 최빈 정답만 선택했을 때의 정확도입니다. ") +
          uiText("A slice is answerable when its accuracy interval lies wholly right of its null interval and it has enough items.", "표본이 충분하고 정확도 신뢰구간 하한이 귀무 기준 상한보다 높으면 응답 가능합니다.") +
          laneLimitNote(slices.length, "slices") + uiText(" Hover a mark for its numbers; the same values are in the Answerability by slice table.", " 표시에 마우스를 올리거나 구간별 응답 가능성 표를 확인하세요."),
      });
      const dumbbell = errors.length ? chartFigure({
        legend: svgLegend([
          {name: uiText("error rate inside the feature", "특성이 있는 항목의 오류율"), cls: "ser-1", shape: "circle", noLine: true},
          {name: uiText("error rate outside it", "특성이 없는 항목의 오류율"), cls: "ser-2", shape: "square", noLine: true},
        ]),
        svg: slicesDumbbellHtml(g, o.fdrq, ids.errors),
        caption: uiText("One lane per tested feature, significant ones first, then by q. Fisher's exact test, one-sided (more errors inside the feature than outside), ", "유의한 특성부터 q 순서로 표시합니다. 특성이 있을 때 오류가 더 많은지 단측 피셔 정확 검정을 수행합니다. ") +
          uiText("Benjamini-Hochberg over the features tested in this group; * marks a feature significant at ", "그룹 내 검사한 특성에 Benjamini-Hochberg 보정을 적용합니다. *는 다음 기준에서 유의합니다 ") + fdrText(o.fdrq) + ". " + testedRuleText() +
          laneLimitNote(errors.length, "features") + uiText(" The same values are in the Error slices table.", " 오류 구간 표에서도 확인할 수 있습니다."),
      }) : `<div class="sub">${uiText("No feature was tested in this group. {0}", "검사한 특성이 없습니다. {0}", esc(testedRuleText()))}</div>`;
      return `
        <div class="card">
          <h3>${uiText("Group: ", "그룹 ")}<span class="badge badge-info badge-id">${esc(g.question_id)}</span> ·
            <span class="badge badge-info badge-id">${esc(g.model_served)}</span> ·
            <span class="badge badge-none badge-id">${esc(g.primitive)}</span> (n=${g.n})
          </h3>
          ${groupLinksHtml(g, "slices")}
          <div class="sub">${uiText("Predictions from {0} probabilities. Answerable: n ≥ {1} and the accuracy CI's lower end above the null CI's upper end.", "{0} 확률로 예측합니다. n ≥ {1}이고 정확도 하한이 귀무 기준 상한보다 높으면 응답 가능합니다.", esc(distributionName(o.dist)), Number(o.minN))}</div>
          <div class="sub" style="margin:6px 0 12px">${uiText("{0} {1}: ", "구간 {0}개 · ", slices.length, slices.length === 1 ? "slice" : "slices")}${answerabilitySummaryHtml(slices, o.minN)}</div>
          ${unread.length ? `<div class="sub">${uiText("The features file could not be read: these records are not split into slices, and no feature was tested.", "특성 파일을 읽지 못해 구간을 나누지 않았고 특성도 검사하지 않았습니다.")}</div>` : `<div class="grid-2">
            <div>${forest}</div>
            <div>${dumbbell}</div>
          </div>`}
          <div class="panel-block scroll-table">${tableHtml({...tables.answerability.spec, domId: ids.answerability}, tables.answerability.rows, o.tstate)}</div>
          ${tables.errors ? `<div class="panel-block scroll-table">${tableHtml({...tables.errors.spec, domId: ids.errors}, tables.errors.rows, o.tstate)}</div>` : ""}
        </div>`;
    }

    // The ranking's card. A response without `distribution` ranked nothing (no records).
    function labelAuditCardHtml(d, tstate) {
      const l = d.labels || {};
      const head = `<h3>${uiText("Blind Label Audit: disagreement candidates (safe-v1: ids only, no state text)", "블라인드 정답 감사 · 불일치 후보 (safe-v1, 상태 원문 없이 ID만 표시)")}</h3>`;
      if (!rankingDrawn(l)) {
        return `<div class="card">${head}<div class="sub">${uiText("The workspace has no records to rank.", "순위를 매길 기록이 없습니다.")}</div></div>`;
      }
      const t = flagsTable(l);
      const sk = l.skipped || {};
      let from = uiText("Scores from {0} probabilities.", "{0} 확률로 계산한 점수입니다.", esc(distributionName(l.distribution)));
      if (l.distribution === "calibrated") from = uiText("Scores from calibrated probabilities (the fit file's fits).", "보정한 확률을 사용합니다.");
      const unread = unreadFiles(l, "fits");
      if (l.distribution === "raw") from = unread.length ? uiText("Scores from raw probabilities (the fit file could not be read).", "보정 파일을 읽지 못해 보정 전 확률을 사용합니다.")
        : uiText("Scores from raw probabilities (no fit file was read).", "보정 파일이 없어 보정 전 확률을 사용합니다.");
      const topk = typeof d.topk === "number" ? "top_k " + d.topk : uiText("the server's default top_k", "서버 기본 top_k");
      const left = d.grouped
        ? uiText("Left out: {0} unlabeled. Records without a response have no served model, so they belong to no group and are not counted here.", "정답 없는 {0}건을 제외했습니다. 응답이 없으면 모델과 그룹이 없어 집계하지 않습니다.", fmtNum(sk.unlabeled, 0))
        : `${uiText("Left out: {0} without a response, {1} unlabeled. Every group's records are ranked together, as ", "응답 없는 {0}건과 정답 없는 {1}건을 제외했습니다. 모든 그룹을 함께 정렬합니다. ", fmtNum(sk.no_response, 0), fmtNum(sk.unlabeled, 0))}<code>s1 labelaudit rank</code>${uiText(" without ", " 명령에서 다음 옵션을 뺀 것과 같습니다: ")}<code>--question</code>${uiText("; choose a group to rank one.", ". 그룹을 선택하면 따로 정렬합니다.")}`;
      // Above the ranking, not the view: the slices report does not read the fit file.
      return unreadFilesHtml(unread, uiText("The label ranking below uses raw probabilities: its scores and order can differ from the calibrated ones.", "아래 정답 순위는 보정 전 확률로 계산합니다. 보정한 확률로 계산할 때와 점수와 순서가 다를 수 있습니다.")) + `
        <div class="card">
          ${head}
          <div class="sub">${uiText("{0} Showing {1} of {2} labeled, answered records ({3}). {4}", "{0} 정답이 있는 응답 {2}건 중 {1}건 표시 ({3}). {4}", from, t.rows.length, fmtNum(l.n_total_candidates, 0), topk, left)}</div>
          <div class="panel-block scroll-table">
            ${tableHtml(t.spec, t.rows, tstate)}
            <div class="calib-note">${l.balance
              ? uiText("Order: the given labels take turns, each label's records by score, highest first, so rank is not score order.", "정답별로 번갈아 표시하고 각 정답 안에서는 점수가 큰 순으로 정렬합니다.")
              : uiText("Order: by score, highest first; equal scores by the given label's probability, lowest first.", "점수가 큰 순으로 정렬하고, 점수가 같으면 주어진 정답의 확률이 낮은 순으로 정렬합니다.")} ${uiText("Score = 1 − p(given label) under those probabilities, and 0 when the model's answer is the label.", "점수는 1에서 주어진 정답의 확률을 뺀 값이며, 모델 응답이 정답과 같으면 0입니다.")}</div>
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
            <h3>${uiText("{0} labeled groups", "정답이 있는 그룹 {0}개", d.list.length)}</h3>
            <div class="sub">${uiText("More than {0} groups: each group renders two charts and two tables, so none is loaded until you choose one, here or in the group filter. The FDR setting applies once a group is chosen.", "그룹이 {0}개를 넘습니다. 그룹별로 차트와 표가 각각 두 개씩 있어 그룹을 선택한 뒤에 불러오고 FDR 설정을 적용합니다.", slicesListLimit())}</div>
            <div class="panel-block scroll-table">${tableHtml(t.spec, t.rows, tstate)}</div>
          </div>`;
      } else if (d.slicesError) {
        slicePart = errorHtml(d.slicesError, uiText("Answerability and error slices", "응답 가능성과 오류 구간"));
      } else {
        const s = d.slices || {};
        const groups = s.groups || [];
        const unread = unreadFiles(s, "features");
        const cards = groups.map((g, index) => sliceCardHtml(g, {minN: s.min_n, dist: s.distribution, fdrq: d.fdrq, tstate, index, unread})).join("");
        const without = groups.length
          ? uiText("Each group's labeled, answered records are in one slice named default, and no feature was tested.", "그룹마다 정답과 응답이 있는 기록을 default 구간 하나로 묶었고 특성은 검사하지 않았습니다.")
          : uiText("The slices report is made without it.", "이 파일 없이 구간을 분석했습니다.");
        slicePart = unreadFilesHtml(unread, without) + (groups.length ? cards : noLabeledHtml(uiText("No labeled groups found in workspace.", "정답이 있는 그룹이 없습니다.")));
      }
      // Each report or its own error card: neither reads the other's files.
      const labelPart = d.labelsError ? errorHtml(d.labelsError, uiText("Blind Label Audit", "블라인드 정답 감사")) : labelAuditCardHtml(d, tstate);
      return slicePart + labelPart;
    }

