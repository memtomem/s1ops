    // --- shadow compare and judge audit --------------------------------------------------------------
    // Pure builders over one /api/compare response: `shadow` is the comparison report (what
    // `s1 compare` answers) and `judge` the grader agreement. The page decides nothing the report
    // decided: replaceable, significant and passes-bar are the served booleans, and the accuracies,
    // rates and p-values are the report's. Its own arithmetic is counting those booleans and
    // reading a flip count back from the served rate.
    async function loadCompare(ctx = {}) {
      const d = await fetchJson("/api/compare", ctx.signal);
      if (isStale(ctx)) return;
      // The question in force now, not when the request started (Back may have changed it). Kept
      // only once it is on screen: a payload the renderer throws on leaves nothing behind.
      document.getElementById("compare-container").innerHTML = renderCompare(d, ctx.cq ? ctx.cq() : "", ctx.opts ? ctx.opts() : {});
      if (ctx.keep) ctx.keep(d);
      return unreadOutcome(d, uiText("Compare", "비교"));
    }

    // A view's own picker over the names its report holds (`label` and `allLabel` are the page's
    // words), the chosen one selected. A chosen name the report does not hold gets an entry of its
    // own, so the picker never shows "all" as chosen while a card says the name is missing, and
    // choosing "all" is then a change. With `partial`, a file that could not be read may hold it.
    function pickerHtml(act, label, names, chosen, allLabel, partial = false) {
      const missing = chosen && !names.includes(chosen) ? `<option value="${escAttr(chosen)}" selected>${partial ? uiText("Not in the files read: {0}", "읽은 파일에 없음 {0}", esc(chosen)) : uiText("Not found: {0}", "찾을 수 없음 {0}", esc(chosen))}</option>` : "";
      const options = names.map(name => {
        const selected = name === chosen ? " selected" : "";
        return `<option value="${escAttr(name)}"${selected}>${esc(name)}</option>`;
      }).join("");
      return `
        <div class="controls">
          <div class="control-group">
            <label>${label}</label>
            <select data-act="${act}" aria-label="${label}"><option value="">${allLabel} (${names.length})</option>${options}${missing}</select>
          </div>
        </div>`;
    }

    // A view's own question picker: every question its report holds.
    function questionPickerHtml(act, questions, chosen, allLabel) {
      return pickerHtml(act, uiText("Question", "질문"), questions.map(q => q.question_id), chosen, allLabel);
    }

    // The question a link chose but the report does not hold is said so, never swapped for another.
    function questionMissingHtml(chosen, report) {
      return `<div class="card state-card"><strong>${uiText("No question {0} in the {1}.", "{1}에 질문 {0}이 없습니다.", esc(chosen), report)}</strong>${uiText(" Choose another question, or all questions.", " 다른 질문이나 모든 질문을 선택하세요.")}</div>`;
    }

    // With no question chosen, more compared questions than this are listed, not opened: each
    // card holds a table of up to 50 flipped pairs.
    function compareCardLimit() {
      return 6;
    }

    // The report's guard, in words (a test holds the two numbers to compare_records' defaults).
    function replaceableRuleText() {
      return uiText("Replaceable: flip rate at most 3% and, where the pairs have labels, the shadow's accuracy at most 2 points under the primary's.", "반전율이 3% 이하이고 정답이 있는 쌍에서 섀도 모델 정확도 하락이 2%p 이하면 교체할 수 있습니다.");
    }

    // Why a count of one side's records is not a count of that file's rows (plain text).
    function answeredOnlyText() {
      return uiText("A record without a response is not compared, so an item whose probe failed on one side counts as answered only on the other.", "응답이 없는 기록은 제외합니다. 한쪽 호출만 실패하면 다른 쪽 응답만 집계합니다.");
    }

    // The judge's bar, in words (a test holds its numbers to the route's pass level and
    // judge.agreement's defaults).
    function judgeRuleText() {
      return uiText("Pass is a grade of 3 or more. Pass agreement is the share of items on which the judge and the human agree about reaching it, ", "3점 이상이면 통과합니다. 통과 일치율은 평가 모델과 사람이 통과 여부에 동의한 비율입니다. ") +
        uiText("so it is 100% when both put every item under 3, whatever the grades. The bar: weighted κ at least 0.70 and pass agreement at least 95%. ", "둘 다 모든 항목에 3점 미만을 주면 100%입니다. 기준은 가중 κ ≥ 0.70, 통과 일치율 ≥ 95%입니다. ") +
        uiText("κ is undefined (N/A) when both graders give every item of a criterion the same grade. Bias is the mean of judge − human.", "양쪽이 전 항목에 같은 단일 점수를 주면 κ는 정의되지 않습니다. 편향은 자동 점수에서 사람 점수를 뺀 평균입니다.");
    }

    // A difference of two rates in percentage points, signed; "N/A" for a non-number.
    function fmtPoints(v) {
      return typeof v === "number" && Number.isFinite(v) ? (v >= 0 ? "+" : "") + (v * 100).toFixed(1) + uiText(" points", "%p") : uiText("N/A", "해당 없음");
    }

    // A signed number to `digits` places; "N/A" for a non-number.
    function fmtSigned(v, digits) {
      return typeof v === "number" && Number.isFinite(v) ? (v >= 0 ? "+" : "") + v.toFixed(digits) : uiText("N/A", "해당 없음");
    }

    // How many of a question's pairs flipped: the report serves the rate (flips / n), and the
    // count is read back from it. NaN when either number is missing.
    function compareFlips(q) {
      return Math.round(finite(q.flip_rate) * finite(q.n));
    }

    // Whether a question has both accuracies (its pairs have labels): what a lane needs.
    function hasAccuracies(q) {
      return Number.isFinite(finite(q.primary_accuracy)) && Number.isFinite(finite(q.shadow_accuracy));
    }

    // A question's tooltip in the dumbbell (plain text: the chart kit escapes it).
    function compareTip(q) {
      const m = q.mcnemar || null;
      const test = m
        ? uiText("\nonly primary correct ", "\n기본 모델만 정답 ") + fmtNum(m.a_only, 0) + uiText(", only shadow correct ", ", 섀도 모델만 정답 ") + fmtNum(m.b_only, 0) +
          "\np = " + pText(m.p) + uiText(", Holm-adjusted p = ", ", Holm 보정 p = ") + pText(m.p_holm) + ", " + (m.significant_05 === true ? uiText("significant", "유의함") : uiText("not significant", "유의하지 않음")) + uiText(" at 0.05", " (유의수준 0.05)")
        : "";
      return String(q.question_id) + uiText("\nprimary ", "\n기본 ") + String(q.primary_model) + ": " + fmtRate(q.primary_accuracy) +
        uiText("\nshadow ", "\n섀도 ") + String(q.shadow_model) + ": " + fmtRate(q.shadow_accuracy) + " (" + fmtPoints(q.accuracy_delta) + ")" +
        uiText("\nover {0} labeled pairs of {1}", "\n전체 {1}쌍 중 정답이 있는 {0}쌍", fmtNum(q.n_labeled, 0), fmtNum(q.n, 0)) + test +
        "\n" + (q.replaceable === true ? uiText("replaceable", "교체 가능") : uiText("not replaceable", "교체 불가"));
    }

    // One lane per question that has labels, in the served order: the primary's accuracy (circle)
    // and the shadow's (square), joined. " *" after a name is the server's `significant_05`.
    function compareDumbbellHtml(questions, details) {
      const rows = questions.filter(hasAccuracies).slice(0, laneLimit());
      const f = laneFrame(rows.length, 20);
      let body = laneAxes(f, uiText("accuracy over labeled pairs", "정답이 있는 쌍의 정확도"));
      rows.forEach((q, i) => {
        const mid = f.mid(i), tip = compareTip(q);
        const primary = f.x(finite(q.primary_accuracy)), shadow = f.x(finite(q.shadow_accuracy));
        body += laneLabel(f, i, laneName(q.question_id, 18) + (q.mcnemar && q.mcnemar.significant_05 === true ? " *" : ""));
        body += `<line class="link" x1="${px(primary)}" y1="${px(mid)}" x2="${px(shadow)}" y2="${px(mid)}" />`;
        body += svgDots([{x: shadow, y: mid, tip}], "ser-2", "square");
        body += svgDots([{x: primary, y: mid, tip}], "ser-1", "circle");
      });
      return svgFrame({w: f.W, h: f.H, details, title: uiText("Paired accuracy by question, primary and shadow", "질문별 기본·섀도 모델 정확도"),
        desc: uiText("Per question, the primary model's and the shadow model's accuracy over the labeled pairs.", "질문마다 정답이 있는 쌍에서 두 모델의 정확도를 비교합니다.")}, body);
    }

    // Every question of the report as served; the two verdict columns are the page's words for the
    // served booleans, which are the export.
    function compareQuestionsTable(d) {
      const questions = d && d.shadow && Array.isArray(d.shadow.questions) ? d.shadow.questions : [];
      const rows = questions.map(q => {
        const m = q.mcnemar || null;
        return {
          question_id: q.question_id, primitive: q.primitive, primary_model: q.primary_model, shadow_model: q.shadow_model,
          n: q.n, n_labeled: q.n_labeled, flip_rate: q.flip_rate, mean_distance: q.mean_distance, max_distance: q.max_distance,
          primary_accuracy: q.primary_accuracy, shadow_accuracy: q.shadow_accuracy, accuracy_delta: q.accuracy_delta,
          a_only: m ? m.a_only : null, b_only: m ? m.b_only : null, p: m ? m.p : null, p_holm: m ? m.p_holm : null,
          significant_text: m ? (m.significant_05 === true ? "yes" : "no") : null, significant_05: m ? m.significant_05 : null,
          replaceable_text: q.replaceable === true ? "yes" : "no", replaceable: q.replaceable,
        };
      });
      return {
        spec: {id: "compare:questions", allRows: questions.some(hasAccuracies), caption: uiText("Compared questions", "비교한 질문"), file: "compare-questions", columns: [
          {key: "question_id", name: uiText("Question ID", "질문 ID"), kind: "text"},
          {key: "show", name: uiText("Show", "보기"), kind: "button", act: "compare-show", text: uiText("Show", "보기"), labelKey: "question_id", data: {qid: "question_id"}},
          {key: "primitive", name: uiText("Primitive", "예측 방식"), kind: "text"},
          {key: "primary_model", name: uiText("Primary model", "기본 모델"), kind: "text"},
          {key: "shadow_model", name: uiText("Shadow model", "섀도 모델"), kind: "text"},
          {key: "n", name: "n", kind: "num", digits: 0},
          {key: "n_labeled", name: uiText("Labeled n", "정답 수"), kind: "num", digits: 0},
          {key: "flip_rate", name: uiText("Flip rate", "반전율"), kind: "num", digits: 4},
          {key: "mean_distance", name: uiText("Mean distance", "평균 거리"), kind: "num", digits: 4},
          {key: "max_distance", name: uiText("Max distance", "최대 거리"), kind: "num", digits: 4},
          {key: "primary_accuracy", name: uiText("Primary accuracy", "기본 모델 정확도"), kind: "num", digits: 3},
          {key: "shadow_accuracy", name: uiText("Shadow accuracy", "섀도 모델 정확도"), kind: "num", digits: 3},
          {key: "accuracy_delta", name: uiText("Accuracy delta", "정확도 변화"), kind: "num", digits: 3},
          {key: "a_only", name: uiText("Only primary correct", "기본 모델만 정답"), kind: "num", digits: 0},
          {key: "b_only", name: uiText("Only shadow correct", "섀도 모델만 정답"), kind: "num", digits: 0},
          {key: "p", name: "p", kind: "p"},
          {key: "p_holm", name: "p (Holm)", kind: "p"},
          {key: "significant_text", name: uiText("Significant", "유의함"), kind: "text", showOnly: true, labels: yesNoLabels()},
          {key: "significant_05", name: "significant_05", kind: "text", exportOnly: true},
          {key: "replaceable_text", name: uiText("Replaceable", "교체 가능"), kind: "text", showOnly: true, labels: yesNoLabels()},
          {key: "replaceable", name: "replaceable", kind: "text", exportOnly: true},
        ]},
        rows,
      };
    }

    // A question's flipped pairs as the report lists them (answers and labels are booleans, option
    // names or levels: shown as text, exported as served).
    function compareFlippedTable(q) {
      return {
        spec: {id: "compare:flipped:" + q.question_id, caption: uiText("Flipped pairs of ", "반전된 쌍 ") + q.question_id, file: "compare-flipped-" + fileSafe(q.question_id), columns: [
          {key: "dataset", name: uiText("Dataset", "데이터셋"), kind: "text"},
          {key: "item_id", name: uiText("Item ID", "항목 ID"), kind: "text"},
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
          {key: "distance", name: uiText("Distance", "거리"), kind: "num", digits: 4},
          {key: "flipped", name: "flipped", kind: "text", exportOnly: true},
          {key: "primary_pred", name: uiText("Primary answer", "기본 모델 응답"), kind: "text"},
          {key: "shadow_pred", name: uiText("Shadow answer", "섀도 모델 응답"), kind: "text"},
          {key: "label", name: uiText("Label", "정답"), kind: "text"},
        ]},
        rows: Array.isArray(q.flipped_items) ? q.flipped_items : [],
      };
    }

    // The judge's agreement per criterion (the criteria are the keys of a mapping).
    function compareJudgeTable(j) {
      const rows = Object.entries((j && j.by_criterion) || {}).map(([criterion, st]) => ({
        criterion, n: st.n, exact: st.exact, within_one: st.within_one, weighted_kappa: st.weighted_kappa, bias: st.bias,
        pass_agreement: st.pass_agreement, passes_text: st.passes_bar === true ? uiText("PASS", "통과") : uiText("BELOW BAR", "기준 미달"), passes_bar: st.passes_bar,
      }));
      return {
        spec: {id: "compare:judge", caption: uiText("Judge agreement by criterion", "기준별 평가 일치도"), file: "judge-criteria", columns: [
          {key: "criterion", name: uiText("Criterion", "기준"), kind: "text"},
          {key: "n", name: "n", kind: "num", digits: 0},
          {key: "exact", name: uiText("Exact match", "완전 일치"), kind: "num", digits: 3},
          {key: "within_one", name: uiText("Within ±1", "±1 이내"), kind: "num", digits: 3},
          {key: "weighted_kappa", name: uiText("Weighted κ", "가중 κ"), kind: "num", digits: 3},
          {key: "bias", name: uiText("Bias (judge − human)", "편향 (자동 − 사람)"), kind: "num", digits: 3},
          {key: "pass_agreement", name: uiText("Pass agreement", "통과 일치율"), kind: "num", digits: 3},
          {key: "passes_text", name: uiText("Passes bar", "기준 충족"), kind: "text", showOnly: true},
          {key: "passes_bar", name: "passes_bar", kind: "text", exportOnly: true},
        ]},
        rows,
      };
    }

    // Every table the compare view can show for what it holds, by id.
    function compareTables(d) {
      const out = {};
      const add = t => { out[t.spec.id] = t; };
      const questions = d && d.shadow && Array.isArray(d.shadow.questions) ? d.shadow.questions : [];
      if (questions.length) add(compareQuestionsTable(d));
      questions.forEach(q => add(compareFlippedTable(q)));
      if (d && d.judge && d.judge.overall) add(compareJudgeTable(d.judge));
      return out;
    }

    // The overview: every question of the report, whatever question is chosen (the Holm-adjusted
    // p-values are over all of them).
    function compareOverviewHtml(d, cq, tstate) {
      const sh = d.shadow || {};
      const all = sh.questions || [];
      const labeled = all.filter(hasAccuracies);
      const replaceable = all.filter(q => q.replaceable === true).length;
      const domId = "compare-questions-table";
      const t = compareQuestionsTable(d);
      const unlabeled = all.length - labeled.length;
      const noLane = unlabeled ? uiText(" {0} of {1} questions have no labeled pair, so no accuracy and no lane; every question is in the table.", " 질문 {1}개 중 {0}개는 정답 쌍이 없어 차트에서 제외합니다. 표에는 모두 표시합니다.", unlabeled, all.length) : "";
      const chart = labeled.length ? chartFigure({
        legend: svgLegend([
          {name: uiText("primary", "기본 모델"), cls: "ser-1", shape: "circle", noLine: true},
          {name: uiText("shadow", "섀도 모델"), cls: "ser-2", shape: "square", noLine: true},
        ]),
        svg: compareDumbbellHtml(all, domId),
        caption: uiText("One lane per question, by question id: each model's accuracy over the question's labeled pairs (the primary record's label, the shadow's where the primary has none). ", "질문 ID순으로 두 모델의 정확도를 표시합니다. 기본 기록의 정답을 우선하고 없으면 섀도 기록의 정답을 사용합니다. ") +
          uiText("* after a question marks an exact two-sided McNemar test on the pairs only one model answered correctly, significant at 0.05 after a Holm adjustment for testing several questions ", "*는 한 모델만 맞힌 쌍의 양측 McNemar 정확 검정이 Holm 보정 후 유의수준 0.05를 충족함을 나타냅니다. ") +
          uiText("(every question that has a labeled pair).", "(정답 쌍이 있는 모든 질문 대상).") + laneLimitNote(labeled.length, uiText("questions with labels", "정답이 있는 질문")) + noLane +
          uiText(" Hover a mark for its numbers; the same values are in the Compared questions table.", " 표시에 마우스를 올리거나 비교한 질문 표에서 값을 확인하세요."),
      }) : `<div class="sub">${esc(noLane.trim())}</div>`;
      const listed = !cq && all.length > compareCardLimit()
        ? `<div class="sub" style="margin-top:8px">${uiText("{0} questions: choose one (Show, or the picker) to open its details.", "질문 {0}개 중 하나를 선택하거나 보기 버튼을 누르세요.", all.length)}</div>`
        : "";
      return `
        <div class="card">
          <h3>${uiText("Every compared question", "비교한 모든 질문")}</h3>
          <div class="sub" style="margin:0 0 12px">${uiText("{0} {1} compared: {2} replaceable · {3} not replaceable.\n            {4} pairs answered in both files; {5} answered only in the primary file, {6} only in the shadow file. {7}", "질문 {0}개 비교 · 교체 가능 {2} · 교체 불가 {3}. 양쪽 응답 {4}쌍 · 기본 모델만 {5}건 · 섀도 모델만 {6}건. {7}", all.length, all.length === 1 ? "question" : "questions", replaceable, all.length - replaceable, esc(fmtNum(sh.shared_pairs, 0)), esc(fmtNum(sh.primary_only, 0)), esc(fmtNum(sh.shadow_only, 0)), esc(answeredOnlyText()))}</div>
          ${chart}
          <div class="panel-block scroll-table">${tableHtml({...t.spec, domId}, t.rows, tstate)}</div>
          <div class="calib-note">${uiText("{0} Show opens one question; the picker above does the same.", "{0} 보기 버튼이나 위 목록에서 질문을 여세요.", esc(replaceableRuleText()))}</div>
          ${listed}
        </div>`;
    }

    // One question's card. `o.index` makes its DOM id unique in the view; `o.focusable` lets the
    // heading take the focus after Show.
    // A compared question's status badge, from the served `replaceable` (the card and the overview).
    function compareBadge(q) {
      return q.replaceable ? {cls: "badge-ok", text: uiText("Replaceable", "교체 가능")} : {cls: "badge-warn", text: uiText("Exceeds Flip/Drop Guard", "반전율 또는 정확도 하락 기준 초과")};
    }

    // The judge audit's status badge, from the served `passes_bar`.
    function judgeBadge(o) {
      return o.passes_bar === true ? {cls: "badge-ok", text: uiText("PASS", "통과")} : {cls: "badge-warn", text: uiText("BELOW BAR", "기준 미달")};
    }

    function compareCardHtml(q, o) {
      const m = q.mcnemar || null;
      const flips = compareFlips(q);
      const t = compareFlippedTable(q);
      const domId = "compare-flipped-table-" + Number(o.index || 0);
      const labeled = q.n_labeled > 0
        ? uiText("Accuracy over {0} labeled pairs of {1} ({2})", "정답 {0}쌍의 정확도 · {1} ({2})", esc(fmtNum(q.n_labeled, 0)), esc(fmtNum(q.n, 0)), esc(fmtPoints(q.accuracy_delta)))
        : uiText("No labeled pair: accuracy and McNemar's test need labels", "정답 쌍이 없어 정확도와 McNemar 검정을 계산할 수 없습니다");
      const verdict = m ? (m.significant_05 === true ? uiText("significant at 0.05 after Holm", "Holm 보정 후 0.05에서 유의함") : uiText("not significant at 0.05 after Holm", "Holm 보정 후 0.05에서 유의하지 않음")) : "";
      const flipped = t.rows.length ? `
          <div class="sub">${uiText("The report lists {0} of this question's {1} flipped pairs{2}.", "반전된 {1}쌍 중 {0}쌍 표시{2}.", t.rows.length, esc(fmtNum(flips, 0)), t.rows.length < flips ? uiText(": its first {0} in dataset, item order", ". 데이터셋과 항목 순으로 처음 {0}개", t.rows.length) : "")}</div>
          <div class="scroll-table">${tableHtml({...t.spec, domId}, t.rows, o.tstate)}</div>
          <div class="calib-note">${uiText("A flip is a different decision for the same item (noul: on different sides of 0.5, where 0.5 itself is a yes; choice: a different returned option; score: a different top level). Distance is |Δp| for noul and the total variation distance otherwise.", "같은 항목의 판단이 달라지면 반전입니다. noul은 0.5 이상 여부, choice는 선택지, score는 최상위 등급을 비교합니다. 거리는 noul의 경우 확률 차이의 절댓값, 그 외에는 총변동거리입니다.")}</div>`
        : `<div class="sub">${uiText("No flipped pair.", "반전된 쌍이 없습니다.")}</div>`;
      return `
        <div class="card">
          <h3${o.focusable ? ' tabindex="-1"' : ''}>${uiText("Shadow Comparison: ", "섀도 모델 비교 ")}<span class="badge badge-info badge-id">${esc(q.question_id)}</span> (${esc(q.primitive)}, n=${q.n})</h3>
          <div class="grid-3">
            <div>
              <div class="sub">${uiText("{0} vs {1} Accuracy", "{0} 대 {1} 정확도", esc(q.primary_model), esc(q.shadow_model))}</div>
              <div class="kpi">${q.primary_accuracy !== null ? (q.primary_accuracy*100).toFixed(1)+'%' : uiText("N/A", "해당 없음")} → ${q.shadow_accuracy !== null ? (q.shadow_accuracy*100).toFixed(1)+'%' : uiText("N/A", "해당 없음")}</div>
              <span class="sub">${labeled}</span>
            </div>
            <div>
              <div class="sub">${uiText("Decision Flip Rate", "판단 반전율")}</div>
              <div class="kpi">${(q.flip_rate * 100).toFixed(2)}%</div>
              <span class="badge ${compareBadge(q).cls}">${compareBadge(q).text}</span>
              <div class="sub" style="margin-top:4px">${uiText("Mean |Δp| / TVD: {0} · max {1}", "평균 절대 확률 차이 / TVD {0} · 최대 {1}", q.mean_distance.toFixed(4), esc(fmtNum(q.max_distance, 4)))}</div>
            </div>
            <div>
              <div class="sub">${uiText("McNemar Exact Test (Holm Adjusted)", "McNemar 정확 검정 (Holm 보정)")}</div>
              <div class="kpi">p_holm = ${q.mcnemar ? fmtP(q.mcnemar.p_holm) : uiText("N/A", "해당 없음")}</div>
              <span class="sub">${m ? uiText("Only primary correct: {0} · only shadow correct: {1} · unadjusted p = {2} · {3}", "기본 모델만 정답 {0} · 섀도 모델만 정답 {1} · 보정 전 p = {2} · {3}", esc(fmtNum(m.a_only, 0)), esc(fmtNum(m.b_only, 0)), fmtP(m.p), verdict) : ''}</span>
            </div>
          </div>
          <div class="panel-block">${flipped}</div>
        </div>`;
    }

    function judgeCardHtml(j, tstate) {
      const o = j.overall;
      const t = compareJudgeTable(j);
      return `
        <div class="card">
          <h3>${uiText("Rubric Judge Audit (Quadratic-Weighted κ = {0}, Pass/Fail Agreement = {1})", "평가기준표 감사 (이차 가중 κ = {0}, 통과 일치율 = {1})", fmtKappa(o.weighted_kappa), esc(fmtRate(o.pass_agreement)))}</h3>
          <div class="grid-3">
            <div>
              <div class="sub">${uiText("Graded items, every criterion", "모든 기준의 채점 항목")}</div>
              <div class="kpi">${esc(fmtNum(o.n, 0))}</div>
              <span class="badge ${judgeBadge(o).cls}">${judgeBadge(o).text}</span>
            </div>
            <div>
              <div class="sub">${uiText("Exact match · within ±1", "완전 일치 · ±1 이내")}</div>
              <div class="kpi">${esc(fmtRate(o.exact))} · ${esc(fmtRate(o.within_one))}</div>
            </div>
            <div>
              <div class="sub">${uiText("Bias (judge − human)", "편향 (자동 − 사람)")}</div>
              <div class="kpi">${esc(fmtSigned(o.bias, 3))}</div>
            </div>
          </div>
          ${tableHtml({...t.spec, domId: "compare-judge-table"}, t.rows, tstate)}
          <div class="calib-note">${esc(judgeRuleText())}</div>
        </div>`;
    }

    function renderCompare(d, cq, opts) {
      const tstate = (opts && opts.tstate) || {};
      const all = d.shadow ? (d.shadow.questions || []) : [];
      const j = d.judge;
      const picker = all.length ? questionPickerHtml("compare-question", all, cq, uiText("All shadow-compared questions", "섀도 비교한 모든 질문")) : "";

      // A report whose file could not be read is a card in its place, never the words for no file.
      let shadowHtml = unreadFilesHtml(unreadFiles(d, "compare_records"), uiText("The two models are not compared. The judge audit is a separate report.", "두 모델을 비교하지 못했습니다. 평가자 감사는 별도의 보고서입니다."));
      // Both files present but nothing to pair is not the same as no files.
      if (d.shadow && d.shadow.shared_pairs === 0) {
        shadowHtml = `<div class="card">${uiText("No items shared between the two record files ({0} primary only, {1} shadow only). {2}", "공통 항목이 없습니다 (기본 전용 {0}, 섀도 전용 {1}). {2}", d.shadow.primary_only, d.shadow.shadow_only, esc(answeredOnlyText()))}</div>`;
      } else if (all.length) {
        // One question when one is chosen; else every question while they are few, and none (the
        // overview is the list) when they are many.
        const open = cq ? all.filter(q => q.question_id === cq) : (all.length > compareCardLimit() ? [] : all);
        shadowHtml = compareOverviewHtml(d, cq, tstate) +
          (cq && !open.length ? questionMissingHtml(cq, uiText("shadow comparison", "섀도 비교")) : open.map((q, index) => compareCardHtml(q, {index, focusable: Boolean(cq), tstate})).join(""));
      }

      let judgeHtml = unreadFilesHtml(unreadFiles(d, "judge_grades"), uiText("The judge audit is not shown. The comparison is a separate report.", "평가자 감사를 표시하지 못했습니다. 모델 비교는 별도의 보고서입니다."));
      const audited = Boolean(j && j.overall);
      if (audited) {
        judgeHtml = judgeCardHtml(j, tstate);
      }

      if (audited && cq) {
        judgeHtml = `<div class="sub" style="margin:0 0 8px">${uiText("The judge audit covers every graded item; the question filter does not apply to it.", "평가자 감사는 모든 채점 항목을 포함하며 질문 필터가 적용되지 않습니다.")}</div>` + judgeHtml;
      }
      // A file of a role this page does not know: which report it feeds is unknown, so it comes first.
      const other = unreadFiles(d).filter(x => x.role !== "compare_records" && x.role !== "judge_grades");
      const otherHtml = unreadFilesHtml(other, uiText("This view may be incomplete without it.", "이 파일이 없어 화면이 불완전할 수 있습니다."));
      return (otherHtml + shadowHtml + judgeHtml) ? otherHtml + picker + shadowHtml + judgeHtml :
        emptyViewHtml(uiText("No shadow comparison records or judge grades found.", "섀도 비교 기록이나 평가 점수가 없습니다."),
          uiText("The comparison pairs records.jsonl with a second model's answers to the same items (records_kev.jsonl) and needs both. The judge audit reads judge_grades.jsonl, your judge's and people's grades.", "섀도 비교는 records.jsonl과 같은 항목에 대한 다른 모델의 응답(records_kev.jsonl)을 짝지으며 두 파일이 모두 필요합니다. 평가자 감사는 자동 평가와 사람의 점수를 담은 judge_grades.jsonl을 읽습니다."));
    }

