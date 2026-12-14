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
    }

    // A view's own picker over the names its report holds (`label` and `allLabel` are the page's
    // words), the chosen one selected. A chosen name the report does not hold gets an entry of its
    // own, so the picker never shows "all" as chosen while a card says the name is missing, and
    // choosing "all" is then a change.
    function pickerHtml(act, label, names, chosen, allLabel) {
      const missing = chosen && !names.includes(chosen) ? `<option value="${esc(chosen)}" selected>Not found: ${esc(chosen)}</option>` : "";
      const options = names.map(name => {
        const selected = name === chosen ? " selected" : "";
        return `<option value="${esc(name)}"${selected}>${esc(name)}</option>`;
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
      return pickerHtml(act, "Question", questions.map(q => q.question_id), chosen, allLabel);
    }

    // The question a link chose but the report does not hold is said so, never swapped for another.
    function questionMissingHtml(chosen, report) {
      return `<div class="card state-card"><strong>No question ${esc(chosen)} in the ${report}.</strong> Choose another question, or all questions.</div>`;
    }

    // With no question chosen, more compared questions than this are listed, not opened: each
    // card holds a table of up to 50 flipped pairs.
    function compareCardLimit() {
      return 6;
    }

    // The report's guard, in words (a test holds the two numbers to compare_records' defaults).
    function replaceableRuleText() {
      return "Replaceable: flip rate at most 3% and, where the pairs have labels, the shadow's accuracy at most 2 points under the primary's.";
    }

    // Why a count of one side's records is not a count of that file's rows (plain text).
    function answeredOnlyText() {
      return "A record without a response is not compared, so an item whose probe failed on one side counts as answered only on the other.";
    }

    // The judge's bar, in words (a test holds its numbers to the route's pass level and
    // judge.agreement's defaults).
    function judgeRuleText() {
      return "Pass is a grade of 3 or more. Pass agreement is the share of items on which the judge and the human agree about reaching it, " +
        "so it is 100% when both put every item under 3, whatever the grades. The bar: weighted κ at least 0.70 and pass agreement at least 95%. " +
        "κ is undefined (N/A) when both graders give every item of a criterion the same grade. Bias is the mean of judge − human.";
    }

    // A difference of two rates in percentage points, signed; "N/A" for a non-number.
    function fmtPoints(v) {
      return typeof v === "number" && Number.isFinite(v) ? (v >= 0 ? "+" : "") + (v * 100).toFixed(1) + " points" : "N/A";
    }

    // A signed number to `digits` places; "N/A" for a non-number.
    function fmtSigned(v, digits) {
      return typeof v === "number" && Number.isFinite(v) ? (v >= 0 ? "+" : "") + v.toFixed(digits) : "N/A";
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
        ? "\nonly primary correct " + fmtNum(m.a_only, 0) + ", only shadow correct " + fmtNum(m.b_only, 0) +
          "\np = " + pText(m.p) + ", Holm-adjusted p = " + pText(m.p_holm) + ", " + (m.significant_05 === true ? "significant" : "not significant") + " at 0.05"
        : "";
      return String(q.question_id) + "\nprimary " + String(q.primary_model) + ": " + fmtRate(q.primary_accuracy) +
        "\nshadow " + String(q.shadow_model) + ": " + fmtRate(q.shadow_accuracy) + " (" + fmtPoints(q.accuracy_delta) + ")" +
        "\nover " + fmtNum(q.n_labeled, 0) + " labeled pairs of " + fmtNum(q.n, 0) + test +
        "\n" + (q.replaceable === true ? "replaceable" : "not replaceable");
    }

    // One lane per question that has labels, in the served order: the primary's accuracy (circle)
    // and the shadow's (square), joined. " *" after a name is the server's `significant_05`.
    function compareDumbbellHtml(questions, details) {
      const rows = questions.filter(hasAccuracies).slice(0, laneLimit());
      const f = laneFrame(rows.length, 20);
      let body = laneAxes(f, "accuracy over labeled pairs");
      rows.forEach((q, i) => {
        const mid = f.mid(i), tip = compareTip(q);
        const primary = f.x(finite(q.primary_accuracy)), shadow = f.x(finite(q.shadow_accuracy));
        body += laneLabel(f, i, laneName(q.question_id, 18) + (q.mcnemar && q.mcnemar.significant_05 === true ? " *" : ""));
        body += `<line class="link" x1="${px(primary)}" y1="${px(mid)}" x2="${px(shadow)}" y2="${px(mid)}" />`;
        body += svgDots([{x: shadow, y: mid, tip}], "ser-2", "square");
        body += svgDots([{x: primary, y: mid, tip}], "ser-1", "circle");
      });
      return svgFrame({w: f.W, h: f.H, details, title: "Paired accuracy by question, primary and shadow",
        desc: "Per question, the primary model's and the shadow model's accuracy over the labeled pairs."}, body);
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
        spec: {id: "compare:questions", caption: "Compared questions", file: "compare-questions", columns: [
          {key: "question_id", name: "Question ID", kind: "text"},
          {key: "show", name: "Show", kind: "button", act: "compare-show", text: "Show", labelKey: "question_id", data: {qid: "question_id"}},
          {key: "primitive", name: "Primitive", kind: "text"},
          {key: "primary_model", name: "Primary model", kind: "text"},
          {key: "shadow_model", name: "Shadow model", kind: "text"},
          {key: "n", name: "n", kind: "num", digits: 0},
          {key: "n_labeled", name: "Labeled n", kind: "num", digits: 0},
          {key: "flip_rate", name: "Flip rate", kind: "num", digits: 4},
          {key: "mean_distance", name: "Mean distance", kind: "num", digits: 4},
          {key: "max_distance", name: "Max distance", kind: "num", digits: 4},
          {key: "primary_accuracy", name: "Primary accuracy", kind: "num", digits: 3},
          {key: "shadow_accuracy", name: "Shadow accuracy", kind: "num", digits: 3},
          {key: "accuracy_delta", name: "Accuracy delta", kind: "num", digits: 3},
          {key: "a_only", name: "Only primary correct", kind: "num", digits: 0},
          {key: "b_only", name: "Only shadow correct", kind: "num", digits: 0},
          {key: "p", name: "p", kind: "p"},
          {key: "p_holm", name: "p (Holm)", kind: "p"},
          {key: "significant_text", name: "Significant", kind: "text", showOnly: true},
          {key: "significant_05", name: "significant_05", kind: "text", exportOnly: true},
          {key: "replaceable_text", name: "Replaceable", kind: "text", showOnly: true},
          {key: "replaceable", name: "replaceable", kind: "text", exportOnly: true},
        ]},
        rows,
      };
    }

    // A question's flipped pairs as the report lists them (answers and labels are booleans, option
    // names or levels: shown as text, exported as served).
    function compareFlippedTable(q) {
      return {
        spec: {id: "compare:flipped:" + q.question_id, caption: "Flipped pairs of " + q.question_id, file: "compare-flipped-" + fileSafe(q.question_id), columns: [
          {key: "dataset", name: "Dataset", kind: "text"},
          {key: "item_id", name: "Item ID", kind: "text"},
          {key: "question_id", name: "question_id", kind: "text", exportOnly: true},
          {key: "primitive", name: "primitive", kind: "text", exportOnly: true},
          {key: "distance", name: "Distance", kind: "num", digits: 4},
          {key: "flipped", name: "flipped", kind: "text", exportOnly: true},
          {key: "primary_pred", name: "Primary answer", kind: "text"},
          {key: "shadow_pred", name: "Shadow answer", kind: "text"},
          {key: "label", name: "Label", kind: "text"},
        ]},
        rows: Array.isArray(q.flipped_items) ? q.flipped_items : [],
      };
    }

    // The judge's agreement per criterion (the criteria are the keys of a mapping).
    function compareJudgeTable(j) {
      const rows = Object.entries((j && j.by_criterion) || {}).map(([criterion, st]) => ({
        criterion, n: st.n, exact: st.exact, within_one: st.within_one, weighted_kappa: st.weighted_kappa, bias: st.bias,
        pass_agreement: st.pass_agreement, passes_text: st.passes_bar === true ? "PASS" : "BELOW BAR", passes_bar: st.passes_bar,
      }));
      return {
        spec: {id: "compare:judge", caption: "Judge agreement by criterion", file: "judge-criteria", columns: [
          {key: "criterion", name: "Criterion", kind: "text"},
          {key: "n", name: "n", kind: "num", digits: 0},
          {key: "exact", name: "Exact match", kind: "num", digits: 3},
          {key: "within_one", name: "Within ±1", kind: "num", digits: 3},
          {key: "weighted_kappa", name: "Weighted κ", kind: "num", digits: 3},
          {key: "bias", name: "Bias (judge − human)", kind: "num", digits: 3},
          {key: "pass_agreement", name: "Pass agreement", kind: "num", digits: 3},
          {key: "passes_text", name: "Passes bar", kind: "text", showOnly: true},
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
      const noLane = unlabeled ? ` ${unlabeled} of ${all.length} questions have no labeled pair, so no accuracy and no lane; every question is in the table.` : "";
      const chart = labeled.length ? chartFigure({
        legend: svgLegend([
          {name: "primary", cls: "ser-1", shape: "circle", noLine: true},
          {name: "shadow", cls: "ser-2", shape: "square", noLine: true},
        ]),
        svg: compareDumbbellHtml(all, domId),
        caption: "One lane per question, by question id: each model's accuracy over the question's labeled pairs (the primary record's label, the shadow's where the primary has none). " +
          "* after a question marks an exact two-sided McNemar test on the pairs only one model answered correctly, significant at 0.05 after a Holm adjustment for testing several questions " +
          "(every question that has a labeled pair)." + laneLimitNote(labeled.length, "questions with labels") + noLane +
          " Hover a mark for its numbers; the same values are in the Compared questions table.",
      }) : `<div class="sub">${esc(noLane.trim())}</div>`;
      const listed = !cq && all.length > compareCardLimit()
        ? `<div class="sub" style="margin-top:8px">${all.length} questions: choose one (Show, or the picker) to open its details.</div>`
        : "";
      return `
        <div class="card">
          <h3>Every compared question</h3>
          <div class="sub" style="margin:0 0 12px">${all.length} ${all.length === 1 ? "question" : "questions"} compared: ${replaceable} replaceable · ${all.length - replaceable} not replaceable.
            ${esc(fmtNum(sh.shared_pairs, 0))} pairs answered in both files; ${esc(fmtNum(sh.primary_only, 0))} answered only in the primary file, ${esc(fmtNum(sh.shadow_only, 0))} only in the shadow file. ${esc(answeredOnlyText())}</div>
          ${chart}
          <div class="panel-block scroll-table">${tableHtml({...t.spec, domId, allRows: true}, t.rows, tstate)}</div>
          <div class="calib-note">${esc(replaceableRuleText())} Show opens one question; the picker above does the same.</div>
          ${listed}
        </div>`;
    }

    // One question's card. `o.index` makes its DOM id unique in the view; `o.focusable` lets the
    // heading take the focus after Show.
    // A compared question's status badge, from the served `replaceable` (the card and the overview).
    function compareBadge(q) {
      return q.replaceable ? {cls: "badge-ok", text: "Replaceable"} : {cls: "badge-warn", text: "Exceeds Flip/Drop Guard"};
    }

    // The judge audit's status badge, from the served `passes_bar`.
    function judgeBadge(o) {
      return o.passes_bar === true ? {cls: "badge-ok", text: "PASS"} : {cls: "badge-warn", text: "BELOW BAR"};
    }

    function compareCardHtml(q, o) {
      const m = q.mcnemar || null;
      const flips = compareFlips(q);
      const t = compareFlippedTable(q);
      const domId = "compare-flipped-table-" + Number(o.index || 0);
      const labeled = q.n_labeled > 0
        ? `Accuracy over ${esc(fmtNum(q.n_labeled, 0))} labeled pairs of ${esc(fmtNum(q.n, 0))} (${esc(fmtPoints(q.accuracy_delta))})`
        : "No labeled pair: accuracy and McNemar's test need labels";
      const verdict = m ? (m.significant_05 === true ? "significant at 0.05 after Holm" : "not significant at 0.05 after Holm") : "";
      const flipped = t.rows.length ? `
          <div class="sub">The report lists ${t.rows.length} of this question's ${esc(fmtNum(flips, 0))} flipped pairs${t.rows.length < flips ? `: its first ${t.rows.length} in dataset, item order` : ""}.</div>
          <div class="scroll-table">${tableHtml({...t.spec, domId}, t.rows, o.tstate)}</div>
          <div class="calib-note">A flip is a different decision for the same item (noul: on different sides of 0.5, where 0.5 itself is a yes; choice: a different returned option; score: a different top level). Distance is |Δp| for noul and the total variation distance otherwise.</div>`
        : `<div class="sub">No flipped pair.</div>`;
      return `
        <div class="card">
          <h3${o.focusable ? ' tabindex="-1"' : ''}>Shadow Comparison: <span class="badge badge-info badge-id">${esc(q.question_id)}</span> (${esc(q.primitive)}, n=${q.n})</h3>
          <div class="grid-3">
            <div>
              <div class="sub">${esc(q.primary_model)} vs ${esc(q.shadow_model)} Accuracy</div>
              <div class="kpi">${q.primary_accuracy !== null ? (q.primary_accuracy*100).toFixed(1)+'%' : 'N/A'} → ${q.shadow_accuracy !== null ? (q.shadow_accuracy*100).toFixed(1)+'%' : 'N/A'}</div>
              <span class="sub">${labeled}</span>
            </div>
            <div>
              <div class="sub">Decision Flip Rate</div>
              <div class="kpi">${(q.flip_rate * 100).toFixed(2)}%</div>
              <span class="badge ${compareBadge(q).cls}">${compareBadge(q).text}</span>
              <div class="sub" style="margin-top:4px">Mean |Δp| / TVD: ${q.mean_distance.toFixed(4)} · max ${esc(fmtNum(q.max_distance, 4))}</div>
            </div>
            <div>
              <div class="sub">McNemar Exact Test (Holm Adjusted)</div>
              <div class="kpi">p_holm = ${q.mcnemar ? fmtP(q.mcnemar.p_holm) : 'N/A'}</div>
              <span class="sub">${m ? `Only primary correct: ${esc(fmtNum(m.a_only, 0))} · only shadow correct: ${esc(fmtNum(m.b_only, 0))} · unadjusted p = ${fmtP(m.p)} · ${verdict}` : ''}</span>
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
          <h3>Rubric Judge Audit (Quadratic-Weighted κ = ${fmtKappa(o.weighted_kappa)}, Pass/Fail Agreement = ${esc(fmtRate(o.pass_agreement))})</h3>
          <div class="grid-3">
            <div>
              <div class="sub">Graded items, every criterion</div>
              <div class="kpi">${esc(fmtNum(o.n, 0))}</div>
              <span class="badge ${judgeBadge(o).cls}">${judgeBadge(o).text}</span>
            </div>
            <div>
              <div class="sub">Exact match · within ±1</div>
              <div class="kpi">${esc(fmtRate(o.exact))} · ${esc(fmtRate(o.within_one))}</div>
            </div>
            <div>
              <div class="sub">Bias (judge − human)</div>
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
      const picker = all.length ? questionPickerHtml("compare-question", all, cq, "All shadow-compared questions") : "";

      let shadowHtml = "";
      // Both files present but nothing to pair is not the same as no files.
      if (d.shadow && d.shadow.shared_pairs === 0) {
        shadowHtml = `<div class="card">No items shared between the two record files (${d.shadow.primary_only} primary only, ${d.shadow.shadow_only} shadow only). ${esc(answeredOnlyText())}</div>`;
      } else if (all.length) {
        // One question when one is chosen; else every question while they are few, and none (the
        // overview is the list) when they are many.
        const open = cq ? all.filter(q => q.question_id === cq) : (all.length > compareCardLimit() ? [] : all);
        shadowHtml = compareOverviewHtml(d, cq, tstate) +
          (cq && !open.length ? questionMissingHtml(cq, "shadow comparison") : open.map((q, index) => compareCardHtml(q, {index, focusable: Boolean(cq), tstate})).join(""));
      }

      let judgeHtml = '';
      if (j && j.overall) {
        judgeHtml = judgeCardHtml(j, tstate);
      }

      if (judgeHtml && cq) {
        judgeHtml = '<div class="sub" style="margin:0 0 8px">The judge audit covers every graded item; the question filter does not apply to it.</div>' + judgeHtml;
      }
      return (shadowHtml + judgeHtml) ? picker + shadowHtml + judgeHtml :
        `<div class="card">No shadow comparison records or judge grades found.</div>`;
    }

