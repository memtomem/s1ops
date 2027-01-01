    // --- question lint and probe coherence ---------------------------------------------------------
    // Pure builders over one /api/lint response. The page decides nothing here: the counts are the
    // served `counts`, a rule's title is the catalog's entry for that id, and the probe rates are
    // the report's. No point is marked as a flip (the report serves rates, not a per-item verdict).
    async function loadLint(ctx = {}) {
      const d = await fetchJson("/api/lint", ctx.signal);
      if (isStale(ctx)) return;
      document.getElementById("lint-container").innerHTML = renderLint(d, ctx.opts ? ctx.opts() : {});
      if (ctx.keep) ctx.keep(d);
      return unreadOutcome(d, uiText("Lint", "질문 검사"));
    }

    // Where a severity sorts: errors first. A key of the page's rows, never a column, so no export
    // carries it.
    function severityRank(severity) {
      return severity === "error" ? 0 : (severity === "warning" ? 1 : (severity === "info" ? 2 : 3));
    }

    // Points of a probe group a chart draws and its table lists, at most.
    function scatterLimit() {
      return 2000;
    }

    // The items of a probe group the page shows: its first scatterLimit() points in the report's
    // order. Both charts and the table are built from this one list, so every mark has its row.
    function probeShown(p) {
      return (Array.isArray(p.points) ? p.points : []).slice(0, scatterLimit());
    }

    // The rule catalog's titles and fixes in Korean, by the English text served: a rule whose words the
    // server has changed is shown as served until its entry here follows. A finding's own message is the
    // server's sentence and stays as it is. Sorting and exports keep the English, as for every label.
    function lintRuleLabels() {
      return {
        "file or question does not parse": "파일 또는 질문을 해석할 수 없음",
        "Fix the shape so the question schema accepts it.": "질문 스키마에 맞게 형식을 고치세요.",
        "Choice option count outside 2..255": "Choice 선택지 수가 2~255 범위를 벗어남",
        "Keep 2 to 255 options: split a larger set into rounds of <= 254 plus a catch-all and merge winners in code.": "선택지는 2~255개로 구성하세요. 255개를 넘으면 여러 묶음으로 나눠 묶음마다 선택지를 최대 254개 두고 기타 선택지를 하나 더하세요. 각 묶음에서 선택된 결과는 코드에서 합치세요.",
        "no room for a reserved catch-all slot": "예약된 기타 선택지 자리가 없음",
        "Keep options at 255 minus the slots your caller appends (e.g. none_of_the_above), or set `LintConfig(reserved_slots=...)`.": "호출 코드가 추가하는 선택지(예: none_of_the_above)까지 합쳐 255개를 넘지 않게 하거나 `LintConfig(reserved_slots=...)`를 설정하세요.",
        "Score levels outside 2..10": "Score 단계 수가 2~10 범위를 벗어남",
        "Use 2 to 10 ordered levels; put finer distinctions in code.": "순서가 있는 단계를 2~10개로 쓰고, 더 세밀한 구분은 코드에서 하세요.",
        "negation inside a Noul": "Noul 안의 부정 표현",
        "Ask a Choice with the negated case as its own option (e.g. asserted / negated / hypothetical).": "부정인 경우를 별도 선택지로 둔 Choice로 물으세요(예: asserted / negated / hypothetical).",
        "double negation": "이중 부정",
        "Rephrase positively; if the negated case matters, make it an explicit Choice option.": "긍정문으로 바꾸세요. 부정인 경우가 중요하면 Choice의 선택지로 따로 두세요.",
        "counting or arithmetic asked of the model": "모델에 개수 세기나 계산을 요구함",
        "Count, sum or compare numbers in code; ask the model only the per-item judgment.": "개수를 세거나 합계를 구하고 수치를 비교하는 일은 코드에서 처리하세요. 모델에는 각 항목에 대한 판단만 요청하세요.",
        "date comparison or ordering": "날짜 비교 또는 순서 판단",
        "Parse and compare dates in code; pass the result or ask about content only.": "날짜는 코드에서 해석해 비교하세요. 그 결과를 넘기거나 내용만 물으세요.",
        "more than one judgment in one question": "한 질문에 판단이 둘 이상",
        "Split into one question per judgment in the same fan-out request, and combine the answers in code.": "판단마다 질문을 하나씩 나눠 한 요청에 함께 보내고, 답은 코드에서 합치세요.",
        "asks the model to generate text": "모델에 글 생성을 요구함",
        "System 1 models return a typed decision, not text. Use an LLM to generate, or ask a closed question.": "System 1 모델은 글이 아니라 정해진 형식의 판단 결과를 반환합니다. 글 생성은 LLM에 맡기거나 답변 범위가 정해진 질문을 하세요.",
        "indirect or positional reference": "항목을 간접적으로 가리키거나 위치로 지칭함",
        "Resolve which item is meant in code and pass that item explicitly.": "어느 항목을 뜻하는지 코드에서 정해 그 항목을 직접 넘기세요.",
        "plan / intent question as a Noul": "계획이나 의도를 묻는 Noul",
        "Negated or hypothetical mentions (\"has no plans to...\") are the Lyon trap: ask a Choice with asserted / negated / hypothetical options.": "부정이나 가정으로 언급된 경우(\"…할 계획이 없다\")에 답이 틀리기 쉽습니다. asserted / negated / hypothetical 선택지를 둔 Choice로 물으세요.",
        "duplicate Choice label": "Choice 라벨 중복",
        "JSON keeps only the last duplicate key; rename or merge the options.": "JSON은 중복된 키 중 마지막 것만 남깁니다. 선택지 이름을 바꾸거나 합치세요.",
        "Choice labels differ only in case, spacing or separators": "Choice 라벨이 대소문자, 공백, 구분 기호만 다름",
        "Merge them or make the difference meaningful; near-identical labels split probability mass.": "선택지를 합치거나 의미가 분명히 구별되도록 이름을 바꾸세요. 이름이 거의 같으면 선택지 사이에 확률이 분산됩니다.",
        "no Choice option is described": "설명이 있는 Choice 선택지가 없음",
        "Describe at least the options whose names could be read more than one way.": "적어도 이름이 여러 뜻으로 읽힐 수 있는 선택지에는 설명을 붙이세요.",
        "no catch-all Choice option": "기타 선택지가 없는 Choice",
        "Add an option such as \"other\" or \"none_of_the_above\" so an item that fits nothing is not forced into a label.": "\"other\"나 \"none_of_the_above\" 같은 선택지를 넣어, 어디에도 맞지 않는 항목이 억지로 한 라벨에 들어가지 않게 하세요.",
        "Score levels mix dimensions": "Score 단계에 여러 기준이 섞임",
        "Measure one dimension per Score; ask a second Score for the other dimension.": "Score 하나로는 한 가지 기준만 평가하세요. 다른 기준은 별도의 Score 질문으로 평가하세요.",
        "Score levels are numeric quantities": "Score 단계가 수량임",
        "The answer is a probability-weighted level position, not a count; count in code.": "답은 개수가 아니라, 각 단계의 번호를 해당 단계의 확률로 가중 평균한 값입니다. 개수는 코드에서 세세요.",
        "inverse Noul pair": "서로 반대인 Noul 쌍",
        "Ask one of the two and derive the other as 1 - p; separate questions are not held to p + q = 1.": "둘 중 하나만 묻고 다른 하나의 확률은 1 - p로 구하세요. 따로 물으면 p + q = 1이 성립한다고 보장할 수 없습니다.",
        "instructions and criteria contradict": "지시문과 판단 기준이 서로 어긋남",
        "Make the criteria describe the same polarity and range as the instructions.": "지시문과 판단 기준의 긍정·부정 방향과 평가 범위를 일치시키세요.",
        "question type does not match the instructions": "질문 유형이 지시문과 맞지 않음",
        "Use Noul for yes/no, Choice for which-one, Score for how-much on a rubric.": "예/아니요에는 Noul, 여럿 중 하나에는 Choice, 채점 기준에 따른 정도에는 Score를 쓰세요.",
        "mostly non-ASCII text": "ASCII가 아닌 문자가 대부분임",
        "Non-English text is handled \"but not equally well\": validate this question on labeled data in its language.": "영어가 아닌 글도 처리되지만 영어만큼 잘 처리되지는 않습니다. 이 질문을 그 언어의 정답 데이터로 검증하세요.",
      };
    }

    // The findings as served (the export), with the catalog's title and "(file)" for a file-level
    // finding as the page's own columns.
    function lintFindingsTable(d) {
      const titles = new Map((d.rules || []).map(r => [r.id, r.title]));
      const rows = (d.findings || []).map(f => ({
        rule: f.rule, rule_title: titles.has(f.rule) ? titles.get(f.rule) : null, severity: f.severity, rank: severityRank(f.severity),
        question_text: f.question === null || f.question === undefined ? uiText("(file)", "(파일)") : f.question, question: f.question,
        question_id: f.question_id, message: f.message, fix: f.fix, evidence: f.evidence,
      }));
      return {
        spec: {id: "lint:findings", caption: uiText("Findings", "검사 결과"), file: "lint-findings", columns: [
          {key: "rule", name: uiText("Rule", "규칙"), kind: "text"},
          {key: "rule_title", name: uiText("Rule title", "규칙 이름"), kind: "text", showOnly: true, wide: true, labels: lintRuleLabels()},
          {key: "severity", name: uiText("Severity", "심각도"), kind: "text", sortBy: "rank"},
          {key: "question_text", name: uiText("Question", "질문"), kind: "text", showOnly: true},
          {key: "question", name: "question", kind: "text", exportOnly: true},
          {key: "question_id", name: uiText("Question ID", "질문 ID"), kind: "text"},
          {key: "message", name: uiText("Message", "메시지"), kind: "text", wide: true},
          {key: "fix", name: uiText("Fix", "수정 방법"), kind: "text", wide: true, labels: lintRuleLabels()},
          {key: "evidence", name: uiText("Evidence", "근거"), kind: "text"},
        ]},
        rows,
      };
    }

    // The rule catalog as served. `counted` adds how many of the listed findings each rule has:
    // only for a questions file that was read (without one every count would be a 0 for a file
    // nobody linted).
    function lintRulesTable(d, counted) {
      const findings = d.findings || [];
      const rows = (d.rules || []).map(r => ({
        id: r.id, severity: r.severity, rank: severityRank(r.severity), title: r.title, fix: r.fix,
        findings: findings.filter(f => f.rule === r.id).length,
      }));
      const columns = [
        {key: "id", name: uiText("Rule", "규칙"), kind: "text"},
        {key: "severity", name: uiText("Severity", "심각도"), kind: "text", sortBy: "rank"},
        {key: "title", name: uiText("Title", "제목"), kind: "text", wide: true, labels: lintRuleLabels()},
        {key: "fix", name: uiText("Fix", "수정 방법"), kind: "text", wide: true, labels: lintRuleLabels()},
      ];
      if (counted) columns.push({key: "findings", name: uiText("Unsuppressed findings", "표시한 결과"), kind: "num", digits: 0, showOnly: true});
      return {spec: {id: "lint:rules", caption: uiText("Rule catalog", "규칙 목록"), file: "lint-rules", columns}, rows};
    }

    function lintProbesTable(d) {
      const rows = (d.probe_audit || []).map(p => ({
        probe_question: p.probe_question, model_served: p.model_served, n_states: p.n_states,
        mean_twin_gap: p.mean_twin_gap, max_twin_gap: p.max_twin_gap, twin_flip_rate: p.twin_flip_rate,
        mean_inverse_error: p.mean_inverse_error, max_inverse_error: p.max_inverse_error, inverse_flip_rate: p.inverse_flip_rate,
        inverse_source: p.inverse_source,
      }));
      return {
        spec: {id: "lint:probes", caption: uiText("Probe groups", "검사 그룹"), file: "probe-groups", columns: [
          {key: "probe_question", name: uiText("Probe question", "검사 질문"), kind: "text"},
          {key: "model_served", name: uiText("Model served", "응답 모델"), kind: "text"},
          {key: "n_states", name: uiText("Items", "항목"), kind: "num", digits: 0},
          {key: "mean_twin_gap", name: uiText("Mean twin gap", "쌍둥이 문항 평균 차이"), kind: "num", digits: 4},
          {key: "max_twin_gap", name: uiText("Max twin gap", "쌍둥이 문항 최대 차이"), kind: "num", digits: 4},
          {key: "twin_flip_rate", name: uiText("Twin flip rate", "쌍둥이 문항 반전율"), kind: "num", digits: 3},
          {key: "mean_inverse_error", name: uiText("Mean inverse error", "역문항 평균 오차"), kind: "num", digits: 4},
          {key: "max_inverse_error", name: uiText("Max inverse error", "역문항 최대 오차"), kind: "num", digits: 4},
          {key: "inverse_flip_rate", name: uiText("Inverse flip rate", "역문항 반전율"), kind: "num", digits: 3},
          {key: "inverse_source", name: uiText("Inverse wording", "역문항 표현"), kind: "text"},
        ]},
        rows,
      };
    }

    // A probe group's name for a caption or a chart's title (plain text): its place in the report
    // first, since two names joined by a separator could be another group's.
    function probeGroupName(p, index) {
      return uiText("group ", "그룹 ") + (Number(index) + 1) + ": " + [p.probe_question, p.model_served].join(" · ");
    }

    // How many of a group's shown items have the other probe's answer: with none, no chart is drawn.
    function probeAnswered(p, kind) {
      const key = probeRole(kind).key;
      return probeShown(p).filter(pt => typeof pt[key] === "number" && Number.isFinite(pt[key])).length;
    }

    // A probe group's shown items. The id holds the group as a JSON pair, for the same reason.
    function lintPointsTable(p, index) {
      return {
        spec: {id: "lint:points:" + JSON.stringify([p.probe_question, p.model_served]), allRows: ["twin", "inverse"].some(kind => probeAnswered(p, kind) > 0), caption: uiText("Items of ", "항목 ") + probeGroupName(p, index),
          file: "probe-items-" + fileSafe([p.probe_question, p.model_served].join("-")), columns: [
            {key: "dataset", name: uiText("Dataset", "데이터셋"), kind: "text"},
            {key: "item_id", name: uiText("Item ID", "항목 ID"), kind: "text"},
            {key: "p_noul", name: uiText("p (as asked)", "p (원문)"), kind: "num", digits: 4},
            {key: "p_twin_yes", name: uiText("p (twin yes)", "p (쌍둥이 문항 예)"), kind: "num", digits: 4},
            {key: "twin_gap", name: uiText("Twin gap", "쌍둥이 문항 차이"), kind: "num", digits: 4},
            {key: "p_inverse", name: uiText("p (inverse)", "p (역문항)"), kind: "num", digits: 4},
            {key: "inverse_sum", name: uiText("Inverse sum", "역문항 합"), kind: "num", digits: 4},
          ]},
        rows: probeShown(p),
      };
    }

    // Every table the lint view shows for what it holds, by id.
    function lintTables(d) {
      const out = {};
      const add = t => { out[t.spec.id] = t; };
      const read = d && d.questions_file !== null && d.questions_file !== undefined;
      if (read) add(lintFindingsTable(d));
      add(lintRulesTable(d || {}, read));
      if (((d && d.probe_audit) || []).length) add(lintProbesTable(d));
      ((d && d.probe_audit) || []).forEach((p, index) => add(lintPointsTable(p, index)));
      return out;
    }

    // The answer a probe chart sets against the question as asked: its key in a point and its names.
    function probeRole(kind) {
      return kind === "twin"
        ? {key: "p_twin_yes", article: uiText("a twin", "쌍둥이 문항"), axis: uiText("p (yes) of the twin", "쌍둥이 문항 p(예)"), title: uiText("Twin coherence of ", "쌍둥이 문항 일관성 "), ref: uiText("y = x (the two answers agree)", "y = x (응답 일치)")}
        : {key: "p_inverse", article: uiText("an inverse", "역문항"), axis: uiText("p of the inverse", "역문항 p"), title: uiText("Inverse coherence of ", "역문항 일관성 "), ref: uiText("y = 1 − x (the two answers sum to 1)", "y = 1 − x (두 응답의 합이 1)")};
    }

    // An item's tooltip line in a probe chart (plain text: the chart kit escapes it).
    function probeTip(pt, kind) {
      const item = (pt.dataset === null || pt.dataset === undefined ? "" : String(pt.dataset) + " · ") + String(pt.item_id);
      const rest = kind === "twin"
        ? uiText(", twin p(yes) ", ", 쌍둥이 문항 p(예) ") + fmtNum(pt.p_twin_yes, 4) + uiText(", gap ", ", 차이 ") + fmtNum(pt.twin_gap, 4)
        : uiText(", inverse p ", ", 역문항 p ") + fmtNum(pt.p_inverse, 4) + uiText(", sum ", ", 합 ") + fmtNum(pt.inverse_sum, 4);
      return item + ": p " + fmtNum(pt.p_noul, 4) + rest;
    }

    // One probe role against the question as asked, a dot per shown item that has that answer, on
    // a square plot (both axes 0..1, gridlines at the quarters, so the 0.5 lines mark the sides a
    // flip is counted on) with the line coherent answers lie on.
    function probeScatterHtml(p, shown, kind, details, index) {
      const W = 460, ml = 52, mr = 14, mt = 12, side = W - ml - mr;
      const role = probeRole(kind);
      const x = scaleLinear(0, 1, ml, ml + side), y = scaleLinear(0, 1, mt + side, mt);
      const ticks = [0, 0.25, 0.5, 0.75, 1];
      const pts = shown.filter(pt => typeof pt[role.key] === "number" && Number.isFinite(pt[role.key]));
      const at = pt => ({x: x(finite(pt.p_noul)), y: y(finite(pt[role.key]))});
      let body = svgAxes({x, y, xTicks: ticks, yTicks: ticks, left: ml, right: ml + side, top: mt, bottom: mt + side,
        digits: 2, xName: uiText("p of the question as asked", "원래 질문의 p"), yName: role.axis});
      const from = kind === "twin" ? 0 : 1;
      body += `<line class="ref" x1="${px(x(0))}" y1="${px(y(from))}" x2="${px(x(1))}" y2="${px(y(1 - from))}" />`;
      body += svgDots(pts.map(at), "ser-1", "small");
      body += svgHits(pointSpots(pts, at).map(s => ({x: s.x, y: s.y,
        tip: s.items.slice(0, 8).map(pt => probeTip(pt, kind)).join("\n") + (s.items.length > 8 ? uiText("\n+{0} more at this point (all are in the table)", "\n외 {0}개 (표에서 모두 확인)", s.items.length - 8) : "")})));
      return svgFrame({w: W, h: mt + side + 40, details, title: role.title + probeGroupName(p, index),
        desc: uiText("The probability of the question as asked (x) against the {0} (y) for {1} items, with the reference line {2}.", "원래 질문의 확률(x)과 {0}(y)를 {1}개 항목에서 비교합니다. 기준선은 {2}입니다.", role.axis, pts.length, role.ref)}, body);
    }

    // What the probe statistics mean, for a reader who has not seen a probe (plain text).
    function probeRuleText() {
      return uiText("A probe asks one question three ways: as it is (noul, probability p), as a yes / no choice (its twin, p_yes), and negated (its inverse, p_inverse). ", "같은 질문을 원문(noul, p), 예/아니요 선택형(p_yes), 부정형 역문항(p_inverse)으로 묻습니다. ") +
        uiText("A coherent model gives p ≈ p_yes and p + p_inverse ≈ 1. Twin gap = |p − p_yes|; inverse error = |p + p_inverse − 1|. ", "일관된 모델은 p ≈ p_yes, p + p_inverse ≈ 1입니다. 쌍둥이 문항 차이는 절댓값(p − p_yes), 역문항 오차는 절댓값(p + p_inverse − 1)입니다. ") +
        uiText("A twin flip is the two answers on different sides of 0.5; an inverse flip is the question and its inverse on the same side (0.5 itself counts as the upper side). ", "0.5를 기준으로 쌍둥이 응답이 서로 다른 쪽이거나 역문항이 같은 쪽이면 반전입니다. 0.5는 상단에 포함됩니다. ") +
        uiText("Items counts the items with an answered noul probe. Inverse wording: supplied (the question's own), generated (\"Is it false that: ...\"), or empty when the group's inverse records do not all carry one tag.", "noul 응답이 있는 항목만 집계합니다. 역문항 표현은 직접 제공, 자동 생성 또는 태그가 다른 경우 빈칸입니다.");
    }

    // One probe group: its two charts and its items. `index` makes its DOM id unique in the view.
    function probeBlockHtml(p, index, tstate) {
      const all = Array.isArray(p.points) ? p.points : [];
      const shown = probeShown(p);
      const head = `<h4 class="block-head">${uiText("Group {0}: {1} · {2} ({3} items with a noul answer)", "그룹 {0} · {1} · {2} (noul 응답 {3}건)", Number(index) + 1, esc(p.probe_question), esc(p.model_served), esc(fmtNum(p.n_states, 0)))}</h4>`;
      if (!all.length) {
        return head + `<div class="sub">${uiText("No item of this group has an answered noul probe, so there is nothing to pair.", "noul 응답이 없어 비교할 수 없습니다.")}</div>`;
      }
      const domId = "lint-points-table-" + Number(index);
      const cut = all.length > shown.length
        ? `<div class="sub" style="margin:0 0 8px">${uiText("This group has {0} items; the page shows the first {1} in the report's order. ", "항목 {0}개 중 보고서 순서대로 첫 {1}개를 표시합니다. ", all.length, shown.length)}<code>s1 lint probe-audit</code>${uiText(" prints every item.", " 명령으로 전체를 확인하세요.")}</div>`
        : "";
      const figure = kind => {
        const role = probeRole(kind);
        const k = probeAnswered(p, kind);
        const count = uiText("{0} of the {1} items shown have {2} answer.", "표시한 {1}건 중 {0}건에 {2} 응답이 있습니다.", k, shown.length, role.article);
        if (!k) return `<div class="sub">${count}</div>`;
        const where = kind === "twin"
          ? uiText("A twin flip lies in the upper-left or lower-right quarter.", "쌍둥이 문항 반전은 왼쪽 위 또는 오른쪽 아래에 있습니다.")
          : uiText("An inverse flip lies in the lower-left or upper-right quarter.", "역문항 반전은 왼쪽 아래 또는 오른쪽 위에 있습니다.");
        return chartFigure({legend: svgLegend([{name: role.ref, cls: "ref"}]), svg: probeScatterHtml(p, shown, kind, domId, index),
          caption: uiText("One dot per item. Coherent answers lie on the dashed line. {0} {1} Hover a dot for its item; the same values are in the Items table.", "점 하나가 한 항목입니다. 일관된 응답은 점선 위에 있습니다. {0} {1} 점에 마우스를 올리거나 항목 표를 확인하세요.", where, count)});
      };
      const t = lintPointsTable(p, index);
      return `${head}${cut}
          <div class="grid-2">
            <div>${figure("twin")}</div>
            <div>${figure("inverse")}</div>
          </div>
          <div class="panel-block scroll-table">${tableHtml({...t.spec, domId}, t.rows, tstate)}</div>`;
    }

    function lintFindingsCardHtml(d, tstate) {
      if (d.questions_file === null || d.questions_file === undefined) {
        return `<div class="card"><h3>${uiText("Static Question Lint Diagnostics", "질문 정적 검사")}</h3><div class="sub">${uiText("No questions file found in this workspace (questions.json): nothing was linted.", "questions.json이 없어 검사하지 않았습니다.")}</div></div>`;
      }
      const c = d.counts || {};
      const n = Number(d.n_findings);
      const t = lintFindingsTable(d);
      const counters = [["error", "badge-err"], ["warning", "badge-warn"], ["info", "badge-info"], ["suppressed", "badge-none"]]
        .map(([key, cls]) => `<span class="badge ${cls}">${key === "suppressed" ? uiText("suppressed", "숨김") : key} ${esc(fmtNum(c[key], 0))}</span>`).join(" · ");
      const table = t.rows.length
        ? `<div class="panel-block scroll-table">${tableHtml(t.spec, t.rows, tstate)}</div>
          <div class="calib-note">${uiText("Evidence names the section of the research report a rule rests on; that report is not shipped with s1ops.", "근거는 각 규칙의 연구 보고서 절을 가리킵니다. 보고서는 제품에 포함되지 않습니다.")}</div>`
        : `<div class="sub">${uiText("No unsuppressed finding in this file.", "표시할 검사 결과가 없습니다.")}</div>`;
      return `
        <div class="card">
          <h3>${uiText("Static Question Lint Diagnostics ({0} {1})", "질문 정적 검사 ({0}건)", n, n === 1 ? "finding" : "findings")}</h3>
          <div class="sub">${uiText("File: ", "파일 ")}<span class="mono">${esc(d.questions_file)}</span></div>
          <div style="margin:8px 0 4px">${counters}</div>
          <div class="sub" style="margin:0 0 8px">${uiText("Suppressed findings are silenced by the questions file's own ignore lists (", "질문 파일의 무시 목록에 있는 결과는 숨깁니다 (")}<code>x-s1-lint</code> / <code>x-jev-lint</code>${uiText("); they are counted, not listed (", "). 개수만 집계합니다 (")}<code>s1 lint check --format json</code>${uiText(" lists them).", " 에서 전체 확인).")}</div>
          ${table}
        </div>`;
    }

    function lintProbeCardHtml(d, tstate) {
      const probes = d.probe_audit || [];
      const head = `<h3>${uiText("Probe Coherence Audit (Noul vs Yes/No Twin &amp; Polarity Inverse Sum)", "응답 일관성 검사 (선택형과 역문항 비교)")}</h3>`;
      const unread = unreadFiles(d, "probe_records");
      if (unread.length) {
        // Above this card, not the view: the findings do not read the probe file.
        return unreadFilesHtml(unread, uiText("The question findings do not depend on it.", "질문 정적 검사 결과에는 영향이 없습니다.")) +
          `<div class="card">${head}<div class="sub">${uiText("The probe records file could not be read: whether it holds a probe group is unknown.", "검사 기록 파일을 읽지 못해 검사 그룹이 있는지 알 수 없습니다.")}</div></div>`;
      }
      if (!probes.length) {
        return `<div class="card">${head}<div class="sub">${uiText("No probe coherence group: the probe records file is missing or holds no answered record with a ", "검사 기록 파일이 없거나 다음 조건에 맞는 응답이 없습니다 ")}<code>probe_role</code>.</div></div>`;
      }
      const t = lintProbesTable(d);
      return `
        <div class="card">
          ${head}
          ${tableHtml({...t.spec, domId: "lint-probes-table"}, t.rows, tstate)}
          <div class="calib-note">${esc(probeRuleText())}</div>
          ${probes.map((p, index) => probeBlockHtml(p, index, tstate)).join("")}
        </div>`;
    }

    function lintRulesCardHtml(d, tstate) {
      const read = d.questions_file !== null && d.questions_file !== undefined;
      const t = lintRulesTable(d, read);
      const counted = read ? uiText(" Unsuppressed findings counts the findings listed above; a rule with 0 may still have suppressed ones.", " 표시한 결과가 0건이어도 숨긴 항목이 있을 수 있습니다.") : uiText(" No questions file was read, so no rule has a count.", " 질문 파일이 없어 규칙별 건수가 없습니다.");
      return `
        <div class="card">
          <h3>${uiText("Lint rules", "검사 규칙")}</h3>
          <div class="scroll-table">${tableHtml({...t.spec, domId: "lint-rules-table"}, t.rows, tstate)}</div>
          <div class="calib-note">${uiText("Every rule ", "전체 규칙 ")}<code>s1 lint check</code>${uiText(" knows (JL000 to JL060, with gaps); ", " 지원 목록 (JL000~JL060 중 일부 제외). ")}<code>s1 lint rules</code>${uiText(" prints the same list.{0}", " 명령에서도 확인할 수 있습니다.{0}", counted)}</div>
        </div>`;
    }

    function renderLint(d, opts) {
      const tstate = (opts && opts.tstate) || {};
      return lintFindingsCardHtml(d, tstate) + lintProbeCardHtml(d, tstate) + lintRulesCardHtml(d, tstate);
    }

