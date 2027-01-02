    // --- view state -----------------------------------------------------------------------------
    // One snapshot, kept in the URL hash (only what differs from the defaults), so a link opens the
    // same view and Back restores the previous one. Picker positions, input values and what applies
    // where are derived from it.

    function viewNames() {
      return ["overview", "calib", "policy", "lint", "slices", "compare", "drift", "checkpoints", "review"];
    }

    // Each view's loader and container, whether the group filter applies, and why not when it does not.
    // `projects` is a registry's list (`s1 web --db`, at /p/): no hash names it (`viewNames`), and it
    // is the one view of that page (`stateFromLocation`).
    function viewDefs() {
      return {
        overview: {loader: loadOverview, container: "overview-container", group: false, note: uiText("the overview counts the whole workspace", "개요는 작업 공간 전체를 집계합니다")},
        calib: {loader: loadAudit, container: "calib-container", group: true, note: ""},
        policy: {loader: loadPolicy, container: "policy-container", group: true, note: ""},
        lint: {loader: loadLint, container: "lint-container", group: false, note: uiText("lint reads the questions file, not groups", "그룹과 관계없이 질문 파일을 검사합니다")},
        slices: {loader: loadSlicesAndLabels, container: "slices-container", group: true, note: ""},
        compare: {loader: loadCompare, container: "compare-container", group: false, note: uiText("pick a question in the view; p_holm is adjusted across every question", "질문을 선택하세요. p_holm은 모든 질문을 대상으로 보정합니다")},
        drift: {loader: loadDrift, container: "drift-container", group: false, note: uiText("pick a question in the view; the summary counts every question, labeled or not", "질문을 선택하세요. 요약은 정답 유무와 관계없이 모든 질문을 포함합니다")},
        checkpoints: {loader: loadCheckpoints, container: "checkpoints-container", group: false, note: uiText("pick a checkpoint in the view; a checkpoint is a model name across every records file", "체크포인트를 선택하세요. 같은 모델 이름의 기록을 모든 파일에서 모읍니다")},
        review: {loader: loadReview, container: "review-container", group: false, note: uiText("the review sheet asks one question; no group applies", "검토 시트는 질문 하나만 다룹니다")},
        projects: {loader: loadProjects, container: "projects-container", group: false, note: uiText("a project is a workspace; a group belongs to one", "프로젝트는 작업 공간이며 그룹은 그 안에 속합니다")},
      };
    }

    // The views a group opens in, by name, in step order: the three the group filter applies to, and
    // Compare and Drift, which open the group's question.
    function groupLinkViews() {
      return [["calib", uiText("Calibration", "신뢰도 보정")], ["policy", uiText("Simulator", "자동 분류 시뮬레이터")], ["slices", uiText("Slices", "구간 분석")], ["compare", uiText("Compare", "비교")], ["drift", uiText("Drift", "드리프트")]];
    }

    // Buttons that open a group in the other views (`open-group`: the group filter and both
    // questions follow it). Each is named by its view and the group, so a card's buttons are told
    // apart from another card's.
    function groupLinksHtml(g, here) {
      const key = [g.question_id, g.model_served, g.primitive];
      if (key.some(v => typeof v !== "string" || !v)) return "";
      const name = key.join(" · ");
      const buttons = groupLinkViews().filter(([view]) => view !== here).map(([view, text]) =>
        `<button type="button" class="tool" data-act="open-group" data-qid="${escAttr(g.question_id)}" data-model="${escAttr(g.model_served)}" data-prim="${escAttr(g.primitive)}" data-view="${view}" aria-label="${esc(text + ": " + name)}">${text}</button>`);
      return `<div class="group-links" role="group" aria-label="${esc(uiText("Open {0} in another view", "{0} 다른 화면에서 열기", name))}"><span class="sub">${uiText("Open in", "다른 화면에서 열기")}</span>${buttons.join("")}</div>`;
    }

    function driftNoGroupReason(ref, cur) {
      if (!ref.length && !cur.length) {
        return uiText("Neither side has an answered record, so this question has no group: open it in", "양쪽 모두 응답 기록이 없어 그룹을 특정할 수 없습니다. 다음에서 열기");
      }
      if (!ref.length) {
        return uiText("The reference side has no answered record, so this question is no one group: open it in", "기준 쪽에 응답 기록이 없어 단일 그룹으로 볼 수 없습니다. 다음에서 열기");
      }
      if (!cur.length) {
        return uiText("The current side has no answered record, so this question is no one group: open it in", "현재 쪽에 응답 기록이 없어 단일 그룹으로 볼 수 없습니다. 다음에서 열기");
      }
      if (ref.length > 1 || cur.length > 1) {
        const count = n => uiText(n + (n === 1 ? " model" : " models"), "모델 " + n + "개");
        return uiText("Reference records name {0} and current records {1}, so this question is no one group: open it in", "기준 기록은 {0}, 현재 기록은 {1}이므로 단일 그룹으로 볼 수 없습니다. 다음에서 열기", count(ref.length), count(cur.length));
      }
      if (ref[0] !== cur[0]) {
        return uiText("Reference and current records name different models, so this question spans two groups: open it in", "기준 기록과 현재 기록의 응답 모델이 서로 달라 단일 그룹으로 볼 수 없습니다. 다음에서 열기");
      }
      return uiText("This question has an incomplete group key, so open it in", "이 질문은 그룹 정보가 완전하지 않습니다. 다음에서 열기");
    }

    // The same for a drift question, which pools its models: the group views only when the report
    // names the same one model on both sides (the question's one group; a side without an answered
    // record names none, and a model only one side names may have no group in the other's file), and
    // otherwise Compare alone, which opens the question and sets no group.
    function driftLinksHtml(q) {
      const side = v => Array.isArray(v) ? v : [];
      const ref = side(q.ref_models), cur = side(q.cur_models);
      if (ref.length === 1 && cur.length === 1 && ref[0] === cur[0]) {
        const links = groupLinksHtml({question_id: q.question_id, model_served: ref[0], primitive: q.primitive}, "drift");
        if (links) return links;
      }
      if (typeof q.question_id !== "string" || !q.question_id) return "";
      return `<div class="group-links" role="group" aria-label="${esc(uiText("Open {0} in another view", "{0} 다른 화면에서 열기", q.question_id))}"><span class="sub">${esc(driftNoGroupReason(ref, cur))}</span>` +
        `<button type="button" class="tool" data-act="open-question" data-qid="${escAttr(q.question_id)}" data-view="compare" aria-label="${esc(uiText("Compare: ", "비교 ") + q.question_id)}">${uiText("Compare", "비교")}</button></div>`;
    }

    function defaultState() {
      return {view: "overview", qid: "", model: "", prim: "", dq: "", cq: "", ck: "", dist: "", lo: 0.25, hi: 0.75, cs1: 0.00004, cs2: 0.004, budget: 0.10, nboot: 200, cbins: "mass", fdrq: 0.1, topk: 15, item: 1};
    }

    // The slices view's pickers: the false discovery rates (inside /api/slices' 0.001..0.50) and
    // the ranking sizes (inside /api/labelaudit's 1..100) it offers.
    function fdrChoices() {
      return [0.01, 0.05, 0.1, 0.2];
    }

    function topkChoices() {
      return [15, 30, 50, 100];
    }

    // The calibration view's bootstrap sizes: its picker's options, all inside /api/audit's 20..2000.
    function nbootChoices() {
      return [100, 200, 500, 1000, 2000];
    }

    // With no group chosen, more labeled groups than this are listed instead of bootstrapping each.
    function auditListLimit() {
      return 6;
    }

    // With no group chosen, more labeled groups than this are listed in Slices instead of rendering
    // two charts and two tables per group.
    function slicesListLimit() {
      return 12;
    }

    // A number from the hash: finite and clamped to [min, max], else the default.
    function hashNumber(raw, fallback, min, max) {
      if (raw === null || raw === "") return fallback;
      const v = Number(raw);
      if (!Number.isFinite(v)) return fallback;
      return Math.min(max, Math.max(min, v));
    }

    // The band sliders' representable ranges, matching inp-tau-low and inp-tau-high min/max.
    function bandSliderBounds() {
      return {loMin: 0.05, loMax: 0.90, hiMin: 0.10, hiMax: 0.95};
    }

    // A band end on the sliders' 0.05 step.
    function bandStep(v) {
      return Number((Math.round(v * 20) / 20).toFixed(2));
    }

    // The state a hash names. Every value is checked here; none reaches innerHTML from the hash.
    function parseHash(hash) {
      const st = defaultState();
      const text = String(hash || "").replace(/^#\/?/, "");
      const cut = text.indexOf("?");
      const view = cut < 0 ? text : text.slice(0, cut);
      const params = new URLSearchParams(cut < 0 ? "" : text.slice(cut + 1));
      if (viewNames().includes(view)) st.view = view;
      ["qid", "model", "prim", "dq", "cq", "ck"].forEach(k => { st[k] = params.get(k) || ""; });
      const dist = params.get("dist");
      st.dist = dist === "true" || dist === "false" ? dist : "";
      // The simulator's own input ranges and step, and a band whose ends do not cross (the server
      // sorts a crossed pair, so the labels would show another band than the one evaluated).
      const bounds = bandSliderBounds();
      const lo = bandStep(hashNumber(params.get("lo"), st.lo, bounds.loMin, bounds.loMax));
      const hi = bandStep(hashNumber(params.get("hi"), st.hi, bounds.hiMin, bounds.hiMax));
      st.lo = Math.min(lo, hi);
      st.hi = Math.max(lo, hi);
      st.cs1 = hashNumber(params.get("cs1"), st.cs1, 0, 1e6);
      st.cs2 = hashNumber(params.get("cs2"), st.cs2, 0, 1e6);
      st.budget = hashNumber(params.get("budget"), st.budget, 0, 1);
      // One of the picker's sizes, else the default (never a size the picker cannot show).
      const nboot = Number(params.get("nboot"));
      if (nbootChoices().includes(nboot)) st.nboot = nboot;
      if (params.get("cbins") === "width") st.cbins = "width";
      const fdrq = Number(params.get("fdrq"));
      if (fdrChoices().includes(fdrq)) st.fdrq = fdrq;
      const topk = Number(params.get("topk"));
      if (topkChoices().includes(topk)) st.topk = topk;
      // The review sheet's item: a whole number written plainly (not `1e2`, not ` 2`), checked against
      // the sheet once it is loaded (`reviewItem`).
      const item = params.get("item");
      if (item !== null && /^[1-9][0-9]*$/.test(item) && Number.isSafeInteger(Number(item))) st.item = Number(item);
      return st;
    }

    function formatHash(st) {
      const d = defaultState();
      const params = new URLSearchParams();
      ["qid", "model", "prim", "dq", "cq", "ck", "dist", "lo", "hi", "cs1", "cs2", "budget", "nboot", "cbins", "fdrq", "topk", "item"].forEach(k => {
        if (st[k] !== d[k]) params.set(k, String(st[k]));
      });
      const query = params.toString();
      if (st.view === d.view && !query) return "";
      return "#/" + st.view + (query ? "?" + query : "");
    }

    // The state an address names: its hash's, except on a registry's page, which has one view that
    // no hash, edited link or Back can leave.
    function stateFromLocation(hash, pathname) {
      if (pageScope(pathname).kind === "registry") return {...defaultState(), view: "projects"};
      return parseHash(hash);
    }

    // Where the chosen group stands: "none" (no group), "invalid" (part of a triple, or a primitive
    // that is not one), "loading" or "error" (the labeled groups are not known), "unknown" (a whole
    // triple that is not a labeled group), or "ok" with its position in the groups.
    function resolveGroup(st, groups, groupsState) {
      const parts = [st.qid, st.model, st.prim];
      if (parts.every(v => !v)) return {status: "none", index: -1};
      if (parts.some(v => !v) || !["noul", "choice", "score"].includes(st.prim)) return {status: "invalid", index: -1};
      if (groupsState !== "ok") return {status: groupsState, index: -1};
      const index = (groups || []).findIndex(g => g.question_id === st.qid && g.model_served === st.model && g.primitive === st.prim);
      return index < 0 ? {status: "unknown", index: -1} : {status: "ok", index};
    }

    // A group view requests only with no group chosen or with its group found, so it never falls
    // back to another group.
    function groupReady(resolved) {
      return resolved.status === "none" || resolved.status === "ok";
    }

    // Shared mode decision for views that list labeled groups instead of loading every group at
    // once when no group is chosen and the workspace has more groups than `limit`.
    function groupListMode(resolved, groups, groupsState, limit, normal) {
      if (resolved.status !== "none") return normal;
      if (groupsState === "loading") return "wait";
      if (groupsState !== "ok") return "error";
      return (groups || []).length > limit ? "list" : normal;
    }

    // What the calibration view does: "audit" (request /api/audit), "list" (no group chosen and
    // more labeled groups than auditListLimit(): list them, request nothing), "wait" (no group
    // chosen and the groups still loading) or "error" (no group chosen and the groups failed to
    // load: a transient failure must not turn into bootstrapping every group).
    function auditMode(resolved, groups, groupsState) {
      return groupListMode(resolved, groups, groupsState, auditListLimit(), "audit");
    }

    // What the slices view does: "slices" (request /api/slices and /api/labelaudit), "list" (no
    // group chosen and more labeled groups than slicesListLimit(): list them and request only
    // /api/labelaudit), "wait" (groups still loading) or "error" (groups failed to load).
    function slicesMode(resolved, groups, groupsState) {
      return groupListMode(resolved, groups, groupsState, slicesListLimit(), "slices");
    }

    function auditModeHtml(mode, error) {
      if (mode === "wait") {
        return `<div class="card state-card"><strong>${uiText("Waiting for the labeled groups.", "정답이 있는 그룹을 기다리는 중입니다.")}</strong>${uiText(" With more than {0} groups this view lists them instead of bootstrapping every one.", " 그룹이 {0}개를 초과하므로 일괄 재표집 대신 목록을 표시합니다.", auditListLimit())}</div>`;
      }
      return `<div class="card state-card"><strong>${uiText("The labeled groups could not be loaded", "정답이 있는 그룹을 불러오지 못했습니다")}</strong>${uiText(" ({0}), so this view does not know whether auditing every group is a small request, and requests nothing. Refresh to retry.", " ({0}). 전체 분석 규모를 확인할 수 없어 요청하지 않았습니다. 새로고침하세요.", esc(error))}</div>`;
    }

    function slicesModeHtml(mode, error) {
      if (mode === "wait") {
        return `<div class="card state-card"><strong>${uiText("Waiting for the labeled groups.", "정답이 있는 그룹을 기다리는 중입니다.")}</strong>${uiText(" With more than {0} groups this view lists them instead of rendering every group's charts and tables.", " 그룹이 {0}개를 초과하므로 차트와 표 대신 목록을 표시합니다.", slicesListLimit())}</div>`;
      }
      return `<div class="card state-card"><strong>${uiText("The labeled groups could not be loaded", "정답이 있는 그룹을 불러오지 못했습니다")}</strong>${uiText(" ({0}), so this view does not know whether rendering every group is small, and requests nothing. Refresh to retry.", " ({0}). 표시할 데이터 규모를 확인할 수 없습니다. 새로고침하세요.", esc(error))}</div>`;
    }

    function groupParams(st, resolved) {
      return resolved.status === "ok" ? {question_id: st.qid, model_served: st.model, primitive: st.prim} : {};
    }

    // A path with its non-empty parameters; no "?" when there are none.
    function apiUrl(path, params) {
      const query = new URLSearchParams();
      Object.entries(params || {}).forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== "") query.set(k, String(v));
      });
      const text = query.toString();
      return text ? path + "?" + text : path;
    }

    // The filter bar's note for a view (shown with textContent).
    function filterNote(view, resolved, st) {
      const def = viewDefs()[view];
      if (!def.group) return uiText("The group filter does not apply here: ", "그룹 필터가 적용되지 않습니다. ") + def.note + ".";
      const triple = [st.qid, st.model, st.prim].join(" · ");
      if (resolved.status === "none") {
        return view === "policy" ? uiText("No group chosen: the simulator runs on the default group (first noul, else first).", "선택한 그룹이 없어 기본 그룹을 사용합니다. 첫 noul 그룹이 없으면 첫 그룹을 사용합니다.") : uiText("All labeled groups.", "정답이 있는 모든 그룹입니다.");
      }
      if (resolved.status === "loading") return uiText("Loading the labeled groups…", "그룹을 불러오는 중…");
      if (resolved.status === "error") return uiText("The labeled groups could not be loaded; Refresh to retry, or clear the group.", "그룹을 불러오지 못했습니다. 새로고침하거나 그룹을 해제하세요.");
      if (resolved.status === "invalid") return uiText("The link names an incomplete or invalid group (", "링크의 그룹 정보가 올바르지 않습니다 (") + triple + uiText("); clear it to continue.", "). 그룹을 해제하세요.");
      if (resolved.status === "unknown") return uiText("Not a labeled group in this workspace: ", "이 작업 공간에 정답이 있는 그룹이 아닙니다 ") + triple + uiText(". Clear it to continue.", ". 그룹을 해제하세요.");
      return "";
    }

    // What a group view shows instead of requesting while its group is unresolved.
    function groupBlockedHtml(resolved) {
      const what = {
        loading: uiText("Waiting for the labeled groups.", "정답이 있는 그룹을 기다리는 중입니다."),
        error: uiText("The labeled groups could not be loaded.", "그룹을 불러오지 못했습니다."),
        invalid: uiText("The group in the link is incomplete or invalid.", "링크의 그룹 정보가 올바르지 않습니다."),
        unknown: uiText("The group in the link is not a labeled group in this workspace.", "링크의 그룹에 정답이 없거나 작업 공간에 없습니다."),
      }[resolved.status] || "";
      return `<div class="card state-card"><strong>${what}</strong>${uiText(" Nothing is requested until the group is resolved, so this view never shows another group instead. ", " 그룹을 확인할 때까지 요청을 보내지 않습니다. ")}<em>${uiText("Clear group", "그룹 해제")}</em>${uiText(" in the filter bar shows every group.", " 버튼으로 모든 그룹을 표시할 수 있습니다.")}</div>`;
    }

    // Arrow keys, Home and End move between the views (the tab list's roving focus).
    function nextViewIndex(key, index, count) {
      if (key === "ArrowDown" || key === "ArrowRight") return (index + 1) % count;
      if (key === "ArrowUp" || key === "ArrowLeft") return (index - 1 + count) % count;
      if (key === "Home") return 0;
      if (key === "End") return count - 1;
      return -1;
    }

    function nextTheme(mode) {
      return {system: "light", light: "dark", dark: "system"}[mode] || "system";
    }

    // The viewer's theme choice is a per-browser convenience; storage may be unavailable.
    function readTheme() {
      try {
        const mode = localStorage.getItem("s1ops:v1:theme");
        return mode === "light" || mode === "dark" ? mode : "system";
      } catch (_) {
        return "system";
      }
    }

    function applyTheme(mode) {
      if (mode === "system") delete document.documentElement.dataset.theme;
      else document.documentElement.dataset.theme = mode;
      document.querySelector("#btn-theme .btn-text").textContent = uiText("Theme: " + mode, "테마 · " + ({system: "시스템", dark: "다크 모드", light: "라이트 모드"})[mode]);
      try {
        if (mode === "system") localStorage.removeItem("s1ops:v1:theme");
        else localStorage.setItem("s1ops:v1:theme", mode);
      } catch (_) {}
    }

    function nextDensity(mode) {
      return mode === "compact" ? "comfortable" : "compact";
    }

    // Row density, like the theme, is a per-browser convenience; storage may be unavailable.
    function readDensity() {
      try {
        return localStorage.getItem("s1ops:v1:density") === "compact" ? "compact" : "comfortable";
      } catch (_) {
        return "comfortable";
      }
    }

    function applyDensity(mode) {
      if (mode === "compact") document.documentElement.dataset.density = "compact";
      else delete document.documentElement.dataset.density;
      document.getElementById("btn-density").setAttribute("aria-pressed", mode === "compact" ? "true" : "false");
      try {
        if (mode === "compact") localStorage.setItem("s1ops:v1:density", "compact");
        else localStorage.removeItem("s1ops:v1:density");
      } catch (_) {}
    }

    // Each workspace file the workbench reads (keys as /api/overview's `files`): its default name,
    // the views it feeds, and what writes it, shown when it is missing.
    function fileInfo() {
      return {
        records: {file: "records.jsonl", views: uiText("Calibration, Simulator, Slices, Compare, Drift", "신뢰도 보정, 자동 분류 시뮬레이터, 구간 분석, 비교, 드리프트"), producer: uiText("s1 probe (or your own records)", "s1 probe 또는 직접 수집한 기록")},
        fits: {file: "fits.json", views: uiText("Calibration (after-fit curve)", "신뢰도 보정 (보정 후 곡선)"), producer: "s1 fit"},
        questions: {file: "questions.json", views: uiText("Lint", "질문 검사"), producer: uiText("your questions file", "질문 파일")},
        probe_records: {file: "probe_records.jsonl", views: uiText("Lint (probe coherence)", "질문 검사 (응답 일관성)"), producer: uiText("s1 probe with twin and inverse roles", "쌍둥이·역문항으로 s1 probe 실행")},
        features: {file: "features.jsonl", views: uiText("Slices (feature slices)", "구간 분석 (특성별)"), producer: uiText("your features file", "특성 파일")},
        compare_records: {file: "records_kev.jsonl", views: uiText("Compare (shadow)", "비교 (섀도 모델)"), producer: uiText("s1 probe against the shadow model", "섀도 모델로 s1 probe 실행")},
        judge_grades: {file: "judge_grades.jsonl", views: uiText("Compare (judge audit)", "비교 (평가자 감사)"), producer: uiText("your judge and human grades", "자동 평가와 사람의 평가")},
        records_canary: {file: "records_canary.jsonl", views: uiText("Drift", "드리프트"), producer: uiText("s1 probe on current traffic", "현재 트래픽으로 s1 probe 실행")},
        policy: {file: "policy.json", views: uiText("Simulator (current policy), Drift (escalation rate), Checkpoints", "자동 분류 시뮬레이터 (현재 정책), 드리프트 (이관율), 체크포인트"), producer: "s1 policy tune"},
      };
    }

