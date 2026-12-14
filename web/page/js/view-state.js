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
        overview: {loader: loadOverview, container: "overview-container", group: false, note: "the overview counts the whole workspace"},
        calib: {loader: loadAudit, container: "calib-container", group: true, note: ""},
        policy: {loader: loadPolicy, container: "policy-container", group: true, note: ""},
        lint: {loader: loadLint, container: "lint-container", group: false, note: "lint reads the questions file, not groups"},
        slices: {loader: loadSlicesAndLabels, container: "slices-container", group: true, note: ""},
        compare: {loader: loadCompare, container: "compare-container", group: false, note: "pick a question in the view; p_holm is adjusted across every question"},
        drift: {loader: loadDrift, container: "drift-container", group: false, note: "pick a question in the view; the summary counts every question, labeled or not"},
        checkpoints: {loader: loadCheckpoints, container: "checkpoints-container", group: false, note: "pick a checkpoint in the view; a checkpoint is a model name across every records file"},
        review: {loader: loadReview, container: "review-container", group: false, note: "the review sheet asks one question; no group applies"},
        projects: {loader: loadProjects, container: "projects-container", group: false, note: "a project is a workspace; a group belongs to one"},
      };
    }

    // The views a group opens in, by name, in step order: the three the group filter applies to, and
    // Compare and Drift, which open the group's question.
    function groupLinkViews() {
      return [["calib", "Calibration"], ["policy", "Simulator"], ["slices", "Slices"], ["compare", "Compare"], ["drift", "Drift"]];
    }

    // Buttons that open a group in the other views (`open-group`: the group filter and both
    // questions follow it). Each is named by its view and the group, so a card's buttons are told
    // apart from another card's.
    function groupLinksHtml(g, here) {
      const key = [g.question_id, g.model_served, g.primitive];
      if (key.some(v => typeof v !== "string" || !v)) return "";
      const name = key.join(" · ");
      const buttons = groupLinkViews().filter(([view]) => view !== here).map(([view, text]) =>
        `<button type="button" class="tool" data-act="open-group" data-qid="${esc(g.question_id)}" data-model="${esc(g.model_served)}" data-prim="${esc(g.primitive)}" data-view="${view}" aria-label="${esc(text + ": " + name)}">${text}</button>`);
      return `<div class="group-links" role="group" aria-label="${esc("Open " + name + " in another view")}"><span class="sub">Open in</span>${buttons.join("")}</div>`;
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
      const count = n => n + (n === 1 ? " model" : " models");
      return `<div class="group-links" role="group" aria-label="${esc("Open " + q.question_id + " in another view")}"><span class="sub">${esc(`Reference records name ${count(ref.length)} and current records ${count(cur.length)}, so this question is no one group: open it in`)}</span>` +
        `<button type="button" class="tool" data-act="open-question" data-qid="${esc(q.question_id)}" data-view="compare" aria-label="${esc("Compare: " + q.question_id)}">Compare</button></div>`;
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
        return `<div class="card state-card"><strong>Waiting for the labeled groups.</strong> With more than ${auditListLimit()} groups this view lists them instead of bootstrapping every one.</div>`;
      }
      return `<div class="card state-card"><strong>The labeled groups could not be loaded</strong> (${esc(error)}), so this view does not know whether auditing every group is a small request, and requests nothing. Refresh to retry.</div>`;
    }

    function slicesModeHtml(mode, error) {
      if (mode === "wait") {
        return `<div class="card state-card"><strong>Waiting for the labeled groups.</strong> With more than ${slicesListLimit()} groups this view lists them instead of rendering every group's charts and tables.</div>`;
      }
      return `<div class="card state-card"><strong>The labeled groups could not be loaded</strong> (${esc(error)}), so this view does not know whether rendering every group is small, and requests nothing. Refresh to retry.</div>`;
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
      if (!def.group) return "The group filter does not apply here: " + def.note + ".";
      const triple = [st.qid, st.model, st.prim].join(" · ");
      if (resolved.status === "none") {
        return view === "policy" ? "No group chosen: the simulator runs on the default group (first noul, else first)." : "All labeled groups.";
      }
      if (resolved.status === "loading") return "Loading the labeled groups…";
      if (resolved.status === "error") return "The labeled groups could not be loaded; Refresh to retry, or clear the group.";
      if (resolved.status === "invalid") return "The link names an incomplete or invalid group (" + triple + "); clear it to continue.";
      if (resolved.status === "unknown") return "Not a labeled group in this workspace: " + triple + ". Clear it to continue.";
      return "";
    }

    // What a group view shows instead of requesting while its group is unresolved.
    function groupBlockedHtml(resolved) {
      const what = {
        loading: "Waiting for the labeled groups.",
        error: "The labeled groups could not be loaded.",
        invalid: "The group in the link is incomplete or invalid.",
        unknown: "The group in the link is not a labeled group in this workspace.",
      }[resolved.status] || "";
      return `<div class="card state-card"><strong>${what}</strong> Nothing is requested until the group is resolved, so this view never shows another group instead. <em>Clear group</em> in the filter bar shows every group.</div>`;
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
      document.querySelector("#btn-theme .btn-text").textContent = "Theme: " + mode;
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
        records: {file: "records.jsonl", views: "Calibration, Simulator, Slices, Compare, Drift", producer: "s1 probe (or your own records)"},
        fits: {file: "fits.json", views: "Calibration (after-fit curve)", producer: "s1 fit"},
        questions: {file: "questions.json", views: "Lint", producer: "your questions file"},
        probe_records: {file: "probe_records.jsonl", views: "Lint (probe coherence)", producer: "s1 probe with twin and inverse roles"},
        features: {file: "features.jsonl", views: "Slices (feature slices)", producer: "your features file"},
        compare_records: {file: "records_kev.jsonl", views: "Compare (shadow)", producer: "s1 probe against the shadow model"},
        judge_grades: {file: "judge_grades.jsonl", views: "Compare (judge audit)", producer: "your judge and human grades"},
        records_canary: {file: "records_canary.jsonl", views: "Drift", producer: "s1 probe on current traffic"},
        policy: {file: "policy.json", views: "Simulator (current policy), Drift (escalation rate), Checkpoints", producer: "s1 policy tune"},
      };
    }

