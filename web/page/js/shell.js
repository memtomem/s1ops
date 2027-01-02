    // --- shell ------------------------------------------------------------------------------------
    // The state in force, and per view: the latest request's number (an older response or error is
    // dropped), the signature of what is shown (parameters and refresh generation; the same
    // signature is not requested again), and the data a question picker re-renders from.
    let STATE = defaultState();
    let viewSeq = {};
    let loadedSig = {};
    let viewData = {};
    let generation = 0;

    // Each table's sort and filter, by table id (per browser tab, not in the link).
    let TSTATE = {};

    // Per view, the controller of its request on the way: a newer request of the view, or a
    // Refresh, aborts it, since its answer would be dropped anyway. Reads only: a change to the
    // registry (`sendJson`) takes no signal, because once sent it cannot be taken back. A view left
    // for another is not aborted: its answer is kept for the return. Held on the function, not in a
    // top-level `let`, which the suites that load the page's functions alone do not declare.
    function viewAborts() {
      return viewAborts.held || (viewAborts.held = {});
    }

    function abortView(view) {
      const held = viewAborts();
      if (held[view]) held[view].abort();
      delete held[view];
    }

    // Per view, the signature of what is already drawn in its container. Stored in `viewData`
    // alongside `overviewStore()`, so a Refresh (or a test resetting `viewData = {}`) clears it.
    function renderedViews() {
      return viewData._rendered || (viewData._rendered = {});
    }

    function viewRenderSlice(view, st) {
      if (view === "drift") return st.dq;
      if (view === "compare") return st.cq;
      if (view === "checkpoints") return st.ck;
      if (view === "calib") return st.cbins;
      if (view === "review") return st.item;
      return "";
    }

    function viewTableStates(view, tstate) {
      const colon = view + ":", dash = view + "-";
      return Object.keys(tstate || {})
        .filter(k => k.startsWith(colon) || k.startsWith(dash))
        .sort()
        .map(k => [k, tableState(tstate, k)]);
    }

    function viewRenderSig(view, st, sig) {
      return JSON.stringify([sig, uiText.language || "en", viewRenderSlice(view, st), viewTableStates(view, TSTATE)]);
    }

    function viewSig(view, st) {
      const def = viewDefs()[view];
      const resolved = resolveGroup(st, GROUPS, groupsState);
      if (def.group && !groupReady(resolved)) return JSON.stringify(["blocked", resolved.status, generation]);
      const params = def.group ? groupParams(st, resolved) : {};
      let extra = [];
      if (view === "policy") extra = [st.dist, st.lo, st.hi, st.cs1, st.cs2, st.budget];
      // The list depends on the groups themselves, not only on how many there are.
      if (view === "calib") {
        const mode = auditMode(resolved, GROUPS, groupsState);
        extra = [st.nboot, mode, mode === "list" ? GROUPS : null];
      }
      if (view === "slices") {
        const mode = slicesMode(resolved, GROUPS, groupsState);
        extra = [mode === "list" ? null : st.fdrq, st.topk, mode, mode === "list" ? GROUPS : null];
      }
      return JSON.stringify([params, extra, generation]);
    }

    // What the renderers read besides the payload: the bins in force and the tables' state.
    function viewOpts() {
      return {cbins: STATE.cbins, tstate: TSTATE};
    }

    // Make `next` the state: "push" adds a history entry, "replace" rewrites the current one, and a
    // state read back from the hash (Back, an edited link) is applied with neither.
    function commit(next, mode) {
      STATE = next;
      const hash = formatHash(next);
      const url = hash || location.pathname + location.search;
      if (mode === "push" && hash !== location.hash) history.pushState(null, "", url);
      else if (mode === "replace") history.replaceState(null, "", url);
      render();
    }

    function onHashChange() {
      STATE = stateFromLocation(location.hash, location.pathname);
      render();
    }

    function render() {
      // A tooltip never outlives the chart it described.
      hideTip();
      activateView(STATE.view);
      syncFilterBar();
      runView(STATE.view);
    }

    function activateView(view) {
      document.querySelectorAll("nav.views [role=tab]").forEach(btn => {
        const on = btn.dataset.view === view;
        btn.setAttribute("aria-selected", on ? "true" : "false");
        btn.tabIndex = on ? 0 : -1;
        // The narrow layout's menu button names the view it shows (the tab's text after its step).
        if (on) document.getElementById("nav-toggle-current").textContent = btn.lastChild.textContent;
      });
      document.querySelectorAll(".tab-pane").forEach(pane => pane.classList.toggle("active", pane.id === "tab-" + view));
    }

    // A key the workbench answers anywhere (`?`, `/`, `[`, `]`), or "" when the key is someone else's:
    // with a modifier, while typing in a box (a radio button is not one), or under an open dialog.
    // Shift is allowed, since `?` needs it on most layouts.
    function shortcutFor(key, mods, tag, type, editable, dialogOpen) {
      if (mods.ctrl || mods.meta || mods.alt || dialogOpen || editable) return "";
      if (tag === "textarea" || tag === "select" || (tag === "input" && type !== "radio" && type !== "checkbox")) return "";
      return {"?": "help", "/": "filter", "[": "prev-view", "]": "next-view"}[key] || "";
    }

    function openShortcuts() {
      const dialog = document.getElementById("dlg-shortcuts");
      if (!dialog.open) dialog.showModal();
    }

    function shortcutKey(ev) {
      if (ev.defaultPrevented) return;
      const t = ev.target || {};
      const act = shortcutFor(ev.key, {ctrl: ev.ctrlKey, meta: ev.metaKey, alt: ev.altKey}, String(t.tagName || "").toLowerCase(),
        String(t.type || "").toLowerCase(), !!t.isContentEditable, !!document.querySelector("dialog[open]"));
      if (!act) return;
      if (act === "help") {
        ev.preventDefault();
        openShortcuts();
      } else if (act === "filter") {
        // A filter in a closed disclosure (the overview's status table) counts: the key opens it.
        const shown = b => b.getClientRects().length || (b.closest("details:not([open])") && b.closest("details").getClientRects().length);
        const box = Array.from(document.querySelectorAll(".tab-pane.active input.tk-filter")).find(shown);
        if (!box) return;
        ev.preventDefault();
        const closed = box.closest("details:not([open])");
        if (closed) closed.open = true;
        box.focus();
      } else {
        const names = viewNames();
        const i = names.indexOf(STATE.view);
        if (i < 0) return;
        ev.preventDefault();
        commit({...STATE, view: names[(i + (act === "next-view" ? 1 : names.length - 1)) % names.length]}, "push");
      }
    }

    // Below 860px the views' list is a menu that the button above it opens (CSS shows the list on
    // `data-nav-open`; a wider window always shows it and hides the button). Closing it from inside
    // the list gives the focus back to the button, since the tab that held it is hidden.
    function setNavOpen(open, refocus) {
      const toggle = document.getElementById("nav-toggle");
      const layout = toggle.parentElement;
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) layout.dataset.navOpen = "true";
      else delete layout.dataset.navOpen;
      if (!open && refocus) toggle.focus();
    }

    function navMenuShown() {
      return getComputedStyle(document.getElementById("nav-toggle")).display !== "none";
    }

    // A picker's value. An unresolved group gets an entry of its own, so the picker never shows
    // another group as chosen (textContent: these are workspace identifiers).
    function setPickerValue(picker, value, st) {
      let extra = picker.querySelector('option[value="?"]');
      if (value === "?") {
        if (!extra) {
          extra = document.createElement("option");
          extra.value = "?";
          picker.appendChild(extra);
        }
        extra.textContent = uiText("Unresolved: ", "미확인 ") + [st.qid, st.model, st.prim].join(" · ");
      } else if (extra) {
        extra.remove();
      }
      picker.value = value;
    }

    function syncFilterBar() {
      const def = viewDefs()[STATE.view];
      const resolved = resolveGroup(STATE, GROUPS, groupsState);
      const value = resolved.status === "ok" ? String(resolved.index) : (resolved.status === "none" ? "" : "?");
      ["flt-group", "inp-group"].forEach(id => setPickerValue(document.getElementById(id), value, STATE));
      document.getElementById("flt-group").disabled = !def.group || groupsState !== "ok";
      document.getElementById("filter-bar").classList.toggle("filter-off", !def.group);
      const note = filterNote(STATE.view, resolved, STATE);
      document.getElementById("flt-note").textContent = def.group && resolved.status === "error" ? note + " (" + groupsError + ")" : note;
      document.getElementById("btn-clear-group").hidden = resolved.status === "none";
    }

    function writeViewStatus(view, message) {
      const el = document.getElementById(viewDefs()[view].container);
      el.loadMessage = message;
      const line = document.getElementById("loaded-at");
      if (STATE.view === view && line.textContent !== message) line.textContent = message;
    }

    function runView(view, inPlace = false) {
      const def = viewDefs()[view];
      // The status block is the overview's own state: drawn on every visit, a cached one too.
      if (view === "overview") renderOverviewStatus();
      if (view === "calib") applyCalibInputs(STATE);
      if (view === "slices") applySlicesInputs(STATE);
      const sig = viewSig(view, STATE);
      const rsig = viewRenderSig(view, STATE, sig);
      if (!inPlace && loadedSig[view] === sig) {
        writeViewStatus(view, document.getElementById(def.container).loadMessage || "");
        if (renderedViews()[view] !== rsig) rerenderView(view);
        return;
      }
      loadedSig[view] = sig;
      delete renderedViews()[view];
      const seq = (viewSeq[view] = (viewSeq[view] || 0) + 1);
      abortView(view);
      // A Refresh outdates every request, a hidden view's too: one answering after it neither
      // keeps its payload, nor renders, nor sets the "Loaded" time.
      const gen = generation;
      // What is kept belongs to the request it came from: a re-render until the new one answers
      // would show the old parameters' results under the new controls.
      if (!inPlace) {
        delete viewData[view];
      }
      const resolved = resolveGroup(STATE, GROUPS, groupsState);
      if (view === "policy") {
        policySeq += 1;  // the simulator's own guard drops any pending response
        applyPolicyInputs(STATE);  // a blocked simulator still shows the link's settings
      }
      const el = document.getElementById(def.container);
      const name = {policy: uiText("Simulator", "자동 분류 시뮬레이터"), calib: uiText("Calibration", "신뢰도 보정")}[view] || uiText(view[0].toUpperCase() + view.slice(1),
        {overview: "개요", lint: "질문 검사", slices: "구간 분석", compare: "비교", drift: "드리프트", checkpoints: "체크포인트", review: "블라인드 검토", projects: "프로젝트"}[view]);
      if (def.group && !groupReady(resolved)) {
        writeViewStatus(view, name + ": " + filterNote(view, resolved, STATE));
        el.removeAttribute("aria-busy");
        el.innerHTML = groupBlockedHtml(resolved);
        return;
      }
      const mode = view === "calib" ? auditMode(resolved, GROUPS, groupsState)
        : view === "slices" ? slicesMode(resolved, GROUPS, groupsState)
        : "";
      if (mode === "wait" || mode === "error") {
        el.removeAttribute("aria-busy");
        writeViewStatus(view, mode === "wait" ? uiText("Waiting for groups", "그룹 대기 중") : uiText("Failed to load groups", "그룹 로드 실패"));
        el.innerHTML = view === "slices" ? slicesModeHtml(mode, groupsError) : auditModeHtml(mode, groupsError);
        return;
      }
      const ctx = {
        inPlace,
        params: def.group ? groupParams(STATE, resolved) : {},
        dq: () => STATE.dq,
        cq: () => STATE.cq,
        ck: () => STATE.ck,
        item: () => STATE.item,
        // The sheet shown fixes an item the link named past its end, while it is still the view shown.
        setItem: n => { if (STATE.view === "review") commit({...STATE, item: n}, "replace"); },
        mode,
        groups: GROUPS,
        nboot: STATE.nboot,
        fdrq: STATE.fdrq,
        topk: STATE.topk,
        opts: viewOpts,
        keep: d => {
          viewData[view] = d;
          const st = view === "review" && d && d.sheet ? {...STATE, item: reviewItem(d.sheet, STATE.item)} : STATE;
          renderedViews()[view] = viewRenderSig(view, st, sig);
        },
        isCurrent: () => viewSeq[view] === seq && generation === gen,
        signal: (viewAborts()[view] = new AbortController()).signal,
      };
      if (inPlace) {
        el.setAttribute("aria-busy", "true");
      } else {
        showLoading(def.container);
        writeViewStatus(view, uiText("Loading ", "불러오는 중 ") + name + "…");
      }
      run(def.loader, def.container, ctx).then(outcome => {
        // An aborted request is always an outdated one, so this also drops it.
        if (viewSeq[view] !== seq || generation !== gen) return;
        document.getElementById(def.container).removeAttribute("aria-busy");
        delete viewAborts()[view];
        if (outcome?.failure !== undefined) {
          delete renderedViews()[view];
          if (inPlace) delete viewData[view];
        }
        const message = outcome?.failure !== undefined ? uiText("Failed to load ", "불러오기 실패 ") + name + ": " + outcome.failure
          : outcome?.partial || (inPlace ? name + uiText(" updated", " 갱신") : uiText("Loaded ", "불러옴 ") + name + uiText(" at ", " · ") + new Date().toLocaleTimeString(uiText("en-US", "ko-KR")));
        writeViewStatus(view, message);
      });
    }

    // A question picker's change re-renders from the data already loaded.
    function rerenderView(view) {
      const d = viewData[view];
      if (!d) return;
      if (view === "drift") document.getElementById("drift-container").innerHTML = renderDrift(d.report, STATE.dq, driftOpts(d, viewOpts()));
      if (view === "compare") document.getElementById("compare-container").innerHTML = renderCompare(d, STATE.cq, viewOpts());
      if (view === "lint") document.getElementById("lint-container").innerHTML = renderLint(d, viewOpts());
      if (view === "calib") document.getElementById("calib-container").innerHTML = renderCalib(d, viewOpts());
      if (view === "slices") document.getElementById("slices-container").innerHTML = renderSlices(d, viewOpts());
      if (view === "checkpoints") document.getElementById("checkpoints-container").innerHTML = renderCheckpoints(d, STATE.ck, viewOpts());
      if (view === "review") {
        const item = reviewItem(d.sheet, STATE.item);
        const st = {...STATE, item};
        const sig = typeof loadedSig !== "undefined" && loadedSig.review ? loadedSig.review : viewSig("review", st);
        document.getElementById("review-container").innerHTML = renderReview(d.sheet, d.answers, item);
        renderedViews().review = viewRenderSig("review", st, sig);
        if (STATE.view === "review" && STATE.item !== item) commit(st, "replace");
        return;
      }
      const sig = typeof loadedSig !== "undefined" && loadedSig[view] ? loadedSig[view] : viewSig(view, STATE);
      renderedViews()[view] = viewRenderSig(view, STATE, sig);
    }

    function applyCalibInputs(st) {
      document.getElementById("inp-nboot").value = String(st.nboot);
      document.getElementById("inp-cbins").value = st.cbins;
    }

    function applySlicesInputs(st) {
      document.getElementById("inp-fdrq").value = String(st.fdrq);
      document.getElementById("inp-topk").value = String(st.topk);
    }

    // The tables the view in force shows, by id, from the payload it holds.
    function currentTables() {
      const d = viewData[STATE.view];
      if (STATE.view === "calib" && d) return calibTables(d, viewOpts());
      if (STATE.view === "policy" && d) return Object.fromEntries(Object.values(policyTables(d)).map(t => [t.spec.id, t]));
      if (STATE.view === "drift" && d) return driftTables(d, viewOpts(), STATE.dq);
      if (STATE.view === "slices" && d) return slicesTables(d);
      if (STATE.view === "compare" && d) return compareTables(d);
      if (STATE.view === "lint" && d) return lintTables(d);
      if (STATE.view === "checkpoints" && d) return checkpointTables(d);
      if (STATE.view === "projects" && d) return projectsTables(d);
      if (STATE.view === "overview") return overviewTables();
      return {};
    }

    // The toolbar and table element of a table id, found by comparing ids (never by building a
    // selector from one: ids hold workspace identifiers).
    function tableBox(id) {
      return Array.from(document.querySelectorAll(".tk")).find(e => e.dataset.table === id) || null;
    }

    // A sort or filter re-renders that table's header and body only, so the filter box keeps its
    // focus and an input method's composition.
    function refreshTable(id) {
      const entry = currentTables()[id];
      const box = tableBox(id);
      if (!entry || !box) return;
      const st = tableState(TSTATE, id);
      box.querySelector(".tk-body").innerHTML = tableBodyHtml(entry.spec, entry.rows, st);
      const n = viewRows(entry.spec, entry.rows, st).length;
      const count = box.querySelector(".tk-count");
      const text = tableCountText(n, entry.rows.length);
      if (count.textContent !== text) count.textContent = text;
      // The pager is rewritten with the body; a page button that held the focus gives it to its new
      // copy, or to the other one when it is now disabled at an end.
      const pager = box.querySelector(".tk-pager");
      const active = document.activeElement;
      const dir = active && active.dataset && active.dataset.act === "tk-page" && pager.contains(active) ? active.dataset.dir : "";
      pager.innerHTML = tablePagerHtml(entry.spec, n, st);
      if (dir) {
        const buttons = Array.from(pager.querySelectorAll('button[data-act="tk-page"]'));
        const same = buttons.find(b => b.dataset.dir === dir && !b.disabled);
        const other = buttons.find(b => !b.disabled);
        if (same || other) (same || other).focus();
      }
      if (typeof loadedSig !== "undefined" && viewData[STATE.view] && loadedSig[STATE.view]) {
        const cur = STATE.view === "review" && viewData.review?.sheet
          ? {...STATE, item: reviewItem(viewData.review.sheet, STATE.item)}
          : STATE;
        renderedViews()[STATE.view] = viewRenderSig(STATE.view, cur, loadedSig[STATE.view]);
      }
    }

    function pageTable(id, dir) {
      const entry = currentTables()[id];
      if (!entry) return;
      const st = tableState(TSTATE, id);
      const pg = pageOf(viewRows(entry.spec, entry.rows, st).length, st);
      TSTATE[id] = {...st, page: Math.max(0, Math.min(pg.pages - 1, pg.page + (dir === "next" ? 1 : -1)))};
      refreshTable(id);
    }

    function sizeTable(id, value) {
      const size = Number(value);
      if (!pageSizes().includes(size)) return;
      TSTATE[id] = {...tableState(TSTATE, id), size, page: 0};
      refreshTable(id);
    }

    function sortTable(id, col) {
      const st = tableState(TSTATE, id);
      TSTATE[id] = {...st, sort: col, dir: st.sort === col && st.dir === "asc" ? "desc" : "asc", page: 0};
      refreshTable(id);
      const box = tableBox(id);
      const again = box && Array.from(box.querySelectorAll("button.tk-sort")).find(b => b.dataset.col === col);
      if (again) again.focus();
    }

    function filterTable(id, q) {
      TSTATE[id] = {...tableState(TSTATE, id), q, page: 0};
      refreshTable(id);
    }

    // The rows the table shows (filtered and sorted), every data column.
    function exportTable(id, format) {
      const entry = currentTables()[id];
      if (!entry) return;
      const rows = viewRows(entry.spec, entry.rows, tableState(TSTATE, id));
      const name = fileSafe(entry.spec.file) + "." + format;
      // A byte order mark, so a spreadsheet reads the identifiers as UTF-8.
      if (format === "csv") downloadText(name, String.fromCharCode(0xfeff) + toCsv(entry.spec, rows), "text/csv;charset=utf-8");
      else downloadText(name, toJsonRows(entry.spec, rows), "application/json");
    }

    // The index of the point ({x, y}) nearest to (x, y); -1 for none.
    function nearestIndex(points, x, y) {
      let best = -1, bestD = Infinity;
      points.forEach((p, i) => {
        const d = (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y);
        if (d < bestD) {
          best = i;
          bestD = d;
        }
      });
      return best;
    }

    // The crosshair a hover plot is showing, if any: hidden again by the next pointer move.
    let hoverCross = null;

    // Hide the chart tooltip and its hover crosshair (on scroll, pointer leave, Escape or view switch).
    function hideTip() {
      const tip = document.getElementById("chart-tip");
      if (tip) tip.hidden = true;
      if (typeof hoverCross !== "undefined" && hoverCross) {
        hoverCross.setAttribute("visibility", "hidden");
        hoverCross = null;
      }
    }

    // One tooltip for every chart, written as text. A hover plot (a line chart) answers with the
    // point nearest the pointer in x and moves its crosshair there. Round hover targets overlap
    // where marks crowd, and the one drawn last would answer for its neighbours: the pointer reads
    // the target of its chart whose centre is nearest.
    function moveTip(ev) {
      const tip = document.getElementById("chart-tip");
      if (hoverCross) hoverCross.setAttribute("visibility", "hidden");
      hoverCross = null;
      let mark = ev.target && ev.target.closest ? ev.target.closest("[data-tip], [data-points]") : null;
      let text = null;
      if (mark && mark.hasAttribute("data-points")) {
        const svg = mark.ownerSVGElement;
        const box = svg.getBoundingClientRect();
        if (!mark.hoverPoints) mark.hoverPoints = JSON.parse(mark.getAttribute("data-points"));
        const pick = plotPick(mark.hoverPoints, chartX(ev.clientX, box.left, box.width, svg.viewBox.baseVal.width));
        const cross = mark.previousElementSibling;
        if (pick && cross) {
          cross.setAttribute("x1", px(pick[0]));
          cross.setAttribute("x2", px(pick[0]));
          cross.setAttribute("visibility", "visible");
          hoverCross = cross;
        }
        text = pick ? pick[1] : null;
      } else if (mark) {
        if (mark.matches("circle.hit") && mark.parentNode) {
          const hits = Array.from(mark.parentNode.querySelectorAll("circle.hit"));
          const centres = hits.map(h => {
            const box = h.getBoundingClientRect();
            return {x: box.left + box.width / 2, y: box.top + box.height / 2};
          });
          mark = hits[nearestIndex(centres, ev.clientX, ev.clientY)] || mark;
        }
        text = mark.getAttribute("data-tip");
      }
      if (text === null) {
        tip.hidden = true;
        return;
      }
      tip.textContent = text;
      tip.hidden = false;
      const left = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 6);
      const top = ev.clientY - tip.offsetHeight - 12;
      tip.style.left = Math.max(6, left) + "px";
      tip.style.top = (top < 6 ? ev.clientY + 18 : top) + "px";
    }

    // A number into its input, unless the input already names that number: "0.0" names 0, and
    // rewriting it as "0" under the viewer's hands turns the 0.05 being typed into 5. A field that
    // names another number (a clamped one, a link's) is rewritten.
    function setNumberInput(id, v) {
      const el = document.getElementById(id);
      if (String(el.value).trim() !== "" && Number(el.value) === v) return;
      el.value = String(v);
    }

    function setBandLabels(lo, hi) {
      document.getElementById("lbl-tau-low").textContent = Number(lo).toFixed(2);
      document.getElementById("lbl-tau-high").textContent = Number(hi).toFixed(2);
    }

    // The simulator's inputs from the state, before its loader reads them. The group picker is set
    // only for a resolved group or none; an unresolved one keeps its own entry (syncFilterBar).
    function applyPolicyInputs(st) {
      document.getElementById("inp-dist").value = st.dist;
      setNumberInput("inp-tau-low", st.lo);
      setNumberInput("inp-tau-high", st.hi);
      setBandLabels(st.lo, st.hi);
      setNumberInput("inp-cost-s1", st.cs1);
      setNumberInput("inp-cost-s2", st.cs2);
      setNumberInput("inp-err-budget", st.budget);
      const resolved = resolveGroup(st, GROUPS, groupsState);
      if (resolved.status === "ok") document.getElementById("inp-group").value = String(resolved.index);
      if (resolved.status === "none") document.getElementById("inp-group").value = "";
    }

    function policyReady() {
      return groupReady(resolveGroup(STATE, GROUPS, groupsState));
    }

    // The state the simulator's inputs name, through the hash's own rule (finite, clamped, on the
    // band step, ends in order), so a link round-trips; null while a number is mid-edit (empty or
    // not a number), when nothing changes and nothing is requested.
    function policyStateFromInputs(st, values) {
      const keys = ["lo", "hi", "cs1", "cs2", "budget"];
      const nums = keys.map(k => Number(values[k]));
      if (nums.some(v => !Number.isFinite(v)) || keys.some(k => String(values[k]).trim() === "")) return null;
      return parseHash(formatHash({...st, dist: values.dist, lo: nums[0], hi: nums[1], cs1: nums[2], cs2: nums[3], budget: nums[4]}));
    }

    // After an input changed: the state and the current history entry follow, without a new one,
    // and the inputs show the values requested. False while an input is mid-edit.
    function keepPolicyInputs() {
      const value = id => document.getElementById(id).value;
      const next = policyStateFromInputs(STATE, {dist: value("inp-dist"), lo: value("inp-tau-low"), hi: value("inp-tau-high"), cs1: value("inp-cost-s1"), cs2: value("inp-cost-s2"), budget: value("inp-err-budget")});
      if (!next) return false;
      STATE = next;
      applyPolicyInputs(STATE);
      history.replaceState(null, "", formatHash(STATE) || location.pathname + location.search);
      loadedSig.policy = viewSig("policy", STATE);
      return true;
    }

    // Focus the main landmark without touching location.hash (which holds view state) or leaving
    // <main> mouse-focusable for clicks that should fall back to document.body.
    function skipToMain() {
      const main = document.getElementById("main-content");
      if (!main || !main.focus) return;
      const had = main.hasAttribute && main.hasAttribute("tabindex");
      main.setAttribute("tabindex", "-1");
      if (!had && main.addEventListener) main.addEventListener("blur", () => main.removeAttribute("tabindex"), {once: true});
      main.focus();
    }

    // Set both band sliders to a valid recommended band, move focus to the updated slider (so the
    // replaced button never drops focus on success or error), and refresh the simulation in place.
    function applyPolicyBand(rawLo, rawHi) {
      const lo = Number(rawLo), hi = Number(rawHi);
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
      const loEl = document.getElementById("inp-tau-low");
      loEl.value = String(lo);
      document.getElementById("inp-tau-high").value = String(hi);
      pushBand("inp-tau-low");
      if (keepPolicyInputs() && policyReady()) {
        if (loEl && loEl.focus) loEl.focus();
        runView("policy", true);
      }
    }

    // The viewer chose a group in either picker: the group and both views' questions change in one
    // history entry. "" is no group; "?" is the unresolved entry, which changes nothing.
    function pickGroup(value) {
      if (value === "?") return;
      const g = value === "" ? null : GROUPS[parseInt(value, 10)];
      if (value !== "" && !g) return;
      const qid = g ? g.question_id : "";
      commit({...STATE, qid, model: g ? g.model_served : "", prim: g ? g.primitive : "", dq: qid, cq: qid}, "push");
    }

    // The button pressed is replaced by the view it opens, so focus goes to that view's tab.
    function openGroup(qid, model, prim, view) {
      const target = viewNames().includes(view) ? view : "calib";
      commit({...STATE, view: target, qid, model, prim, dq: qid, cq: qid}, "push");
      const tab = document.getElementById("nav-" + target);
      if (tab) tab.focus();
    }

    // A question that is no one group (drift pools its models) opens in Compare or Drift alone: the
    // view's question changes, the group filter does not.
    function openQuestion(qid, view) {
      if (!qid || !["compare", "drift"].includes(view)) return;
      commit({...STATE, view, ...(view === "compare" ? {cq: qid} : {dq: qid})}, "push");
      const tab = document.getElementById("nav-" + view);
      if (tab) tab.focus();
    }

    function navKey(ev) {
      const tabs = Array.from(document.querySelectorAll("nav.views [role=tab]"));
      const i = tabs.indexOf(document.activeElement);
      const next = i < 0 ? -1 : nextViewIndex(ev.key, i, tabs.length);
      if (next < 0) return;
      ev.preventDefault();
      tabs[next].focus();
      commit({...STATE, view: tabs[next].dataset.view}, "push");
    }

    // The header's name of the project a page shows. The list is read on its own, so the name is the
    // list's answer at that read, not reconciled with what the views were answered; only the answer to
    // the latest Refresh is written.
    function loadProjectName(id) {
      const gen = generation;
      const el = document.getElementById("project-name");
      const pending = () => uiText("Project #", "프로젝트 #") + id;
      // Reformat the current result on language changes without another registry read.
      const show = label => {
        if (gen !== generation) return;
        el.renderLabel = () => { el.textContent = label(); };
        el.renderLabel();
      };
      show(pending);
      return fetchJson("/api/registry/projects")
        .then(d => {
          const match = (d.projects || []).find(p => p && p.id === id);
          show(() => projectLabel(id, [match]));
        })
        .catch(err => show(() => pending() + uiText(" (project list unavailable: ", " (프로젝트 목록을 불러오지 못했습니다 ") + err.message + ")"));
    }

    // What a page loads around its views: nothing for a registry's list (its view asks for it), the
    // header counts and the labeled groups for a workbench, and for a project's also its name.
    function loadShell(scope) {
      if (scope.kind === "registry") return;
      loadMeta();
      loadGroups();
      if (scope.kind === "project") loadProjectName(scope.id);
    }

    // Once, at startup: the stylesheet shows and hides by scope.
    function applyScope(scope) {
      document.documentElement.dataset.scope = scope.kind;
      if (scope.kind === "registry") document.getElementById("overview-meta").textContent = uiText("Project registry", "프로젝트 목록");
    }

    function refresh() {
      Object.keys(viewAborts()).forEach(abortView);
      generation += 1;
      policySeq += 1;
      loadedSig = {};
      viewData = {};
      loadShell(pageScope(location.pathname));
      render();
    }

    const filterBar = document.getElementById("filter-bar");
    new ResizeObserver(() => {
      document.documentElement.style.setProperty("--filter-height", filterBar.getBoundingClientRect().height + "px");
    }).observe(filterBar, {box: "border-box"});
    // Translate only authored copy. Values are interpolated once, after choosing the
    // language. HTML callers still escape each untrusted value at its original sink.
    function uiText(en, ko, ...values) {
      const pattern = uiText.language === "ko" ? ko : en;
      return values.length ? pattern.replace(/\{(\d+)\}/g, (_, i) => String(values[i])) : pattern;
    }

    // Korean when the browser's first language is Korean, else English.
    function browserLanguage(languages) {
      const first = Array.isArray(languages) && languages.length ? languages[0] : "";
      return /^ko(-|$)/i.test(String(first)) ? "ko" : "en";
    }

    // The first language: the link's, else the one chosen before in this browser, else the browser's own.
    function initialLanguage() {
      const explicit = new URLSearchParams(location.search).get("lang");
      if (explicit !== null) return explicit === "ko" ? "ko" : "en";
      let chosen = null;
      try {
        chosen = localStorage.getItem("s1ops:v1:language");
      } catch (_) {
        chosen = null;
      }
      if (chosen === "ko" || chosen === "en") return chosen;
      return browserLanguage(typeof navigator === "undefined" ? [] : navigator.languages);
    }

    function bindLanguage() {
      const selector = document.getElementById("language");
      if (!selector || !document.createTreeWalker) return;
      // Capture the static shell before the first workspace response. Never scan
      // records, project names, questions, review answers or command examples.
      const copy = {
        "Skip to main content": "본문으로 건너뛰기",
        "All projects": "모든 프로젝트",
        "Loading workspace...": "작업 공간 불러오는 중…",
        "Keyboard shortcuts (?)": "키보드 단축키 (?)",
        "Shortcuts": "단축키",
        "Show table rows closer together": "표의 행 간격 좁히기",
        "Compact rows": "행 간격 좁히기",
        "Color theme: system, light or dark": "테마 선택 (시스템, 라이트 모드, 다크 모드)",
        "Theme: system": "테마 · 시스템",
        "Keyboard shortcuts": "키보드 단축키",
        "Not while typing in a box. The workbench's own keys need no modifier.": "입력 중에는 단축키가 작동하지 않습니다. 보조 키 없이 사용하세요.",
        "Keys": "키",
        "Where": "사용 위치",
        "Does": "동작",
        "Anywhere": "모든 화면",
        "Show this list": "단축키 보기",
        "Go to the view's first table filter": "첫 번째 표의 필터로 이동",
        "A workspace's views": "작업 공간",
        "Previous or next view": "이전 또는 다음 화면",
        "The views' list": "화면 목록",
        "Move between views": "화면 간 이동",
        "The narrow menu, a dialog": "모바일 메뉴, 대화 상자",
        "Close it": "닫기",
        "Blind Sheet Review": "블라인드 검토",
        "Next or previous item": "다음 또는 이전 항목",
        "Next unanswered item": "다음 미답변 항목",
        "Answer with that option": "해당 선택지로 답변",
        "Clear the answer": "답변 지우기",
        "Close": "닫기",
        "Views": "화면",
        "Overview": "개요",
        "Workbench views": "Workbench 화면",
        "Calibrate & route": "신뢰도 보정과 자동 분류",
        "Calibration & Noise Floor": "신뢰도 보정 및 잡음 기준",
        "Threshold & Escalation Simulator": "자동 분류 시뮬레이터",
        "Questions & labels": "질문과 정답",
        "Question Lint & Probe Coherence": "질문 검사 및 응답 일관성",
        "Slices & Blind Label Audit": "구간 분석 및 블라인드 정답 감사",
        "Models over time": "모델 변화",
        "Shadow Compare & Judge Audit": "섀도 비교 및 평가자 감사",
        "Drift & Canary Monitor": "드리프트 및 카나리 모니터",
        "Checkpoints & Training Runs": "체크포인트 및 학습 실행",
        "Human review": "직접 검토",
        "Group (question_id · model_served · primitive)": "그룹 (질문 ID · 응답 모델 · 예측 방식)",
        "All labeled groups": "정답이 있는 모든 그룹",
        "Refresh": "새로고침",
        "Data sharing": "데이터 공유",
        "Manage sharing": "공유 관리",
        "RECIPIENT": "수신처",
        "Optional quality reporting": "선택 사항 · 품질 보고",
        "· Project writers use six counts from the entire file to compare quality. Filters do not apply. No prompts, item IDs, model names or review answers are shared.": "· 프로젝트 쓰기 권한이 있는 사용자가 전체 파일의 집계 6개로 품질을 비교합니다. 필터는 적용되지 않습니다. 프롬프트, 항목 ID, 모델 이름, 검토 답변은 공유하지 않습니다.",
        "Privacy and withdrawal · Notice v2": "개인정보와 동의 철회 · 안내문 v2",
        "The recipient processes your account, project, connection details and timestamps. Reports can reveal changes in small groups. They are for quality monitoring only.": "수신처는 계정, 프로젝트, 연결 정보와 시간을 처리합니다. 소규모 그룹의 변화가 드러날 수 있습니다. 보고서는 품질 모니터링에만 사용합니다.",
        "Declining has no effect on local analysis. Revoke here at any time. Access ends at expiry. The recipient deletes live reports at its next cleanup, normally within one minute. Audit events and replay protection remain. Existing backups and downloads are unaffected.": "거절해도 로컬 분석에는 영향이 없습니다. 언제든 여기서 철회할 수 있습니다. 만료 시 접근이 종료되며 수신처는 다음 정리 시점(보통 1분 이내)에 활성 보고서를 삭제합니다. 감사 이력과 재전송 방지 정보는 유지되며 기존 백업과 다운로드에는 영향이 없습니다.",
        "Send a report": "보고서 전송",
        "Every hour": "매시간",
        "Every day": "매일",
        "Every week": "매주",
        "Keep for up to": "최대 보관 기간",
        "7 days": "7일",
        "14 days": "14일",
        "30 days": "30일",
        "Local preview": "로컬 미리보기",
        "Review policy": "정책 확인",
        "Revoking removes shared reports. Local records are unchanged.": "철회하면 공유한 보고서가 삭제됩니다. 로컬 기록은 유지됩니다.",
        "Consent history": "동의 이력",
        "Request this account’s history for the recipient project. This sends no counts.": "수신 프로젝트에 이 계정의 이력을 요청합니다. 집계는 보내지 않습니다.",
        "Load my history": "내 이력 불러오기",
        "Older events": "이전 이력",
        "Loading overview...": "개요 불러오는 중…",
        "Bootstrap resamples (n_boot, for the metric CIs)": "부트스트랩 재표집 횟수 (신뢰구간용 n_boot)",
        "Reliability bins (diagram and bin table)": "신뢰도 구간 (차트와 표)",
        "Equal mass (10 quantile bins)": "동일 표본 수 (10분위)",
        "Equal width (10 bins of 0.1)": "동일 너비 (0.1 간격 10개)",
        "Loading calibration audit...": "신뢰도 보정 불러오는 중…",
        "Default group (first noul, else first)": "기본 그룹 (첫 noul 또는 첫 그룹)",
        "Probabilities": "확률",
        "Auto (calibrated when the group has calib)": "자동 (보정값이 있으면 사용)",
        "Raw": "보정 전",
        "Calibrated (s1 apply output)": "보정 후 (s1 apply 결과)",
        "band_lo (Auto-FALSE below):": "하한 (미만이면 거짓)",
        "band_lo (Auto-FALSE below)": "하한 (미만이면 거짓)",
        "band_hi (Auto-TRUE at/above):": "상한 (이상이면 참)",
        "band_hi (Auto-TRUE at/above)": "상한 (이상이면 참)",
        "System 1 Cost ($/call)": "System 1 비용 ($/호출)",
        "System 2 Escalation Cost ($/call)": "System 2 이관 비용 ($/호출)",
        "Error budget (error rate among accepted answers)": "허용 오류율 (자동 분류 오류율)",
        "Loading policy simulation...": "시뮬레이션 불러오는 중…",
        "Loading question lint and probe coherence...": "질문 검사와 응답 일관성 불러오는 중…",
        "False discovery rate (q, for the error slices)": "오발견율 (오류 구간 q)",
        "Label audit candidates (top_k)": "정답 감사 후보 수 (top_k)",
        "Loading slice discovery and blind label audit...": "구간 분석과 정답 감사 불러오는 중…",
        "Loading multi-backend shadow comparison...": "섀도 비교 불러오는 중…",
        "Loading production canary drift monitor...": "드리프트 불러오는 중…",
        "Loading checkpoints and training runs...": "체크포인트 불러오는 중…",
        "Loading the review sheet...": "검토 시트 불러오는 중…",
        "Projects": "프로젝트",
        "Add a project": "프로젝트 추가",
        "Workspace directory (absolute path on this computer)": "작업 공간 폴더 (이 컴퓨터의 절대 경로)",
        "Name (optional: the slug when empty)": "이름 (선택, 비워 두면 슬러그 사용)",
        "Add project": "프로젝트 추가",
        "Loading the projects...": "프로젝트 불러오는 중…",
        "Result of the last change": "마지막 변경 결과",
        "No change sent yet: the registry's answer to one is written here.": "아직 변경하지 않았습니다. 결과가 여기에 표시됩니다.",
        "Rename a project": "프로젝트 이름 변경",
        "New name": "새 이름",
        "Cancel": "취소",
        "Remove a project from the registry": "프로젝트 등록 해제",
        "Remove the registration": "등록 해제",
        "Reload": "새로고침",
        "Dismiss": "닫기",
        "Clear group": "그룹 해제",
        "Local only": "로컬 전용",
        "No reports are sent without your approval.": "동의 없이 보고서를 전송하지 않습니다.",
        "Once": "한 번",
        "1 day": "1일",
        "Preview again": "다시 미리 보기",
        "Send once": "한 번 전송",
        "Revoke and remove reports": "동의 철회 및 보고서 삭제",
        "Slug": "슬러그",
        "Rename": "이름 변경",
        "Language": "언어"
      };
      const labels = [];
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        const node = walker.currentNode;
        if (node.parentElement.tagName === "SCRIPT") continue;
        const en = node.data, key = en.trim();
        if (Object.hasOwn(copy, key)) labels.push(() => { node.data = uiText(en, en.replace(key, copy[key])); });
      }
      for (const attr of ["aria-label", "title", "placeholder"]) {
        for (const el of document.querySelectorAll("[" + attr + "]")) {
          const en = el.getAttribute(attr);
          if (Object.hasOwn(copy, en)) labels.push(() => el.setAttribute(attr, uiText(en, copy[en])));
        }
      }
      const apply = lang => {
        uiText.language = document.documentElement.lang = selector.value = lang;
        for (const label of labels) label();
        document.title = uiText("s1ops · System 1 LLMOps Workbench", "s1ops · System 1 LLMOps Workbench");
      };
      apply(initialLanguage());
      selector.addEventListener("change", () => {
        const lang = selector.value === "ko" ? "ko" : "en";
        apply(lang);
        try { localStorage.setItem("s1ops:v1:language", lang); } catch (_) {}
        const url = new URL(location.href);
        url.searchParams.set("lang", lang);
        history.replaceState(history.state, "", url);
        applyTheme(document.documentElement.dataset.theme || "system");
        // Keep the in-memory review draft (including demo/bridge answers), active
        // table filters, and the hash. Invalidate only the rendered view cache.
        for (const view of Object.keys(loadedSig)) {
          if (view === "review" && viewData.review) {
            document.getElementById("review-container").loadMessage = uiText("Loaded Review", "불러옴 블라인드 검토");
          } else {
            delete loadedSig[view];
            delete renderedViews()[view];
          }
        }
        const scope = pageScope(location.pathname);
        applyScope(scope);
        if (scope.kind === "project") document.getElementById("project-name").renderLabel?.();
        if (scope.kind !== "registry") loadMeta();
        document.dispatchEvent(new Event("workbench-language"));
        render();
      });
    }

    bindLanguage();
    applyTheme(readTheme());
    applyDensity(readDensity());
    document.getElementById("nav-toggle").addEventListener("click", ev => {
      const open = ev.currentTarget.getAttribute("aria-expanded") !== "true";
      setNavOpen(open, false);
      if (open) document.querySelector('nav.views [aria-selected="true"]').focus();
    });
    document.querySelectorAll("nav.views [role=tab]").forEach(btn => {
      btn.addEventListener("click", () => {
        commit({...STATE, view: btn.dataset.view}, "push");
        if (navMenuShown()) setNavOpen(false, true);
      });
    });
    document.querySelector("nav.views").addEventListener("keydown", ev => {
      if (ev.key === "Escape" && navMenuShown()) {
        ev.preventDefault();
        setNavOpen(false, true);
      }
    });
    document.querySelector("nav.views").addEventListener("keydown", navKey);
    document.getElementById("flt-group").addEventListener("change", ev => pickGroup(ev.target.value));
    document.getElementById("btn-clear-group").addEventListener("click", () => pickGroup(""));
    document.getElementById("btn-refresh").addEventListener("click", refresh);
    document.getElementById("btn-density").addEventListener("click", () => applyDensity(nextDensity(document.documentElement.dataset.density || "comfortable")));
    document.getElementById("btn-theme").addEventListener("click", () => applyTheme(nextTheme(document.documentElement.dataset.theme || "system")));
    document.addEventListener("click", ev => {
      const el = ev.target.closest("[data-act]");
      if (!el) return;
      if (el.dataset.act === "skip-main") skipToMain();
      if (el.dataset.act === "open-group") openGroup(el.dataset.qid, el.dataset.model, el.dataset.prim, el.dataset.view);
      if (el.dataset.act === "open-question") openQuestion(el.dataset.qid, el.dataset.view);
      if (el.dataset.act === "policy-apply-band") applyPolicyBand(el.dataset.lo, el.dataset.hi);
      if (el.dataset.act === "copy-sdk") copySdkCommand(el);
      if (el.dataset.act === "policy-copy-command") copyPolicyCommand();
      if (el.dataset.act === "policy-copy-python") copyPolicyCommand("policy-python");
      if (el.dataset.act === "ov-check" && !(el.dataset.issue && el.ariaDisabled === "true")) checkRoute(el.dataset.route);
      if (el.dataset.act === "ov-check-all") checkAllRoutes();
      if (el.dataset.act === "project-open") {
        const url = projectUrl(el.dataset.id);
        if (url) location.assign(url);
      }
      if (el.dataset.act === "project-rename-open") openProjectDialog("rename", el.dataset.id);
      if (el.dataset.act === "project-remove-open") openProjectDialog("remove", el.dataset.id);
      if (el.dataset.act === "project-dialog-cancel") el.closest("dialog").close();
      if (el.dataset.act === "ov-open" && viewNames().includes(el.dataset.view)) {
        commit({...STATE, view: el.dataset.view}, "push");
        if (el.dataset.from === "demo") skipToMain();
        else document.getElementById("nav-" + el.dataset.view).focus();
      }
      if (el.dataset.act === "drift-show") {
        commit({...STATE, dq: el.dataset.qid}, "push");
        focusDriftCard();
      }
      if (el.dataset.act === "compare-show") {
        commit({...STATE, cq: el.dataset.qid}, "push");
        focusChosenCard("compare-container");
      }
      if (el.dataset.act === "checkpoint-show") {
        commit({...STATE, ck: el.dataset.ck}, "push");
        focusChosenCard("checkpoints-container");
      }
      if (["review-prev", "review-next", "review-next-unanswered", "review-clear", "review-goto"].includes(el.dataset.act)) {
        reviewAct(el.dataset.act.slice("review-".length), el.dataset.n, {act: el.dataset.act, n: el.dataset.n});
      }
      if (el.dataset.act === "review-download") reviewDownload();
      if (el.dataset.act === "tk-sort") sortTable(el.dataset.table, el.dataset.col);
      if (el.dataset.act === "tk-page") pageTable(el.dataset.table, el.dataset.dir);
      if (el.dataset.act === "tk-csv") exportTable(el.dataset.table, "csv");
      if (el.dataset.act === "tk-json") exportTable(el.dataset.table, "json");
      if (el.dataset.act === "chart-svg") exportChart(el, "svg");
      if (el.dataset.act === "chart-png") exportChart(el, "png");
    });
    document.addEventListener("change", ev => {
      const el = ev.target.closest("[data-act]");
      if (el && el.dataset.act === "drift-question") commit({...STATE, dq: el.value}, "push");
      if (el && el.dataset.act === "compare-question") commit({...STATE, cq: el.value}, "push");
      if (el && el.dataset.act === "checkpoint-pick") commit({...STATE, ck: el.value}, "push");
      // Settings of the view, not places: they rewrite the current history entry, through the
      // hash's own rule.
      if (el && el.dataset.act === "calib-nboot") commit(parseHash(formatHash({...STATE, nboot: Number(el.value)})), "replace");
      if (el && el.dataset.act === "calib-cbins") commit(parseHash(formatHash({...STATE, cbins: el.value})), "replace");
      if (el && el.dataset.act === "slices-fdrq") commit(parseHash(formatHash({...STATE, fdrq: Number(el.value)})), "replace");
      if (el && el.dataset.act === "slices-topk") commit(parseHash(formatHash({...STATE, topk: Number(el.value)})), "replace");
      if (el && el.dataset.act === "tk-size") sizeTable(el.dataset.table, el.value);
      if (el && el.dataset.act === "review-answer") reviewAct("answer", reviewOption(el.dataset.i), {act: "review-answer", i: el.dataset.i});
    });
    // The registry's three forms: Enter and their button send the change, never the browser's own submit.
    document.addEventListener("submit", ev => {
      const act = ev.target && ev.target.dataset ? ev.target.dataset.projectForm : "";
      if (!["project-add", "project-rename", "project-remove"].includes(act)) return;
      ev.preventDefault();
      submitProject(act);
    });
    document.addEventListener("keydown", reviewKey);
    document.addEventListener("keydown", shortcutKey);
    if (document.body?.dataset?.sharing === "enabled") workspaceSharing();
    document.getElementById("btn-shortcuts").addEventListener("click", openShortcuts);
    // A table's filter box: one listener for every table.
    document.addEventListener("input", ev => {
      if (ev.target.classList && ev.target.classList.contains("tk-filter")) filterTable(ev.target.dataset.table, ev.target.value);
    });
    document.addEventListener("mousemove", moveTip);
    document.documentElement.addEventListener("mouseleave", hideTip);
    window.addEventListener("scroll", hideTip, {passive: true, capture: true});
    document.addEventListener("keydown", ev => { if (ev.key === "Escape") hideTip(); });
    window.addEventListener("popstate", onHashChange);
    window.addEventListener("hashchange", onHashChange);
    // Back returns to a list or a project's page as the browser kept it (the focus on the Open button
    // that was pressed, each table's sort and filter): like every view, it shows what was read at its
    // "Loaded" time until Refresh.
    applyScope(pageScope(location.pathname));
    STATE = stateFromLocation(location.hash, location.pathname);
    loadShell(pageScope(location.pathname));
    render();
