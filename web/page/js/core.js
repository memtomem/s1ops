    // The first statements of the page's script, before any other part's: a failure anywhere after
    // them is said in the banner, and the banner's own buttons work whatever else failed to start.
    window.addEventListener("error", ev => showPageFailure(ev.error || {message: ev.message}));
    window.addEventListener("unhandledrejection", ev => showPageFailure(ev.reason));
    document.querySelector("[data-act=page-reload]").addEventListener("click", () => location.reload());
    document.querySelector("[data-act=page-failure-dismiss]").addEventListener("click", () => { document.getElementById("page-failure").hidden = true; });

    // The served name of the probabilities a report used, as the page shows it (plain text).
    function distributionName(distribution) {
      if (distribution === "raw") return uiText("raw", "보정 전");
      if (distribution === "calibrated") return uiText("calibrated", "보정 후");
      return distribution ? String(distribution) : uiText("unknown", "알 수 없는");
    }

    // Display words of a yes / no text column; the cell's value, sort and export stay "yes" / "no".
    function yesNoLabels() {
      return {yes: "예", no: "아니요"};
    }

    // Every server-derived string goes through esc() or escAttr() before it reaches innerHTML.
    // Markup-safe, and otherwise as given: for an attribute the page reads back (`data-*`, `value`, `id`),
    // where a changed character would name another group, table or option.
    // A carriage return is written as a reference: the parser turns a plain one into a line feed, and an
    // id read back from an attribute would name another question or none. A NUL has no such form (its
    // reference is U+FFFD as well), so an id that holds one opens by its link only.
    function escAttr(v) {
      return String(v ?? "").replace(/[&<>"'\r]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;", "\r": "&#13;"}[c]));
    }

    // A string as people may read it: a directional control (a mark, an embedding, an override or an
    // isolate) is shown as its escape, as the command line's error line shows it. Left as it is, it reorders
    // the characters after it, the page's own words included: a file name could end in another extension.
    function shownText(v) {
      return String(v ?? "").replace(/[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g, c => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
    }

    // Markup-safe text to read: `shownText`, then `escAttr`.
    function esc(v) {
      return escAttr(shownText(v));
    }

    // A failure no view caught (a bug in a renderer, a promise nobody awaited), said in one banner
    // rather than leaving a view half drawn. An aborted request is never one: it is an outdated one.
    // The message is cut to 300 characters, so the banner stays a short block; the console keeps the
    // whole of it. Each property is read once, and a reason that cannot be read or made a string is an
    // unknown error.
    function pageFailureText(reason) {
      let shown = "";
      try {
        if (reason && reason.name === "AbortError") return "";
        const message = reason && reason.message;
        const text = (typeof message === "string" ? message : String(reason ?? "")).trim();
        let n = 0;
        for (const ch of text) {
          if (n === 300) { shown += "\u2026"; break; }
          shown += ch;
          n += 1;
        }
      } catch (e) {
        shown = "";
      }
      return uiText("Something on this page failed: ", "페이지 오류 ") + (shown || uiText("an unknown error", "알 수 없는 오류")) +
        uiText(". Reload the page; if it happens again, the browser console has the details.", ". 페이지를 새로고침하세요. 반복되면 브라우저 콘솔을 확인하세요.");
    }

    function showPageFailure(reason) {
      const text = pageFailureText(reason);
      if (!text) return;
      const box = document.getElementById("page-failure");
      box.querySelector(".page-failure-text").textContent = text;
      // A new failure is read from its start, wherever the last one was scrolled to.
      box.scrollTop = 0;
      box.hidden = false;
    }

    // Which page this is, from its address: the list of a registry's projects (/p/), one project's
    // workbench (/p/<id>/; the id is a decimal string and is never read as a number, which could
    // not hold every one), or the workbench of one workspace (any other address).
    function pageScope(pathname) {
      const path = String(pathname || "");
      if (path === "/p/") return {kind: "registry"};
      const found = /^\/p\/([1-9][0-9]{0,18})\/$/.exec(path);
      return found ? {kind: "project", id: found[1]} : {kind: "workspace"};
    }

    // Where a request goes: a project's page asks its own project, except on the registry's routes.
    function requestUrl(url, pathname) {
      const scope = pageScope(pathname);
      if (scope.kind !== "project" || String(url).startsWith("/api/registry/")) return url;
      return "/p/" + scope.id + url;
    }

    // A project's address; null for anything but a registration number written plainly.
    function projectUrl(id) {
      return typeof id === "string" && /^[1-9][0-9]{0,18}$/.test(id) ? "/p/" + id + "/" : null;
    }

    // The header's words for the project a page shows: its name and slug as listed, or that the
    // list does not hold it. Text for `textContent`, never markup.
    function projectLabel(id, projects) {
      const found = (Array.isArray(projects) ? projects : []).find(p => p && p.id === id);
      return found ? String(found.name) + " (" + String(found.slug) + ")" : uiText("Not found: #{0}", "찾을 수 없음 #{0}", id);
    }

    // A refused request as an Error: its message is the server's `detail` or, without one, the
    // status line, and `detail` is set only for a sentence the server itself sent.
    async function responseError(res) {
      let detail = `${res.status} ${res.statusText}`;
      let said = null;
      try {
        const body = await res.json();
        if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        if (typeof body.detail === "string" && body.detail) said = body.detail;
      } catch (_) {}
      const err = new Error(detail);
      err.status = res.status;
      if (said !== null) err.detail = said;
      return err;
    }

    // A read. `signal` lets the shell drop a request a newer one has made pointless (a view asked
    // again with other settings, or a Refresh): an aborted request rejects with an AbortError, and
    // by then its view has moved on, so nothing shows it.
    async function fetchJson(url, signal) {
      const res = await fetch(requestUrl(url, location.pathname), {signal});
      if (!res.ok) throw await responseError(res);
      return res.json();
    }

    // A project as the registry's routes answer with one: its number as a key, the rest text.
    function isProject(p) {
      return Boolean(p) && typeof p === "object" && projectUrl(p.id) !== null
        && ["slug", "name", "workspace_path"].every(k => typeof p[k] === "string");
    }

    // All local writes use the page scope, same-origin credentials and no redirects.
    async function writeJson(method, url, body) {
      const init = body === undefined
        ? {method, redirect: "error"}
        : {method, redirect: "error", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
      const res = await fetch(requestUrl(url, location.pathname), init);
      if (!res.ok) throw await responseError(res);
      return res;
    }

    // A change to the registry (`s1 web --db`): the project the server answers with. An error
    // without a `status` is a change whose outcome is not known: no answer at all, a redirect (the
    // answer of another address says nothing about this request, so none is followed), or a 2xx
    // that does not hold the project.
    async function sendJson(method, url, body) {
      const res = await writeJson(method, url, body);
      let project = null;
      try {
        project = (await res.json()).project;
      } catch (_) {}
      if (!isProject(project)) throw new Error(uiText("the answer does not hold the project", "응답에 프로젝트가 없습니다"));
      return project;
    }

    // Kappa is null when undefined (both graders constant).
    function fmtKappa(k) {
      return k === null || k === undefined ? uiText("N/A", "해당 없음") : k.toFixed(3);
    }

    // A p- or q-value to four places as plain text; under 0.0001 as "< 0.0001", never as an exact
    // zero; "N/A" for anything that is not a number. `digits` asks for more places than four.
    function pText(p, digits) {
      if (typeof p !== "number" || !Number.isFinite(p)) return uiText("N/A", "해당 없음");
      return p < 0.0001 ? "< 0.0001" : p.toFixed(digits || 4);
    }

    // The same, for markup.
    function fmtP(p, digits) {
      return esc(pText(p, digits));
    }

    // A rate in [0, 1] as a percentage; null (no policy for the group) as "N/A".
    function fmtRate(r) {
      return r === null || r === undefined ? uiText("N/A", "해당 없음") : (r * 100).toFixed(1) + "%";
    }

    // A slice's answerability: `improve/slices.py` marks it answerable when n >= min_n and the
    // accuracy CI's lower end is above the null CI's upper end. Every other case is worded for what
    // decided it, since "below" was false for a slice above the null whose CIs overlap.
    function answerabilityVerdict(m, minN) {
      if (m.answerable) return {cls: "badge-ok", text: uiText("ANSWERABLE", "응답 가능")};
      if (m.n < minN) return {cls: "badge-info", text: uiText("TOO FEW (n < ", "표본 부족 (n < ") + Number(minN) + ")"};
      if (m.ci[1] < m.null_ci[0]) return {cls: "badge-err", text: uiText("BELOW NULL", "귀무 기준 미만")};
      return {cls: "badge-warn", text: uiText("NOT DISTINGUISHABLE FROM NULL", "귀무 기준과 구분 불가")};
    }

    function answerabilityBadge(m, minN) {
      const v = answerabilityVerdict(m, minN);
      return `<span class="badge ${v.cls}">${esc(v.text)}</span>`;
    }

    // The band's handles cannot cross: moving one past the other pushes the other along, so the
    // labels and the request always show the band evaluated (the server sorts a crossed pair).
    function pushBand(changedId) {
      const lo = document.getElementById("inp-tau-low"), hi = document.getElementById("inp-tau-high");
      if (parseFloat(lo.value) <= parseFloat(hi.value)) return;
      if (changedId === "inp-tau-low") hi.value = lo.value;
      else lo.value = hi.value;
    }

    // What a failed request means for the viewer: a file or directory to fix (400, 422), nothing to show
    // (404), a project registry another process held (503), a server bug (any other 5xx), or no
    // server at all (no status: the request never got an answer).
    function errorKind(err) {
      const code = err && typeof err.status === "number" ? err.status : null;
      if (code === null) return "network";
      if (code === 404) return "empty";
      if (code === 403) return "forbidden";
      if (code === 503) return "busy";
      if (code >= 500) return "server";
      return "input";
    }

    function showError(containerId, err) {
      document.getElementById(containerId).innerHTML = errorHtml(err);
    }

    // The files a response was computed without (`unread_files`), of one role when one is named:
    // each could not be read, which is not the same as there being none.
    function unreadFiles(d, role) {
      const list = d && Array.isArray(d.unread_files) ? d.unread_files : [];
      return list.filter(x => x && typeof x === "object" && typeof x.detail === "string" && (!role || x.role === role));
    }

    // One card per unread file, first in its view: the server's sentence naming the file, then
    // `without`, the page's own words for what the view shows without it.
    function unreadFilesHtml(list, without) {
      return list.map(x => `<div class="card"><div><span class="badge badge-warn">${uiText("FILE NOT READ", "파일을 읽지 못함")}</span> ${esc(x.detail)}</div><div class="sub">${without} ${uiText("Fix the file named above, then Refresh.", "위 파일을 고친 다음 새로고침하세요.")}</div></div>`).join("");
    }

    // The export-only column of a table whose rows an unread fit file would have changed; none otherwise.
    function fitUnreadColumn(unread) {
      return unread.length ? [{key: "fit_file", name: "fit_file", kind: "text", exportOnly: true}] : [];
    }

    // The unread files' own names, for a line of text; "" when every file was read.
    function unreadNames(d) {
      return unreadFiles(d).map(x => (typeof x.file === "string" && x.file.split(/[\\/]/).pop()) || String(x.role)).join(", ");
    }

    // A loader's outcome for an answer computed without a file, so the status line says so; nothing
    // when every file was read. `name` is the page's own name of the view. The line names each file
    // and no more: the reason is in the card, and a policy file's can be a sentence per row.
    function unreadOutcome(d, name) {
      const names = unreadNames(d);
      return names ? {partial: uiText("Partially loaded {0}. Not read: ", "{0} 일부만 표시합니다. 읽지 못한 파일 ", name) + names} : undefined;
    }

    // A failed request's card. `heading` is the page's own words naming what failed, for a view
    // that shows more than one report (never a server string).
    function errorHtml(err, heading) {
      const kind = errorKind(err);
      const head = heading ? `<h3>${heading}</h3>` : "";
      if (kind === "empty") {
        return `<div class="card state-card">${head}<strong>${uiText("Nothing to show.", "표시할 내용이 없습니다.")}</strong> ${esc(err.message)}</div>`;
      }
      const hint = {
        input: uiText("A file or directory could not be used: fix the one named above, then Refresh.", "위 파일이나 폴더를 확인한 다음 새로고침하세요."),
        forbidden: `${uiText("The review sheet, and every page of ", "검토 시트와 ")}<code>s1 web --db</code>${uiText(", is served to this computer only (a loopback address and Host, no proxy headers). Open the workbench at http&#58;//127.0.0.1 or localhost. Docker bridge mode requires --bridge-key-file for file-backed sheets and registries. See the Workbench guide.", "의 모든 페이지는 로컬 컴퓨터에서만 열 수 있습니다. 프록시 헤더 없이 루프백 주소와 Host를 사용하세요. 127.0.0.1 또는 localhost에서 여세요. Docker 브리지에서 파일 기반 시트와 레지스트리를 사용하려면 --bridge-key-file이 필요합니다. Workbench 가이드를 참고하세요.")}`,
        busy: uiText("The project registry was busy (another process was writing it): Refresh to try again.", "다른 프로세스가 프로젝트를 기록 중입니다. 새로고침해 다시 시도하세요."),
        server: `${uiText("The server failed on this request; the terminal running ", "서버 오류입니다. ")}<code>s1 web</code>${uiText(" has the traceback.", " 실행 터미널에서 오류 기록을 확인하세요.")}`,
        network: `${uiText("No answer from the server: is ", "서버가 응답하지 않습니다. ")}<code>s1 web</code>${uiText(" still running?", " 실행 상태를 확인하세요.")}`,
      }[kind];
      return `<div class="card">${head}<div><span class="badge badge-err">ERROR</span> ${esc(err.message)}</div><div class="sub">${hint}</div></div>`;
    }

    // Run a view's loader; a failure is shown unless a newer request for the view has started.
    function run(loader, containerId, ctx) {
      return loader(ctx).catch(err => {
        if (isAborted(err)) return {aborted: true};
        if (!isStale(ctx)) showError(containerId, err);
        return {failure: String(err.message).split(/\r?\n/)[0]};
      });
    }

    // A request the page itself dropped (`AbortController`): not a failure, and never an error card.
    function isAborted(err) {
      return Boolean(err) && err.name === "AbortError";
    }

    function isStale(ctx) {
      return Boolean(ctx && ctx.isCurrent && !ctx.isCurrent());
    }

    function showLoading(containerId) {
      const el = document.getElementById(containerId);
      el.setAttribute("aria-busy", "true");
      el.innerHTML = '<div class="card"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton short"></div></div>';
    }

