    // The first statements of the page's script, before any other part's: a failure anywhere after
    // them is said in the banner, and the banner's own buttons work whatever else failed to start.
    window.addEventListener("error", ev => showPageFailure(ev.error || {message: ev.message}));
    window.addEventListener("unhandledrejection", ev => showPageFailure(ev.reason));
    document.querySelector("[data-act=page-reload]").addEventListener("click", () => location.reload());
    document.querySelector("[data-act=page-failure-dismiss]").addEventListener("click", () => { document.getElementById("page-failure").hidden = true; });

    // Every server-derived string goes through esc() before it reaches innerHTML.
    function esc(v) {
      return String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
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
      return "Something on this page failed: " + (shown || "an unknown error") +
        ". Reload the page; if it happens again, the browser console has the details.";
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
      return found ? String(found.name) + " (" + String(found.slug) + ")" : "Not found: #" + id;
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
      if (!isProject(project)) throw new Error("the answer does not hold the project");
      return project;
    }

    // Kappa is null when undefined (both graders constant).
    function fmtKappa(k) {
      return k === null || k === undefined ? "N/A" : k.toFixed(3);
    }

    // A p- or q-value to four places as plain text; under 0.0001 as "< 0.0001", never as an exact
    // zero; "N/A" for anything that is not a number.
    function pText(p) {
      if (typeof p !== "number" || !Number.isFinite(p)) return "N/A";
      return p < 0.0001 ? "< 0.0001" : p.toFixed(4);
    }

    // The same, for markup.
    function fmtP(p) {
      return esc(pText(p));
    }

    // A rate in [0, 1] as a percentage; null (no policy for the group) as "N/A".
    function fmtRate(r) {
      return r === null || r === undefined ? "N/A" : (r * 100).toFixed(1) + "%";
    }

    // A slice's answerability: `improve/slices.py` marks it answerable when n >= min_n and the
    // accuracy CI's lower end is above the null CI's upper end. Every other case is worded for what
    // decided it, since "below" was false for a slice above the null whose CIs overlap.
    function answerabilityVerdict(m, minN) {
      if (m.answerable) return {cls: "badge-ok", text: "ANSWERABLE"};
      if (m.n < minN) return {cls: "badge-info", text: "TOO FEW (n < " + Number(minN) + ")"};
      if (m.ci[1] < m.null_ci[0]) return {cls: "badge-err", text: "BELOW NULL"};
      return {cls: "badge-warn", text: "NOT DISTINGUISHABLE FROM NULL"};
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

    // A failed request's card. `heading` is the page's own words naming what failed, for a view
    // that shows more than one report (never a server string).
    function errorHtml(err, heading) {
      const kind = errorKind(err);
      const head = heading ? `<h3>${heading}</h3>` : "";
      if (kind === "empty") {
        return `<div class="card state-card">${head}<strong>Nothing to show.</strong> ${esc(err.message)}</div>`;
      }
      const hint = {
        input: "A file or directory could not be used: fix the one named above, then Refresh.",
        forbidden: "The review sheet, and every page of <code>s1 web --db</code>, is served to this computer only (a loopback address and Host, no proxy headers). Open the workbench at http&#58;//127.0.0.1 or localhost. Docker bridge mode requires --bridge-key-file for file-backed sheets and registries. See the Workbench guide.",
        busy: "The project registry was busy (another process was writing it): Refresh to try again.",
        server: "The server failed on this request; the terminal running <code>s1 web</code> has the traceback.",
        network: "No answer from the server: is <code>s1 web</code> still running?",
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

