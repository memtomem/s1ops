    // --- projects ----------------------------------------------------------------------------------
    // The projects of the registry `s1 web --db` serves (/api/registry/projects), each row as served.
    // An id is a decimal string: shown, sorted (the kit's natural order) and passed on as text.
    function projectsTable(d) {
      return {
        spec: {id: "projects:all", caption: uiText("Registered projects", "등록된 프로젝트"), file: "projects", columns: [
          {key: "id", name: "ID", kind: "text"},
          {key: "open", name: uiText("Open", "열기"), kind: "button", act: "project-open", text: uiText("Open", "열기"), labelKey: "name", data: {id: "id"}},
          // Named by the slug, which no two projects share (a display name may be given twice).
          {key: "rename", name: uiText("Rename", "이름 변경"), kind: "button", act: "project-rename-open", text: uiText("Rename", "이름 변경"), labelKey: "slug", data: {id: "id"}},
          {key: "remove", name: uiText("Remove", "등록 해제"), kind: "button", act: "project-remove-open", variant: "danger-quiet", text: uiText("Remove", "등록 해제"), labelKey: "slug", data: {id: "id"}},
          {key: "name", name: uiText("Name", "이름"), kind: "text"},
          {key: "slug", name: uiText("Slug", "슬러그"), kind: "text"},
          {key: "workspace_path", name: uiText("Workspace directory", "작업 공간 폴더"), kind: "text", wide: true, mono: true},
        ]},
        rows: Array.isArray(d.projects) ? d.projects : [],
      };
    }

    // No table where there is nothing to list.
    function projectsTables(d) {
      const t = projectsTable(d || {});
      return t.rows.length ? {[t.spec.id]: t} : {};
    }

    function renderProjects(d, opts) {
      const o = opts || {};
      const t = projectsTable(d || {});
      const file = d && d.registry && typeof d.registry.path === "string" ? d.registry.path : null;
      const where = file === null ? "" : `${uiText(" Registry file: ", " 레지스트리 파일 ")}<code>${esc(file)}</code>.`;
      const how = `${uiText("Register a workspace directory with the form above, or with ", "위 양식이나 다음 명령으로 폴더를 등록하세요. ")}<code>s1 project add SLUG --workspace DIR --db FILE</code>${uiText(", then Refresh.", ". 이후 새로고침하세요.")}`;
      if (!t.rows.length) {
        return `<div class="card state-card"><strong>${uiText("No project is registered.", "등록된 프로젝트가 없습니다.")}</strong> ${how}${where}</div>`;
      }
      return `<div class="card"><h3>${uiText("Projects of this registry", "프로젝트 목록")}</h3>
        <div class="sub">${uiText("Open shows a project's workbench: its own workspace directory, read on every request. Rename changes the display name only; Remove takes the registration out and leaves the directory. {0}{1}", "열기를 누르면 요청마다 해당 폴더를 읽습니다. 이름 변경은 표시 이름만 바꾸며 등록 해제 후에도 폴더는 남습니다. {0}{1}", how, where)}</div>
        ${tableHtml(t.spec, t.rows, o.tstate)}</div>`;
    }

    async function loadProjects(ctx = {}) {
      const d = await fetchJson("/api/registry/projects", ctx.signal);
      if (isStale(ctx)) return;
      // Kept only once it is on screen, as every view's payload.
      document.getElementById("projects-container").innerHTML = renderProjects(d, ctx.opts ? ctx.opts() : {});
      if (ctx.keep) ctx.keep(d);
    }

    // Changing the registry from its page: add a project (the form), rename one or remove its
    // registration (a row's button, then its dialog). The page decides nothing: it sends what was
    // typed, says what the server answered, in one place, and reads the list again.

    // The request of a change; null (nothing is sent) for a project number that is not one.
    function projectWriteRequest(act, fields) {
      if (act === "project-add") {
        const body = {slug: fields.slug, workspace_path: fields.path};
        // An empty box is no name given (the server names the project by its slug), not an empty name.
        if (fields.name !== "") body.name = fields.name;
        return {method: "POST", url: "/api/registry/projects", body};
      }
      if (projectUrl(fields.id) === null) return null;
      const url = "/api/registry/projects/" + fields.id;
      if (act === "project-rename") return {method: "PATCH", url, body: {name: fields.name}};
      if (act === "project-remove") return {method: "DELETE", url};
      return null;
    }

    // What a change did, from the project the server answered with. Text for `textContent`.
    function projectResultText(act, project) {
      const who = uiText("project #", "프로젝트 #") + project.id + ": " + project.name + " (" + project.slug + ")";
      if (act === "project-add") return uiText("Added ", "등록 완료 ") + who + ".";
      if (act === "project-rename") return uiText("Renamed ", "이름 변경 완료 ") + who + ".";
      return uiText("Removed ", "등록 해제 완료 ") + who + uiText(" from the registry. The workspace directory stays: ", " . 작업 공간 폴더는 유지됩니다 ") + project.workspace_path;
    }

    // A change that did not succeed: `refused` when the server said why with a 4xx or a 503 (it
    // answers so before it writes, and a busy registry was left as it was), else `unconfirmed`: no
    // answer, any other failure, or an answer that is not the server's own sentence or project.
    function projectOutcome(err) {
      const code = err && typeof err.status === "number" ? err.status : null;
      const said = Boolean(err) && typeof err.detail === "string";
      return code !== null && said && ((code >= 400 && code < 500) || code === 503) ? "refused" : "unconfirmed";
    }

    function projectFailureText(err) {
      if (projectOutcome(err) === "refused") return uiText("Nothing was changed: ", "변경 사항 없음 ") + err.detail;
      return uiText("No usable answer from the server: the registry may or may not have been changed. Refresh to see it before trying again.", "서버 응답을 확인하지 못했습니다. 새로고침으로 변경 여부를 확인한 후 다시 시도하세요.");
    }

    // The one line every change's wait and outcome are written to (a status: announced wherever the
    // focus is, and kept in view by the stylesheet wherever the list is scrolled to).
    function setProjectResult(kind, text) {
      const el = document.getElementById("projects-result");
      el.textContent = text;
      if (kind) el.dataset.kind = kind;
      else delete el.dataset.kind;
    }

    // A row's Rename or Remove: its dialog, saying which project the kept list (what is on screen)
    // holds under that number. None opens while a change is out: one change at a time has a
    // dialog, and that one is closed as the change is sent.
    function openProjectDialog(kind, id) {
      if (document.getElementById("tab-projects").dataset.writing) {
        setProjectResult("waiting", uiText("Still waiting for the registry's answer to the last change.", "마지막 변경에 대한 응답을 기다리는 중입니다."));
        return;
      }
      const d = viewData.projects;
      const found = d && Array.isArray(d.projects) ? d.projects.find(p => p && p.id === id) : null;
      if (!found || projectUrl(id) === null) return;
      const dialog = document.getElementById("dlg-project-" + kind);
      const who = uiText("Project #", "프로젝트 #") + id + ": " + String(found.name) + " (" + String(found.slug) + ")";
      dialog.dataset.id = id;
      document.getElementById("dlg-project-" + kind + "-what").textContent = kind === "remove"
        ? who + uiText(". Only the registration is removed; the workspace directory stays: ", ". 등록만 해제하고 작업 공간 폴더는 유지합니다 ") + String(found.workspace_path)
        : who;
      if (kind === "rename") document.getElementById("inp-project-rename").value = String(found.name);
      dialog.showModal();
    }

    function markProjectWriting(on) {
      const pane = document.getElementById("tab-projects");
      if (on) pane.dataset.writing = "1";
      else delete pane.dataset.writing;
      pane.querySelectorAll(".project-submit").forEach(b => {
        if (on) b.setAttribute("aria-disabled", "true");
        else b.removeAttribute("aria-disabled");
      });
    }

    // Send one change; a second is not sent while one is out.
    async function submitProject(act) {
      if (document.getElementById("tab-projects").dataset.writing) return;
      const dialog = act === "project-add" ? null : document.getElementById(act === "project-rename" ? "dlg-project-rename" : "dlg-project-remove");
      const boxes = ["inp-project-slug", "inp-project-path", "inp-project-name"].map(id => document.getElementById(id));
      const typed = boxes.map(b => b.value);
      const req = projectWriteRequest(act, act === "project-add"
        ? {slug: typed[0], path: typed[1], name: typed[2]}
        : {id: dialog.dataset.id, name: document.getElementById("inp-project-rename").value});
      if (!req) return;
      markProjectWriting(true);
      // Once sent, a change cannot be taken back: its dialog goes at once, so nothing on screen
      // offers to cancel it, and the wait is said where the answer will be.
      if (dialog && dialog.open) dialog.close();
      setProjectResult("waiting", uiText("Sent: waiting for the registry's answer.", "전송했습니다. 응답을 기다리는 중입니다."));
      let kind = "unconfirmed";
      let text = "";
      try {
        text = projectResultText(act, await sendJson(req.method, req.url, req.body));
        kind = "done";
      } catch (err) {
        kind = projectOutcome(err);
        text = projectFailureText(err);
      } finally {
        markProjectWriting(false);
      }
      settleProject(act, kind, text, boxes, typed);
    }

    // A change was answered, or was not: its sentence is written, and after a success the list is
    // read again (no row is changed here). The boxes of the form are emptied only when they still
    // hold what was sent. The focus moves, to the sentence, only when nothing holds it or what
    // holds it is about to go: a control of the list a success replaces (where a closed dialog
    // gave it back to the row's button).
    function settleProject(act, kind, text, boxes, typed) {
      setProjectResult(kind, text);
      const done = kind === "done";
      if (done && act === "project-add" && boxes.every((b, i) => b.value === typed[i])) boxes.forEach(b => { b.value = ""; });
      const at = document.activeElement;
      const list = document.getElementById("projects-container");
      if (!at || at === document.body || (done && list.contains(at))) {
        document.getElementById("projects-result").focus();
      }
      if (done) reloadProjects();
    }

    // Read the list again, as a Refresh of this one view.
    function reloadProjects() {
      delete loadedSig.projects;
      if (STATE.view === "projects") runView("projects");
    }

