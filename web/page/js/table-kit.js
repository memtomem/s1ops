    // --- table kit ------------------------------------------------------------------------------
    // A spec is {id, caption, file, columns}; a column is {key, name, kind, digits, exportOnly} with
    // kind "text" (escaped), "num" (fmtNum), "p" (a p- or q-value, pText), "range" (a [lo, hi]
    // pair) or "button" ({act, text, data: {attribute: key}, labelKey: the key whose value
    // completes its accessible name, whenKey: a key whose falsy value leaves the cell empty; never
    // exported). `digitsKey` takes a row's places from that
    // row, `sortBy` sorts the column by another (numeric) key of the row (which need not be a
    // column), `wide` marks a column of prose (it keeps a readable width when the table is wider
    // than its card and scrolls), and `showOnly` is a column of text
    // the page made from served values: shown and filtered, never exported (the values it was made
    // from are export-only columns). The view state of a table (sort column, direction, filter text) is
    // kept by the shell per table id; the renderers only read it.

    // A number to `digits` places; anything that is not a finite number as "N/A".
    function fmtNum(v, digits) {
      return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits === undefined ? 3 : digits) : "N/A";
    }

    // The page sizes a table offers, the first its default; 0 is every row.
    function pageSizes() {
      return [50, 100, 0];
    }

    function tableState(tstate, id) {
      const st = tstate && Object.prototype.hasOwnProperty.call(tstate, id) ? tstate[id] : null;
      return {
        sort: st && typeof st.sort === "string" ? st.sort : "",
        dir: st && st.dir === "desc" ? "desc" : "asc",
        q: st && typeof st.q === "string" ? st.q : "",
        page: st && Number.isInteger(st.page) && st.page > 0 ? st.page : 0,
        size: st && pageSizes().includes(st.size) ? st.size : pageSizes()[0],
      };
    }

    // The page of the view's rows shown: its index clamped to the last page, and the slice. Exports
    // take the whole view (viewRows), never a page.
    function pageOf(n, st) {
      const pages = st.size ? Math.max(1, Math.ceil(n / st.size)) : 1;
      const page = Math.min(st.page, pages - 1);
      const start = st.size ? page * st.size : 0;
      return {page, pages, start, end: st.size ? Math.min(n, start + st.size) : n};
    }

    // A table that a chart names as its details (`allRows`, set where the chart is drawn) holds every
    // row the chart draws, so it is never paged: each mark keeps its row on the page.
    function pagedState(spec, st) {
      return spec.allRows ? {...st, page: 0, size: 0} : st;
    }

    // Below a table holding more rows than the smallest page: which rows are shown, the page size and
    // the two page buttons (disabled at either end). Empty for a table that fits one page.
    function tablePagerHtml(spec, n, st) {
      if (spec.allRows || n <= pageSizes()[0]) return "";
      const id = esc(spec.id);
      const name = esc(tableName(spec));
      const pg = pageOf(n, st);
      const sizes = pageSizes().map(s => `<option value="${s}"${s === st.size ? " selected" : ""}>${s ? s + " rows" : "All rows"}</option>`).join("");
      return `
            <span class="tk-range sub">Rows ${pg.start + 1}–${pg.end} of ${n}</span>
            <select class="tk-size" data-act="tk-size" data-table="${id}" aria-label="Rows per page: ${name}">${sizes}</select>
            <button type="button" class="tool" data-act="tk-page" data-dir="prev" data-table="${id}" aria-label="Previous page: ${name}"${pg.page === 0 ? " disabled" : ""}>Previous</button>
            <button type="button" class="tool" data-act="tk-page" data-dir="next" data-table="${id}" aria-label="Next page: ${name}"${pg.page >= pg.pages - 1 ? " disabled" : ""}>Next</button>`;
    }

    // A cell as the viewer reads it (and as the filter matches it).
    function cellText(c, r) {
      const v = r[c.key];
      const digits = c.digitsKey ? r[c.digitsKey] : c.digits;
      if (c.kind === "num") return fmtNum(v, digits);
      if (c.kind === "p") return pText(v);
      if (c.kind === "range") return Array.isArray(v) ? "[" + fmtNum(v[0], digits) + ", " + fmtNum(v[1], digits) + "]" : "N/A";
      return v === null || v === undefined ? "" : String(v);
    }

    function shownColumns(spec) {
      return spec.columns.filter(c => !c.exportOnly);
    }

    function dataColumns(spec) {
      return spec.columns.filter(c => c.kind !== "button" && !c.showOnly);
    }

    // Rows any shown cell of which contains the filter text, ignoring case.
    function filterRows(spec, rows, q) {
      const needle = String(q || "").trim().toLowerCase();
      if (!needle) return rows.slice();
      const cols = shownColumns(spec).filter(c => c.kind !== "button");
      return rows.filter(r => cols.some(c => cellText(c, r).toLowerCase().includes(needle)));
    }

    // Rows ordered by one column: numbers numerically (a range by its lower end), text in natural
    // order; missing values last in either direction; ties keep their order.
    function sortRows(spec, rows, sort, dir) {
      const col = spec.columns.find(cc => cc.key === sort && cc.kind !== "button");
      if (!col) return rows.slice();
      const c = col.sortBy ? {key: col.sortBy, kind: "num"} : col;
      const sign = dir === "desc" ? -1 : 1;
      const keyOf = r => {
        const v = c.kind === "range" ? (Array.isArray(r[c.key]) ? r[c.key][0] : null) : r[c.key];
        if (c.kind === "text") return v === null || v === undefined ? null : String(v);
        return typeof v === "number" && Number.isFinite(v) ? v : null;
      };
      return rows.map((r, i) => [r, i, keyOf(r)]).sort((a, b) => {
        if (a[2] === null || b[2] === null) return a[2] === b[2] ? a[1] - b[1] : (a[2] === null ? 1 : -1);
        const cmp = c.kind === "text" ? a[2].localeCompare(b[2], undefined, {numeric: true}) : a[2] - b[2];
        return cmp ? sign * cmp : a[1] - b[1];
      }).map(e => e[0]);
    }

    // The rows a table shows and exports: filtered, then sorted.
    function viewRows(spec, rows, st) {
      return sortRows(spec, filterRows(spec, rows, st.q), st.sort, st.dir);
    }

    function tableCountText(shown, total) {
      return shown === total ? `${total} rows` : `${shown} of ${total} rows`;
    }

    function cellHtml(c, r) {
      if (c.kind === "button") {
        if (c.whenKey && !r[c.whenKey]) return "<td></td>";
        const data = Object.entries(c.data || {}).map(([attr, key]) => `data-${esc(attr)}="${esc(r[key])}"`).join(" ");
        const label = c.labelKey ? ` aria-label="${esc(c.text + ": " + r[c.labelKey])}"` : "";
        const variant = c.variant ? " " + c.variant : "";
        return `<td><button type="button" class="tool${esc(variant)}" data-act="${esc(c.act)}" ${data}${label}>${esc(c.text)}</button></td>`;
      }
      return `<td class="mono${c.kind === "text" ? "" : " num"}${c.wide ? " wide" : ""}${c.mono ? " keep-mono" : ""}">${esc(cellText(c, r))}</td>`;
    }

    // A per-card table keeps its visible caption short and includes the card in its accessible name.
    function tableName(spec) {
      return spec.context ? spec.caption + " for " + spec.context : spec.caption;
    }

    // Group fields can contain the separator, so include the group's position in this report.
    function tableGroupContext(g, index) {
      return "group " + (index + 1) + ": " + [g.question_id, g.model_served, g.primitive].join(" · ");
    }

    // The header (sort buttons, `aria-sort`) and body: what a sort or filter re-renders.
    function tableBodyHtml(spec, rows, st) {
      const cols = shownColumns(spec);
      const all = viewRows(spec, rows, st);
      const pg = pageOf(all.length, pagedState(spec, st));
      const shown = all.slice(pg.start, pg.end);
      const head = cols.map(c => {
        if (c.kind === "button") return `<th><span class="sr-only">${esc(c.name)}</span></th>`;
        const on = st.sort === c.key;
        const aria = on ? (st.dir === "desc" ? "descending" : "ascending") : "none";
        const mark = on ? (st.dir === "desc" ? " ▼" : " ▲") : "";
        return `<th aria-sort="${aria}"><button type="button" class="tk-sort" data-act="tk-sort" data-table="${esc(spec.id)}" data-col="${esc(c.key)}">${esc(c.name)}${mark}</button></th>`;
      }).join("");
      const body = shown.map(r => `<tr>${cols.map(c => cellHtml(c, r)).join("")}</tr>`).join("");
      const empty = `<tr><td colspan="${cols.length}" class="sub">${rows.length ? "No rows match the filter." : "No rows."}</td></tr>`;
      return `<table aria-label="${esc(tableName(spec))}"><thead><tr>${head}</tr></thead><tbody>${body || empty}</tbody></table>`;
    }

    // A table with its toolbar: title, filter box, row count and the two exports.
    function tableHtml(spec, rows, tstate) {
      const st = tableState(tstate, spec.id);
      const id = esc(spec.id);
      const name = esc(tableName(spec));
      const shown = viewRows(spec, rows, st).length;
      const domId = spec.domId ? ` id="${esc(spec.domId)}"` : "";
      return `
        <div class="tk" data-table="${id}"${domId}>
          <div class="tk-toolbar">
            <span class="tk-title">${esc(spec.caption)}</span>
            <input type="search" class="tk-filter" data-table="${id}" aria-label="Filter rows: ${name}" placeholder="Filter rows" value="${esc(st.q)}" />
            <span class="tk-count sub" aria-live="polite">${esc(tableCountText(shown, rows.length))}</span>
            <button type="button" class="tool" data-act="tk-csv" data-table="${id}" aria-label="CSV: ${name}">CSV</button>
            <button type="button" class="tool" data-act="tk-json" data-table="${id}" aria-label="JSON: ${name}">JSON</button>
          </div>
          <div class="tk-body" role="region" aria-label="${name}" tabindex="0">${tableBodyHtml(spec, rows, st)}</div>
          <div class="tk-pager">${tablePagerHtml(spec, shown, st)}</div>
        </div>`;
    }

    // One CSV field (RFC 4180): quoted when it holds a comma, quote or line break. A string starting
    // with = + - @, a tab or a carriage return (OWASP's list) gets a leading ' so a spreadsheet does
    // not run it as a formula; numbers are
    // written as JavaScript prints them (shortest exact), so a negative number is never prefixed.
    function csvCell(v) {
      if (v === null || v === undefined) return "";
      if (typeof v === "number") return Number.isFinite(v) ? String(v) : "";
      if (typeof v === "boolean") return String(v);
      let s = typeof v === "string" ? v : JSON.stringify(v);
      if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
      return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    }

    // Every data column, shown or export-only; a range is two columns, `<key>_lo` and `<key>_hi`.
    function toCsv(spec, rows) {
      const cols = dataColumns(spec);
      const header = cols.flatMap(c => c.kind === "range" ? [c.key + "_lo", c.key + "_hi"] : [c.key]);
      const cells = r => cols.flatMap(c => {
        const v = r[c.key];
        if (c.kind !== "range") return [v];
        return Array.isArray(v) ? [v[0], v[1]] : [null, null];
      });
      return [header, ...rows.map(cells)].map(line => line.map(csvCell).join(",")).join("\r\n") + "\r\n";
    }

    // The same rows and columns with their values as served (no prefix, no rounding).
    function toJsonRows(spec, rows) {
      const cols = dataColumns(spec);
      return JSON.stringify(rows.map(r => Object.fromEntries(cols.map(c => [c.key, r[c.key] === undefined ? null : r[c.key]]))), null, 2) + "\n";
    }

    // A download name from workspace identifiers: letters, digits, dot, dash and underscore only.
    function fileSafe(name) {
      return String(name).replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 160) || "table";
    }

    function downloadText(name, text, type) {
      downloadBlob(name, new Blob([text], {type}));
    }

    function downloadBlob(name, blob) {
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      // Late enough for every browser to have started the download (WebKit starts it asynchronously).
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    }

    // What the fit did on these records: the bootstrap CI of ECE(after) - ECE(before), then
    // where the fitted ECE sits against its own noise floor; null without a complete verdict (no
    // fit, or no interval or floor for it). The card's fit badges and the overview both read it.
    function fitVerdict(g) {
      const delta = g.delta_ci && g.delta_ci.ece_mass;
      const floor = g.ece_floor_after && g.ece_floor_after.mass;
      if (!g.after || !delta || !floor) return null;
      const [cls, text] = delta[0] > 0 ? ['badge-err', 'Fit worsened ECE']
        : delta[1] < 0 ? ['badge-ok', 'Fit improved ECE']
        : ['badge-info', 'No clear ECE change'];
      const above = g.after.ece_mass > floor.p95;
      const inSample = g.fit ? g.fit.n_in_sample : 0;
      return {delta, floor, cls, text, above, inSample};
    }

    // The raw distribution against its noise floor: the card's first badge.
    function rawFloorVerdict(g) {
      const floor = g.ece_floor && g.ece_floor.mass ? g.ece_floor.mass : {mean: 0, p95: 0};
      return {floor, above: g.before.ece_mass > floor.p95};
    }

    // The status badges a calibration card shows for a group, as classes and names. With a
    // complete fit verdict its after-fit floor badge stands for the group, not the raw one (the
    // raw distribution's miscalibration is what a fit is for).
    function calibStatusBadges(g) {
      const out = (g.warnings || []).map(() => ({cls: "badge-warn", name: "warning"}));
      const v = fitVerdict(g);
      if (!v) {
        const raw = rawFloorVerdict(g);
        out.push(raw.above ? {cls: "badge-warn", name: "miscalibrated"} : {cls: "badge-ok", name: "within floor"});
        return out;
      }
      if (v.inSample) out.push({cls: "badge-warn", name: "not held out"});
      out.push({cls: v.cls, name: v.text});
      out.push(v.above ? {cls: "badge-warn", name: "miscalibrated after fit"} : {cls: "badge-ok", name: "within floor after fit"});
      return out;
    }

    function fitVerdictHtml(g) {
      const v = fitVerdict(g);
      if (!v) return '';
      const {delta, floor, cls, text, above, inSample} = v;
      const signed = x => `${x >= 0 ? '+' : ''}${x.toFixed(3)}`;
      return `
        <div>
          ${inSample ? `<span class="badge badge-warn">Not held out: ${inSample} of ${g.n} records were in the fit's sample</span>` : ''}
          <span class="badge ${cls}">${text} (Δ bootstrap 95% CI [${signed(delta[0])}, ${signed(delta[1])}])</span>
          <span class="badge ${above ? 'badge-warn' : 'badge-ok'}">
            ${above ? `Miscalibrated after fit (${esc(g.direction_after)})` : 'Within Noise Floor after fit'}
            / floor ${floor.p95.toFixed(4)}
          </span>
        </div>
      `;
    }

    // Groups from /api/groups, indexed by the pickers' option values, and whether they are known.
    let GROUPS = [];
    let groupsState = "loading";
    let groupsError = "";
    let groupsSeq = 0;

    function fillGroupPicker(groups) {
      GROUPS = groups || [];
      groupsState = "ok";
      ["flt-group", "inp-group"].forEach(id => {
        const picker = document.getElementById(id);
        // Rebuilt on every load, since positions change with the records; the default entry stays.
        picker.querySelectorAll("option").forEach(o => {
          if (o.value !== "") o.remove();
        });
        GROUPS.forEach((g, i) => {
          const option = document.createElement("option");
          option.value = String(i);
          // textContent, never innerHTML: these are workspace identifiers.
          option.textContent = [g.question_id, g.model_served, g.primitive].join(" · ");
          picker.appendChild(option);
        });
      });
      render();
    }

    function groupsFailed(err) {
      GROUPS = [];
      groupsState = "error";
      groupsError = err.message;
      render();
    }

    // Only the latest groups request is applied, success or failure.
    function loadGroups() {
      const seq = ++groupsSeq;
      groupsState = "loading";
      // The picker reads records.jsonl only, so a fits.json error in the overview leaves it usable.
      return fetchJson("/api/groups")
        .then(d => { if (seq === groupsSeq) fillGroupPicker(d.groups); })
        .catch(err => { if (seq === groupsSeq) groupsFailed(err); });
    }

    // The header line: counts and the missing files. Text only (textContent).
    function overviewMetaText(data) {
      const missing = data.missing_files || [];
      return `Records: ${data.n_records} | Groups: ${data.n_groups}` +
        (missing.length ? ` | Missing: ${missing.join(", ")}` : "");
    }

    // The package version beside the name: the served string, or nothing when the answer has none.
    function versionText(data) {
      return data && typeof data.version === "string" && data.version ? "v" + data.version : "";
    }

    // Only the latest header request writes (a Refresh can overtake an earlier one).
    let metaSeq = 0;

    async function loadMeta() {
      const seq = ++metaSeq;
      try {
        const data = await fetchJson("/api/overview");
        if (seq !== metaSeq) return;
        document.getElementById("overview-meta").textContent = overviewMetaText(data);
        document.getElementById("brand-version").textContent = versionText(data);
      } catch (err) {
        if (seq !== metaSeq) return;
        document.getElementById("overview-meta").textContent = `Workspace error: ${err.message}`;
      }
    }

    // The workspace files (fileInfo's keys) that /api/overview names no path for.
    function overviewAbsent(data) {
      const files = data.files || {};
      return Object.keys(fileInfo()).filter(k => files[k] === null || files[k] === undefined);
    }

    // The overview's first card while the workspace lacks a file of the main path (records, then a
    // fit, then a policy): each missing step in that order with the command that writes its file.
    // The other files feed one view each; they are counted here and listed under Workspace files.
    // Static text only: nothing served is interpolated.
    function nextStepsHtml(absent) {
      const steps = {
        records: {title: "Probe a model", why: "Every view reads the records of a model's answers.",
          cmd: "s1 probe questions.json --states states_local.jsonl --backend <backend> --model <model> --ledger ledger.jsonl --cap-usd <cap> -o records.jsonl"},
        fits: {title: "Fit a calibration map", why: "Calibration shows the after-fit curve, and a calibrated policy needs it.",
          cmd: "s1 fit <held-out records> -o fits.json --method temperature"},
        policy: {title: "Tune a routing policy", why: "The simulator compares against it; drift reports its escalation rate.",
          cmd: "s1 policy tune records.jsonl -o policy.json --error-budget 0.10"},
      };
      const core = Object.keys(steps).filter(k => absent.includes(k));
      if (!core.length) return "";
      const optional = absent.length - core.length;
      const demo = absent.includes("records")
        ? `<p class="sub">To look around first, write a sample workspace and open it: <code>s1 demo s1-demo</code>, then <code>s1 web --workspace s1-demo</code>.</p>`
        : "";
      return `
        <div class="card next-steps">
          <h3>Next steps</h3>
          <p class="sub">Run these in the workspace directory, then press Refresh.</p>
          <ol>${core.map(k => `
            <li><strong>${esc(steps[k].title)}</strong> <span class="sub">${esc(steps[k].why)}</span>
              <code class="next-cmd">${esc(steps[k].cmd)}</code></li>`).join("")}
          </ol>
          ${demo}
          ${optional ? `<p class="sub">${optional} other workspace file${optional === 1 ? " is" : "s are"} missing; each feeds one view (see Workspace files below).</p>` : ""}
        </div>`;
    }

    // The landing view: what the workspace holds, per group, and which files are missing and what
    // writes them. Counts are workspace-wide; the group filter does not apply here.
    function renderOverview(data) {
      const info = fileInfo();
      const files = data.files || {};
      const keys = Object.keys(info);
      // `files` names each path, null when nothing is there; the file shown is the path's own name.
      const isMissing = k => files[k] === null || files[k] === undefined;
      const absent = overviewAbsent(data);
      const groups = data.groups || [];
      const groupRows = groups.map(g => `
            <tr>
              <td class="mono">${esc(g.question_id)}</td>
              <td class="mono">${esc(g.model_served)}</td>
              <td class="mono">${esc(g.primitive)}</td>
              <td class="mono">${Number(g.n_records)}</td>
              <td>${g.has_fit ? '<span class="badge badge-ok">fitted</span>' : '<span class="badge badge-none">no fit</span> <span class="sub">run <code>s1 fit</code></span>'}</td>
              <td><button type="button" class="tool" data-act="open-group" data-qid="${esc(g.question_id)}" data-model="${esc(g.model_served)}" data-prim="${esc(g.primitive)}">Open in Calibration</button></td>
            </tr>`).join("");
      const fileRows = keys.map(k => `
            <tr>
              <td class="mono">${isMissing(k) ? info[k].file : esc(String(files[k]).split(/[\\/]/).pop())}</td>
              <td>${isMissing(k) ? '<span class="badge badge-warn">missing</span>' : '<span class="badge badge-ok">present</span>'}</td>
              <td class="sub">${info[k].views}</td>
              <td class="sub">${isMissing(k) ? `<code>${info[k].producer}</code>` : ''}</td>
            </tr>`).join("");
      return `
        <div class="overview-grid">
          <div class="card"><div class="sub">Records</div><div class="kpi">${Number(data.n_records)}</div>
            <div class="sub">${Number(data.n_calibrated_records)} carry a calibrated distribution</div></div>
          <div class="card"><div class="sub">Groups (question · model · primitive)</div><div class="kpi">${Number(data.n_groups)}</div>
            <div class="sub">metrics are never pooled across groups</div></div>
          <div class="card"><div class="sub">Workspace files</div><div class="kpi">${keys.length - absent.length} / ${keys.length}</div>
            <div class="sub">${absent.length ? `${absent.length} missing; the views they feed show what is absent` : 'all present'}</div></div>
        </div>
        <div class="card">
          <h3>Groups</h3>
          ${groups.length ? `<div class="table-scroll" role="region" aria-label="Groups" tabindex="0"><table>
            <thead><tr><th>Question ID</th><th>Model Served</th><th>Primitive</th><th>Records</th><th>Fit</th><th></th></tr></thead>
            <tbody>${groupRows}</tbody>
          </table></div>` : '<div class="sub">No records with a served model in this workspace.</div>'}
        </div>
        <div class="card">
          <h3>Workspace files</h3>
          <div class="table-scroll" role="region" aria-label="Workspace files" tabindex="0"><table>
            <thead><tr><th>File</th><th>Status</th><th>Feeds</th><th>Written by</th></tr></thead>
            <tbody>${fileRows}</tbody>
          </table></div>
          <div class="sub">Workspace: <span class="mono">${esc(data.workspace)}</span></div>
        </div>`;
    }

    async function loadOverview(ctx = {}) {
      let data;
      try {
        data = await fetchJson("/api/overview", ctx.signal);
      } catch (err) {
        // A failed read leaves no earlier answer's steps on the page (the error card says what failed).
        if (!isStale(ctx)) document.getElementById("overview-next").innerHTML = "";
        throw err;
      }
      if (isStale(ctx)) return;
      document.getElementById("overview-container").innerHTML = renderOverview(data);
      // Above the checks, so it is the first thing a new workspace shows.
      document.getElementById("overview-next").innerHTML = nextStepsHtml(overviewAbsent(data));
    }

