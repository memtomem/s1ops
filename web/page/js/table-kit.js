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
      return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits === undefined ? 3 : digits) : uiText("N/A", "해당 없음");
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

    // A table that a chart names as its details (`allRows`, set in the spec the view registers, which
    // a sort or filter reads again) holds every row the chart draws, so it is never paged: each mark
    // keeps its row on the page.
    function pagedState(spec, st) {
      return spec.allRows ? {...st, page: 0, size: 0} : st;
    }

    // Below a table holding more rows than the smallest page: which rows are shown, the page size and
    // the two page buttons (disabled at either end). Empty for a table that fits one page.
    function tablePagerHtml(spec, n, st) {
      if (spec.allRows || n <= pageSizes()[0]) return "";
      const name = esc(tableName(spec));
      const pg = pageOf(n, st);
      const sizes = pageSizes().map(s => `<option value="${s}"${s === st.size ? " selected" : ""}>${s ? s + uiText(" rows", "행") : uiText("All rows", "모든 행")}</option>`).join("");
      return `
            <span class="tk-range sub">${uiText("Rows {0}–{1} of {2}", "전체 {2}행 중 {0}–{1}행", pg.start + 1, pg.end, n)}</span>
            <select class="tk-size" data-act="tk-size" data-table="${escAttr(spec.id)}" aria-label="${uiText("Rows per page: {0}", "페이지당 행 수 {0}", name)}">${sizes}</select>
            <button type="button" class="tool" data-act="tk-page" data-dir="prev" data-table="${escAttr(spec.id)}" aria-label="${uiText("Previous page: {0}", "이전 페이지 {0}", name)}"${pg.page === 0 ? " disabled" : ""}>${uiText("Previous", "이전")}</button>
            <button type="button" class="tool" data-act="tk-page" data-dir="next" data-table="${escAttr(spec.id)}" aria-label="${uiText("Next page: {0}", "다음 페이지 {0}", name)}"${pg.page >= pg.pages - 1 ? " disabled" : ""}>${uiText("Next", "다음")}</button>`;
    }

    // A cell as the viewer reads it (and as the filter matches it).
    function cellText(c, r) {
      const v = r[c.key];
      if (c.labels && Object.hasOwn(c.labels, v)) return uiText(String(v), c.labels[v]);
      if (c.labels && typeof v === "string" && v.includes(", ") && v.split(", ").every(k => Object.hasOwn(c.labels, k)))
        return uiText(v, v.split(", ").map(k => c.labels[k]).join(", "));
      const digits = c.digitsKey ? r[c.digitsKey] : c.digits;
      if (c.kind === "num") return fmtNum(v, digits);
      if (c.kind === "p") return pText(v, digits);
      if (c.kind === "range") return Array.isArray(v) ? "[" + fmtNum(v[0], digits) + ", " + fmtNum(v[1], digits) + "]" : uiText("N/A", "해당 없음");
      return v === null || v === undefined ? "" : String(v);
    }

    function shownColumns(spec) {
      return spec.columns.filter(c => !c.exportOnly);
    }

    function dataColumns(spec) {
      return spec.columns.filter(c => c.kind !== "button" && !c.showOnly);
    }

    // Rows any shown cell of which contains the filter text, ignoring case. Both are compared as shown, so
    // a directional control is found by the escape the cell shows as well as by the character itself.
    function filterRows(spec, rows, q) {
      const needle = shownText(String(q || "").trim()).toLowerCase();
      if (!needle) return rows.slice();
      const cols = shownColumns(spec).filter(c => c.kind !== "button");
      return rows.filter(r => cols.some(c => shownText(cellText(c, r)).toLowerCase().includes(needle)));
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
      return shown === total ? uiText("{0} rows", "{0}행", total) : uiText("{0} of {1} rows", "전체 {1}행 중 {0}행", shown, total);
    }

    function cellHtml(c, r) {
      if (c.kind === "button") {
        if (c.whenKey && !r[c.whenKey]) return "<td></td>";
        const data = Object.entries(c.data || {}).map(([attr, key]) => `data-${escAttr(attr)}="${escAttr(r[key])}"`).join(" ");
        const label = c.labelKey ? ` aria-label="${esc(c.text + ": " + r[c.labelKey])}"` : "";
        const variant = c.variant ? " " + c.variant : "";
        return `<td><button type="button" class="tool${escAttr(variant)}" data-act="${escAttr(c.act)}" ${data}${label}>${esc(c.text)}</button></td>`;
      }
      return `<td class="mono${c.kind === "text" ? "" : " num"}${c.wide ? " wide" : ""}${c.mono ? " keep-mono" : ""}">${esc(cellText(c, r))}</td>`;
    }

    // A per-card table keeps its visible caption short and includes the card in its accessible name.
    function tableName(spec) {
      return spec.context ? spec.caption + uiText(" for ", " · ") + spec.context : spec.caption;
    }

    // Group fields can contain the separator, so include the group's position in this report.
    function tableGroupContext(g, index) {
      return uiText("group ", "그룹 ") + (index + 1) + ": " + [g.question_id, g.model_served, g.primitive].join(" · ");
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
        return `<th aria-sort="${aria}"><button type="button" class="tk-sort" data-act="tk-sort" data-table="${escAttr(spec.id)}" data-col="${escAttr(c.key)}">${esc(c.name)}${mark}</button></th>`;
      }).join("");
      const body = shown.map(r => `<tr>${cols.map(c => cellHtml(c, r)).join("")}</tr>`).join("");
      const empty = `<tr><td colspan="${cols.length}" class="sub">${rows.length ? uiText("No rows match the filter.", "필터에 맞는 행이 없습니다.") : uiText("No rows.", "행이 없습니다.")}</td></tr>`;
      return `<table aria-label="${esc(tableName(spec))}"><thead><tr>${head}</tr></thead><tbody>${body || empty}</tbody></table>`;
    }

    // A table with its toolbar: title, filter box, row count and the two exports.
    function tableHtml(spec, rows, tstate) {
      const st = tableState(tstate, spec.id);
      const name = esc(tableName(spec));
      const shown = viewRows(spec, rows, st).length;
      const domId = spec.domId ? ` id="${escAttr(spec.domId)}"` : "";
      return `
        <div class="tk" data-table="${escAttr(spec.id)}"${domId}>
          <div class="tk-toolbar">
            <span class="tk-title">${esc(spec.caption)}</span>
            <input type="search" class="tk-filter" data-table="${escAttr(spec.id)}" aria-label="${uiText("Filter rows: {0}", "행 필터 {0}", name)}" placeholder="${uiText("Filter rows", "행 필터")}" value="${escAttr(st.q)}" />
            <span class="tk-count sub" aria-live="polite">${esc(tableCountText(shown, rows.length))}</span>
            <button type="button" class="tool" data-act="tk-csv" data-table="${escAttr(spec.id)}" aria-label="CSV: ${name}">CSV</button>
            <button type="button" class="tool" data-act="tk-json" data-table="${escAttr(spec.id)}" aria-label="JSON: ${name}">JSON</button>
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
      const [cls, text] = delta[0] > 0 ? ['badge-err', uiText("Fit worsened ECE", "보정 후 ECE 증가")]
        : delta[1] < 0 ? ['badge-ok', uiText("Fit improved ECE", "보정 후 ECE 감소")]
        : ['badge-info', uiText("No clear ECE change", "ECE 변화 불확실")];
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
      const out = (g.warnings || []).map(() => ({cls: "badge-warn", name: uiText("warning", "경고")}));
      const v = fitVerdict(g);
      if (!v) {
        const raw = rawFloorVerdict(g);
        out.push(raw.above ? {cls: "badge-warn", name: uiText("miscalibrated", "보정 오차 큼")} : {cls: "badge-ok", name: uiText("within floor", "잡음 범위 내")});
        return out;
      }
      if (v.inSample) out.push({cls: "badge-warn", name: uiText("not held out", "학습 표본 중복")});
      out.push({cls: v.cls, name: v.text});
      out.push(v.above ? {cls: "badge-warn", name: uiText("miscalibrated after fit", "보정 후 오차 큼")} : {cls: "badge-ok", name: uiText("within floor after fit", "보정 후 잡음 범위 내")});
      return out;
    }

    function fitVerdictHtml(g) {
      const v = fitVerdict(g);
      if (!v) return '';
      const {delta, floor, cls, text, above, inSample} = v;
      const signed = x => `${x >= 0 ? '+' : ''}${x.toFixed(3)}`;
      return `
        <div>
          ${inSample ? `<span class="badge badge-warn">${uiText("Not held out: {0} of {1} records were in the fit's sample", "표본 중복. 전체 {1}건 중 {0}건이 보정에 사용됐습니다", inSample, g.n)}</span>` : ''}
          <span class="badge ${cls}">${uiText("{0} (Δ bootstrap 95% CI [{1}, {2}])", "{0} (Δ 부트스트랩 95% 신뢰구간 [{1}, {2}])", text, signed(delta[0]), signed(delta[1]))}</span>
          <span class="badge ${above ? 'badge-warn' : 'badge-ok'}">${uiText("\n            {0}\n            / floor {1}\n          ", "\n            {0} / 잡음 기준 {1}\n          ", above ? uiText("Miscalibrated after fit ({0})", "보정 후 오차 큼 ({0})", esc(g.direction_after)) : uiText("Within Noise Floor after fit", "보정 후 잡음 범위 내"), floor.p95.toFixed(4))}</span>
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

    // New workspaces show collection progress. The file inventory stays in Overview.
    function overviewMetaText(data) {
      const names = unreadNames(data);
      const notRead = names ? uiText(" | Not read: ", " · 읽지 못함 ") + names : "";
      if (!data.temporary_demo && data.files && !data.files.fits && !data.files.policy) {
        if (!data.n_records) return uiText("No records yet · Connect a local SDK workspace in Overview", "기록이 없습니다 · 개요에서 로컬 SDK 작업 공간 연결") + notRead;
        const labeled = (data.groups || []).reduce((n, g) => n + g.labeled, 0);
        return uiText("Records: {0} | Groups: {1} | Labeled answers: {2}", "기록 {0} · 그룹 {1} · 정답이 있는 응답 {2}", data.n_records, data.n_groups, labeled) + notRead;
      }
      const missing = data.missing_files || [];
      return (data.temporary_demo ? uiText("Demo · ", "데모 · ") : "") + uiText("Records: {0} | Groups: {1}", "기록 {0} · 그룹 {1}", data.n_records, data.n_groups) +
        (missing.length ? uiText(" | Missing: {0}", " · 누락 {0}", missing.join(", ")) : "") + notRead;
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
        document.getElementById("overview-meta").textContent = `${uiText("Workspace error: ", "작업 공간 오류 ")}${err.message}`;
      }
    }

    // The workspace files (fileInfo's keys) that /api/overview names no path for.
    function overviewAbsent(data) {
      const files = data.files || {};
      return Object.keys(fileInfo()).filter(k => files[k] === null || files[k] === undefined);
    }

    // A view with nothing to show: what it reads, and not a failure. It prints no command: a view does
    // not know which of its files is missing, while the overview does (and whether it runs in Docker).
    // `title` and `why` are the page's own words, escaped here all the same.
    function emptyViewHtml(title, why) {
      return `
        <div class="card next-steps">
          <h3>${esc(title)}</h3>
          <p class="sub">${esc(why)}</p>
          <p class="sub">${uiText("These are the default file names. The Overview shows which files were found and what writes each one.", "파일 이름은 기본값입니다. 개요에서 어떤 파일을 찾았는지, 각 파일을 무엇으로 만드는지 확인하세요.")}</p>
        </div>`;
    }

    // The empty state of a view that reads labeled records (Calibration, Simulator, Slices).
    function noLabeledHtml(title) {
      return emptyViewHtml(title, uiText("This view reads the records in records.jsonl that hold both a model's answer and the known correct one (\"label\").", "이 화면은 records.jsonl에서 모델 응답과 정답(\"label\")이 모두 있는 기록을 읽습니다."));
    }

    // The overview's first card while the workspace lacks a file of the main path (records, then a
    // fit, then a policy): each missing step in that order with the command that writes its file.
    // The other files feed one view each; they are counted here and listed under Workspace files.
    // In a container the server also gives the host line that opens a shell for them.
    function nextStepsHtml(absent, display = {}) {
      const steps = {
        records: {title: uiText("Probe a model", "모델 응답 수집"), why: uiText("Every view reads the records of a model's answers.", "모든 화면에서 모델 응답 기록을 사용합니다."),
          // The image has no live client and its shell no network, so there the example is the offline mock.
          cmd: display.shell_command ? "s1 probe questions.json --states states_local.jsonl --backend mock --ledger ledger.jsonl --cap-usd 1 -o records.jsonl"
            : "s1 probe questions.json --states states_local.jsonl --backend BACKEND --model MODEL --usd-per-input-token RATE --ledger ledger.jsonl --cap-usd CAP -o records.jsonl"},
        fits: {title: uiText("Fit a calibration map", "보정 함수 학습"), why: uiText("Calibration shows the after-fit curve, and a calibrated policy needs it. CALIBRATION.jsonl holds labeled items that are not in records.jsonl.", "보정 후 곡선과 보정된 정책에 필요합니다. CALIBRATION.jsonl에는 records.jsonl에 없는, 정답이 있는 항목을 넣으세요."),
          cmd: "s1 fit CALIBRATION.jsonl -o fits.json --method temperature"},
        policy: {title: uiText("Tune a routing policy", "자동 분류 정책 조정"), why: uiText("The simulator compares against it; drift reports its escalation rate.", "시뮬레이터에서 정책을 비교하고 드리프트에서 이관율을 확인합니다."),
          cmd: "s1 policy tune records.jsonl -o policy.json --error-budget 0.10"},
      };
      const core = Object.keys(steps).filter(k => absent.includes(k));
      if (!core.length) return "";
      const optional = absent.length - core.length;
      const demo = !absent.includes("records") ? "" : display.try_command && display.demo_command
        ? `<p class="sub">${uiText("Or look at sample data first. On your computer, the first line opens a temporary sample at 127.0.0.1:28765, and the second writes one you keep into s1-demo.", "예제 데이터를 먼저 볼 수도 있습니다. 내 컴퓨터에서 첫째 명령은 127.0.0.1:28765에 임시 예제를 열고, 둘째 명령은 s1-demo 폴더에 보관할 예제를 만듭니다.")}</p>
          <code class="next-cmd">${esc(display.try_command)}</code>
          <code class="next-cmd">${esc(display.demo_command)}</code>
          <p class="sub">${uiText("The image asks no live model: collect live answers with your own code and the SDK, or run s1 probe from a source checkout.", "이미지에는 실제 모델을 호출하는 기능이 없습니다. 실제 응답은 내 코드와 SDK로 모으거나 소스 폴더에서 s1 probe로 수집하세요.")}</p>`
        : `<p class="sub">${uiText("Try ", "새 터미널에서 ")}<code>s1 web --demo</code>${uiText(" in a new terminal. To keep the sample files, run ", " 실행. 예제 파일을 보관하려면 다음을 실행하세요. ")}<code>s1 demo s1-demo</code>${uiText(" and ", " 및 ")}<code>s1 web --workspace s1-demo</code>.</p>`;
      return `
        <div class="card next-steps">
          <h3>${uiText("Next steps", "다음 단계")}</h3>
          <p class="sub">${uiText("Replace the words in capitals, run these in the workspace directory, then press Refresh.", "대문자로 쓴 부분을 내 값으로 바꾸고 작업 공간 폴더에서 실행한 다음 새로고침하세요.")}</p>
          ${display.shell_command ? `<p class="sub">${uiText("The s1 command is inside the Docker image. From the host folder mounted at /data, open a shell with", "s1 명령은 Docker 이미지 안에 있습니다. /data에 연결한 호스트 폴더에서 다음 명령으로 셸을 여세요.")}</p>
          <code class="next-cmd">${esc(display.shell_command)}</code>` : ""}
          <ol>${core.map(k => `
            <li><strong>${esc(steps[k].title)}</strong> <span class="sub">${esc(steps[k].why)}</span>
              <code class="next-cmd">${esc(steps[k].cmd)}</code></li>`).join("")}
          </ol>
          ${demo}
          ${optional ? `<p class="sub">${uiText("{0} other workspace file{1} missing; each feeds one view (see Workspace files below).", "다른 파일 {0}개 누락. 아래 작업 공간 파일에서 용도를 확인하세요.", optional, optional === 1 ? " is" : "s are")}</p>` : ""}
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
      // There, but not read: neither present nor missing, and a fit file's fits are unknown.
      const isUnread = k => !isMissing(k) && unreadFiles(data, k).length > 0;
      const nUnread = keys.filter(isUnread).length;
      const fileNote = [
        nUnread ? uiText("{0} not read", "{0}개 읽지 못함", nUnread) : "",
        absent.includes("records") ? uiText("{0} missing; the views they feed show what is absent", "{0}개 누락. 관련 화면에서 확인하세요", absent.length)
          : absent.length ? uiText("{0} optional not added; each feeds one view", "선택 파일 {0}개 없음. 파일마다 화면 하나에 쓰입니다", absent.length)
          : nUnread ? "" : uiText("all present", "모두 있음"),
      ].filter(Boolean).join(" · ");
      const groups = data.groups || [];
      const groupRows = groups.map(g => `
            <tr>
              <td class="mono">${esc(g.question_id)}</td>
              <td class="mono">${esc(g.model_served)}</td>
              <td class="mono">${esc(g.primitive)}</td>
              <td class="mono">${Number(g.n_records)}</td>
              <td>${isUnread("fits") ? `<span class="badge badge-warn">${uiText("fit file not read", "보정 파일을 읽지 못함")}</span>` : g.has_fit ? `<span class="badge badge-ok">${uiText("fitted", "보정 완료")}</span>` : `<span class="badge badge-none">${uiText("no fit", "보정 없음")}</span> <span class="sub">${uiText("run ", "실행 명령 ")}<code>s1 fit CALIBRATION.jsonl -o fits.json</code> ${uiText("(labeled items not in these records)", "(이 기록에 없는, 정답이 있는 항목)")}</span>`}</td>
              <td><button type="button" class="tool" data-act="open-group" data-qid="${escAttr(g.question_id)}" data-model="${escAttr(g.model_served)}" data-prim="${escAttr(g.primitive)}">${uiText("Open in Calibration", "신뢰도 보정에서 열기")}</button></td>
            </tr>`).join("");
      const fileRows = keys.map(k => `
            <tr>
              <td class="mono">${isMissing(k) ? info[k].file : esc(String(files[k]).split(/[\\/]/).pop())}</td>
              <td>${isMissing(k) ? (k === "records" ? `<span class="badge badge-warn">${uiText("missing", "누락")}</span>` : `<span class="badge badge-none">${uiText("missing (optional)", "없음 (선택)")}</span>`) : isUnread(k) ? `<span class="badge badge-warn">${uiText("not read", "읽지 못함")}</span>` : `<span class="badge badge-ok">${uiText("present", "있음")}</span>`}</td>
              <td class="sub">${info[k].views}</td>
              <td class="sub">${isMissing(k) ? `<code>${info[k].producer}</code>` : ''}</td>
            </tr>`).join("");
      return `
        <div class="overview-grid">
          <div class="card"><div class="sub">${uiText("Records", "기록")}</div><div class="kpi">${Number(data.n_records)}</div>
            <div class="sub">${uiText("{0} carry a calibrated distribution", "{0}건에 보정된 분포 포함", Number(data.n_calibrated_records))}</div></div>
          <div class="card"><div class="sub">${uiText("Groups (question · model · primitive)", "그룹 (질문 · 모델 · 방식)")}</div><div class="kpi">${Number(data.n_groups)}</div>
            <div class="sub">${uiText("metrics are never pooled across groups", "그룹별로 따로 계산합니다")}</div></div>
          <div class="card"><div class="sub">${uiText("Workspace files", "작업 공간 파일")}</div><div class="kpi">${keys.length - absent.length - nUnread} / ${keys.length}</div>
            <div class="sub">${fileNote}</div></div>
        </div>
        <div class="card">
          <h3>${uiText("Groups", "그룹")}</h3>
          ${groups.length ? `<div class="table-scroll" role="region" aria-label="${uiText("Groups", "그룹")}" tabindex="0"><table>
            <thead><tr><th>${uiText("Question ID", "질문 ID")}</th><th>${uiText("Model Served", "응답 모델")}</th><th>${uiText("Primitive", "예측 방식")}</th><th>${uiText("Records", "기록")}</th><th>${uiText("Fit", "보정")}</th><th></th></tr></thead>
            <tbody>${groupRows}</tbody>
          </table></div>` : `<div class="sub">${uiText("No records with a served model in this workspace.", "이 작업 공간에 응답 모델이 있는 기록이 없습니다.")}</div>`}
        </div>
        <div class="card">
          <h3>${uiText("Workspace files", "작업 공간 파일")}</h3>
          <div class="table-scroll" role="region" aria-label="${uiText("Workspace files", "작업 공간 파일")}" tabindex="0"><table>
            <thead><tr><th>${uiText("File", "파일")}</th><th>${uiText("Status", "상태")}</th><th>${uiText("Feeds", "사용 화면")}</th><th>${uiText("Written by", "생성 방법")}</th></tr></thead>
            <tbody>${fileRows}</tbody>
          </table></div>
          <div class="sub">${uiText("Workspace: ", "작업 공간 ")}<span class="mono">${esc(data.workspace)}</span></div>
        </div>`;
    }

    // Only fixed examples and the running build's package and image names go to the clipboard. Keep
    // workspace paths and record values out of these shell commands.
    function connectSdkHtml(data) {
      const {package: sdk, image} = data.display || {};
      if (!sdk || !image) return "";
      const commands = [
        [uiText("Install the Python SDK", "Python SDK 설치"), uiText("On macOS or Linux, in a new folder. Needs Python 3.11 or later (check python3 --version).", "macOS 또는 Linux의 새 폴더에서 실행하세요. Python 3.11 이상이 필요합니다(python3 --version으로 확인)."),
          `python3 -m venv .venv && . .venv/bin/activate && python -m pip install ${sdk}`],
        [uiText("Write 300 synthetic decisions", "합성 예측 300건 기록"), uiText("Use a fresh folder for the sample. Running the same batch twice keeps 300 records.", "새 폴더를 사용하세요. 같은 배치를 두 번 실행해도 300건이 유지됩니다."),
          "python - <<'PY'\nimport random\nfrom pathlib import Path\nimport s1ops as s1\n\nworkspace = Path(\"s1-data/refunds\")\nworkspace.mkdir(parents=True, exist_ok=True)\nquestion = s1.NoulQuestion(instructions=\"Does the customer ask for a refund?\")\nrng = random.Random(6)\nrows = []\nfor i in range(300):\n    confidence = round(0.5 + 0.49 * rng.random() ** 0.35, 2)  # most answers are confident\n    correct = rng.random() < confidence ** 2                # right less often than it claims\n    says_yes = rng.random() < 0.5\n    rows.append(s1.build_record(\n        dataset=\"refunds\", item_id=f\"ticket-{i}\", question_id=s1.question_id(question),\n        primitive=\"noul\", model_requested=\"refund-v1\", model_served=\"refund-v1\",\n        answer={\"p\": confidence if says_yes else round(1 - confidence, 2)},\n        label=says_yes == correct, latency_ms=60 + i,\n    ))\nprint(s1.sync_records(workspace / \"records.jsonl\", rows))\nPY"],
        [uiText("Start a separate read-only workspace", "읽기 전용 작업 공간 따로 열기"), uiText("Keep this terminal open. Open 127.0.0.1:8775 in your browser and check for 300 records and 75.3% raw accuracy. Calibration marks the sample over-confident.", "터미널을 열어 두고 브라우저에서 127.0.0.1:8775를 여세요. 기록 300건과 보정 전 정확도 75.3%를 확인하세요. 신뢰도 보정 화면에 보정 오차 큼으로 표시됩니다."),
          `docker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8775:8765 -v "$PWD/s1-data/refunds:/data:ro" ${image} s1 web --workspace /data --host 0.0.0.0 --port 8765`],
        [uiText("Optional · Live monitor", "선택 · 실시간 모니터"),
          uiText("In another terminal, start a dedicated writable live monitor. Open 127.0.0.1:8776 as s1ops with the password from the printed file. Choose Connect data to import records.jsonl or use the SDK. Select a dataset for Analysis & logs. On Docker Desktop, never import while the SDK is writing: writing from both sides at once can damage the database.",
            "다른 터미널에서 쓰기 가능한 전용 실시간 모니터를 시작하세요. 127.0.0.1:8776에서 s1ops와 출력된 파일의 비밀번호로 로그인하세요. 데이터 연결에서 records.jsonl을 가져오거나 SDK를 사용한 후 데이터셋을 선택해 분석 및 로그를 여세요. Docker Desktop에서는 SDK가 기록하는 동안 가져오지 마세요. 양쪽에서 동시에 쓰면 데이터베이스가 손상될 수 있습니다."),
          `(\nset -eu\nstore="$HOME/s1ops-local/monitor"\nmkdir -p -m 700 "$store"\nkeys=$(mktemp -d)\ntrap 'rm -f "$keys/password"; rmdir "$keys"' EXIT\n(umask 077 && openssl rand -hex 32 > "$keys/password")\necho "Password file: $keys/password"\ndocker run --rm --user "$(id -u):$(id -g)" -p 127.0.0.1:8776:8765 -v "$store:/data" -v "$keys/password:/run/key:ro" ${image} s1 web --monitor --workspace /data --host 0.0.0.0 --bridge-key-file /run/key\n)`],
      ];
      return `<details class="sdk-guide"><summary>${uiText("Connect a local SDK workspace", "로컬 SDK 작업 공간 연결")}</summary>
        <ol>${commands.map(([title, hint, cmd]) => `<li><strong>${title}</strong>
          <span class="sub">${hint}</span>
          <code class="next-cmd">${esc(cmd)}</code>
          <button type="button" class="tool" data-act="copy-sdk" aria-label="${uiText("Copy command for {0}", "{0} 명령 복사", title)}">${uiText("Copy command", "명령 복사")}</button>
          <span role="status" class="sub"></span></li>`).join("")}</ol>
        <p class="sub">${uiText("For your app, use a separate directory and stable, opaque item IDs. Replay a row with its label when known. Press Refresh in that workspace after each batch. Sharing stays off by default.", "실제 앱은 별도 폴더와 고정된 익명 ID를 사용하세요. 정답을 알게 되면 해당 행에 정답을 넣어 다시 전송하세요. 배치마다 새로고침하세요. 공유는 기본적으로 꺼져 있습니다.")}</p></details>`;
    }

    async function copySdkCommand(button) {
      const code = button.previousElementSibling;
      const status = button.nextElementSibling;
      try {
        await navigator.clipboard.writeText(code.textContent);
        status.textContent = uiText("Copied", "복사 완료");
      } catch {
        const selection = window.getSelection();
        selection.selectAllChildren(code);
        status.textContent = uiText("Command selected. Press Ctrl+C or ⌘C.", "명령을 선택했습니다. Ctrl+C 또는 ⌘C를 누르세요.");
      }
    }

    function recordHealthHtml(data) {
      const groups = data.groups || [];
      const answered = groups.reduce((n, g) => n + g.n_records, 0);
      const labeled = groups.reduce((n, g) => n + g.labeled, 0);
      const failed = data.n_records - answered;
      const guidance = !answered ? uiText("Check failed calls before fitting a model.", "보정 전에 실패한 호출을 확인하세요.")
        : !labeled ? uiText("Add known labels to unlock Calibration. Replay the same SDK decisions with label set, then press Refresh.", "신뢰도 보정에 필요한 정답을 추가하세요. SDK에서 같은 예측에 label을 설정해 다시 전송한 후 새로고침하세요.")
        : uiText("Open a labeled group in Calibration to compare confidence with accuracy. No fit is required.", "정답이 있는 그룹을 열어 신뢰도와 정확도를 비교하세요. 보정 함수가 없어도 됩니다.");
      return `<div class="card next-steps" id="record-health">
        <h3>${uiText("Decision quality", "예측 품질")}</h3>
        <p>${uiText("{0} answered · {1} failed · {2} awaiting labels", "응답 {0}건 · 실패 {1}건 · 정답 대기 {2}건", answered, failed, answered - labeled)}</p>
        <p class="sub">${guidance}</p>
        ${groups.length ? `<div class="table-scroll" role="region" aria-label="${uiText("Decision quality by group", "그룹별 예측 품질")}" tabindex="0">
          <table><thead><tr><th>${uiText("Model / question", "모델 / 질문")}</th><th>${uiText("Labeled", "정답 있음")}</th><th>${uiText("Raw accuracy", "보정 전 정확도")}</th><th>${uiText("Latency p95", "지연 시간 p95")}</th><th>${uiText("Analysis", "분석")}</th></tr></thead>
          <tbody>${groups.map(g => `<tr>
            <td>${esc(g.model_served)} · ${esc(g.primitive)}<br><span class="sub mono">${esc(g.question_id)}</span></td>
            <td>${g.labeled} / ${g.n_records}</td>
            <td>${g.labeled ? fmtRate(g.correct / g.labeled) : uiText("N/A", "해당 없음")}</td>
            <td>${fmtMs(g.p95_ms)} <span class="sub">${uiText("({0} measured)", "({0}건 측정)", g.measured)}</span></td>
            <td>${g.labeled ? `<button type="button" class="tool" data-act="open-group" data-qid="${escAttr(g.question_id)}" data-model="${escAttr(g.model_served)}" data-prim="${escAttr(g.primitive)}">${uiText("Calibration", "신뢰도 보정")}</button>` : uiText("Needs labels", "정답 필요")}</td>
          </tr>`).join("")}</tbody></table></div>
          <p class="sub">${uiText("Raw accuracy uses the highest probability among labeled answers. Latency uses the nearest rank among measured answers.", "보정 전 정확도는 정답이 있는 응답에서 확률이 가장 높은 예측으로 계산합니다. 지연 시간은 측정값의 최근접 순위를 사용합니다.")}</p>` : ""}
      </div>`;
    }

    function overviewGuide(data) {
      if (data.temporary_demo) return demoStepsHtml(data);
      const steps = nextStepsHtml(overviewAbsent(data), data.display);
      const noRecords = !data.files || !data.files.records
        ? `<p>${uiText("No records.jsonl in {0}. Check that this is the folder that holds your records. Under Docker, check the host folder in -v.", "{0}에 records.jsonl이 없습니다. 기록을 저장한 폴더를 열었는지 확인하세요. Docker라면 -v의 호스트 폴더를 확인하세요.", `<code>${esc(data.workspace || "")}</code>`)}</p>`
        : "";
      if (!data.n_records) return `<div class="card next-steps"><h3>${uiText("Start with local decisions", "로컬 예측으로 시작하기")}</h3>
        ${noRecords}<p class="sub">${uiText("Collect predictions without a model call or API key, then open the sample in its own workspace.", "모델 호출이나 API 키 없이 예측을 수집하고 별도 작업 공간에서 예제를 여세요.")}</p>
        ${connectSdkHtml(data)}</div>` + steps;
      if (data.files && data.files.fits && data.files.policy) return steps;
      return recordHealthHtml(data) + firstLookHtml(data) + `<div class="card next-steps">${connectSdkHtml(data)}
        <details><summary>${uiText("Advanced CLI steps", "고급 CLI 사용법")}</summary>${steps}</details></div>`;
    }

    // The two views a workspace with labeled records and no fit or policy yet can already use, said
    // first: the status table and the file list below name seven more views and eight more files,
    // none of which a first analysis needs. Static text only.
    function firstLookHtml(data) {
      if (!(data.groups || []).some(g => g.labeled)) return "";
      const steps = [
        ["calib", uiText("Calibration", "신뢰도 보정"), uiText("Does the model's confidence match how often it is right? ECE is the average gap between the two, so lower is better.", "모델의 신뢰도가 실제로 맞힌 비율과 맞는지 봅니다. ECE는 둘의 평균 차이라서 낮을수록 좋습니다.")],
        ["policy", uiText("Simulator", "자동 분류 시뮬레이터"), uiText("Choose the confidence range to send to System 2 and watch wrong answers, escalations and cost change.", "System 2로 넘길 신뢰도 범위를 고르고 오류, 이관 건수와 비용이 어떻게 바뀌는지 봅니다.")],
      ];
      return `<div class="card next-steps first-look">
        <h3>${uiText("Start with these two views", "처음이라면 이 두 화면부터")}</h3>
        <p class="sub">${uiText("Labeled records are all they need. Every other view, check and file below is optional.", "정답이 있는 기록만 있으면 됩니다. 아래의 다른 화면, 검사와 파일은 모두 선택 사항입니다.")}</p>
        <ol>${steps.map(([view, title, hint]) => `
          <li><button type="button" class="tool" data-act="ov-open" data-from="demo" data-view="${view}">${title}</button>
            <span class="sub">${hint}</span></li>`).join("")}</ol>
      </div>`;
    }

    function demoStepsHtml(data) {
      const keep = (data.display || {}).demo_command;
      const steps = [
        ["calib", uiText("Calibration", "신뢰도 보정"), uiText("Compare reported confidence with measured accuracy.", "모델의 신뢰도와 실제 정확도를 비교하세요.")],
        ["policy", uiText("Simulator", "자동 분류 시뮬레이터"), uiText("Move the thresholds to compare errors, escalations and cost.", "기준을 조정해 오류, 이관 건수와 비용을 비교하세요.")],
        ["drift", uiText("Drift", "드리프트"), uiText("Check what changed in the synthetic canary sample.", "합성 카나리 데이터에서 달라진 점을 확인하세요.")],
        ["review", uiText("Blind review", "블라인드 검토"), uiText("Try a twelve-item review. Answers reset when you reload this page.", "12개 항목을 검토해 보세요. 새로고침하면 답변은 초기화됩니다.")],
      ];
      return `<div class="card next-steps">
        <h3>${uiText("Explore the sample workspace", "예제 작업 공간 둘러보기")}</h3>
        <p class="sub">${uiText("Synthetic data only. Stop the server with Ctrl+C to remove this temporary workspace.", "합성 데이터만 사용합니다. Ctrl+C로 서버를 종료하면 임시 작업 공간이 삭제됩니다.")}</p>
        <ol>${steps.map(([view, title, hint]) => `
          <li><button type="button" class="tool" data-act="ov-open" data-from="demo" data-view="${view}">${title}</button>
            <span class="sub">${hint}</span></li>`).join("")}</ol>
        ${keep ? `<p class="sub">${uiText("Keep a sample workspace: in a terminal on your computer, this writes s1-demo into the current folder.", "예제 작업 공간을 보관하려면 내 컴퓨터의 터미널에서 실행하세요. 현재 폴더에 s1-demo가 생깁니다.")}</p>
        <code class="next-cmd">${esc(keep)}</code>` : `<p class="sub">${uiText("Keep a sample workspace with ", "예제 작업 공간 보관 명령 ")}<code>s1 demo s1-demo</code>.</p>`}
        ${connectSdkHtml(data)}
      </div>`;
    }

    // The overview's cards for files it could not read: a fit file's fits are unknown here, while
    // any other file is only inspected, for the views it feeds.
    function overviewUnreadHtml(data) {
      return unreadFiles(data).map(x => unreadFilesHtml([x], x.role === "fits"
        ? uiText("Which groups have a fit is unknown.", "어느 그룹에 보정 함수가 있는지 알 수 없습니다.")
        : uiText("The rest of the workspace is shown.", "나머지 작업 공간은 그대로 표시합니다."))).join("");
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
      document.getElementById("overview-next").innerHTML = overviewUnreadHtml(data) + overviewGuide(data);
      return unreadOutcome(data, uiText("Overview", "개요"));
    }

