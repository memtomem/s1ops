    // --- blind sheet review ------------------------------------------------------------------------
    // Answering the review sheet `s1 web --sheet` serves (/api/sheet), one item at a time; the answers
    // stay in this browser until the completed sheet is downloaded for `s1 labelaudit estimate`.
    // Nothing here requests the key, the labels or the predictions, so the review stays blind.

    // The item to show: `n` when the sheet has it, else the first.
    function reviewItem(sheet, n) {
      const count = sheet && Array.isArray(sheet.items) ? sheet.items.length : 0;
      return Number.isInteger(n) && n >= 1 && n <= count ? n : 1;
    }

    // Item `n`'s answer: the reviewer's in this page (null when cleared), else the sheet's own. The
    // one rule for what is shown, counted, searched and downloaded.
    function reviewAnswer(sheet, answers, n) {
      const key = String(n);
      if (answers && Object.prototype.hasOwnProperty.call(answers, key)) return answers[key];
      const item = sheet.items[n - 1];
      return item && typeof item.answer === "string" ? item.answer : null;
    }

    function reviewDraftKey(sheet) {
      return "s1ops:v1:sheet:" + sheet.sheet_sha256;
    }

    // A stored draft, kept only where it can be an answer of this sheet: a key that is exactly an
    // item's number, and a value that is null or one of the options.
    function reviewDraft(sheet, raw) {
      let doc;
      try {
        doc = JSON.parse(raw);
      } catch (e) {
        return {};
      }
      const out = {};
      if (!doc || typeof doc !== "object" || Array.isArray(doc)) return out;
      Object.keys(doc).forEach(k => {
        const n = Number(k);
        if (String(n) !== k || !Number.isInteger(n) || n < 1 || n > sheet.items.length) return;
        const v = doc[k];
        if (v === null || (typeof v === "string" && sheet.options.includes(v))) out[k] = v;
      });
      return out;
    }

    // Practice answers live only in this page, including across view changes.
    let demoAnswers = null;

    // The draft of this sheet's bytes; storage may be unavailable, or hold anything.
    function readReviewDraft(sheet) {
      if (sheet.temporary_demo || sheet.memory_only) {
        return demoAnswers && demoAnswers.hash === sheet.sheet_sha256 ? demoAnswers.answers : {};
      }
      let raw = null;
      try {
        raw = localStorage.getItem(reviewDraftKey(sheet));
      } catch (e) {
        return {};
      }
      return raw === null ? {} : reviewDraft(sheet, raw);
    }

    // Stored is only what differs from the file (a restored entry equal to it is dropped too), and an
    // empty draft removes its key.
    function writeReviewDraft(sheet, answers) {
      if (sheet.temporary_demo || sheet.memory_only) {
        demoAnswers = {hash: sheet.sheet_sha256, answers};
        return;
      }
      const kept = {};
      Object.keys(answers).forEach(k => {
        const own = sheet.items[Number(k) - 1] && typeof sheet.items[Number(k) - 1].answer === "string" ? sheet.items[Number(k) - 1].answer : null;
        if (answers[k] !== own) kept[k] = answers[k];
      });
      try {
        if (Object.keys(kept).length) localStorage.setItem(reviewDraftKey(sheet), JSON.stringify(kept));
        else localStorage.removeItem(reviewDraftKey(sheet));
      } catch (e) {
        // A per-browser convenience: the answers on screen still download.
      }
    }

    // The answers with item `n` set to `value` (null clears it); an answer equal to the sheet's own is
    // not kept, so a draft holds only what differs from the file.
    function reviewWithAnswer(sheet, answers, n, value) {
      const out = {...answers};
      const own = sheet.items[n - 1] && typeof sheet.items[n - 1].answer === "string" ? sheet.items[n - 1].answer : null;
      if (value === own) delete out[String(n)];
      else out[String(n)] = value;
      return out;
    }

    function reviewAnsweredCount(sheet, answers) {
      return sheet.items.filter((it, i) => reviewAnswer(sheet, answers, i + 1) !== null).length;
    }

    // The next unanswered item after `n`, wrapping around; null when no other item is unanswered.
    function reviewNextUnanswered(sheet, answers, n) {
      const count = sheet.items.length;
      for (let step = 1; step < count; step++) {
        const k = ((n - 1 + step) % count) + 1;
        if (reviewAnswer(sheet, answers, k) === null) return k;
      }
      return null;
    }

    // The completed sheet: the served pieces joined with the answers (`SheetForm.fill`).
    function fillSheet(sheet, answers) {
      const out = [sheet.pieces[0]];
      for (let n = 1; n < sheet.pieces.length; n++) {
        const a = reviewAnswer(sheet, answers, n);
        out.push(a === null ? "" : a, sheet.pieces[n]);
      }
      return out.join("");
    }

    function reviewEmptyHtml() {
      return `<div class="card state-card"><strong>No review sheet is served.</strong> Start the workbench with
        <code>s1 web --sheet PATH</code>, giving a sheet written by <code>s1 labelaudit sheet</code>, to answer it here.
        <span class="only-project">A workbench opened from a project registry (<code>s1 web --db</code>) serves no review sheet:
        use <code>s1 web --workspace DIR --sheet PATH</code>.</span></div>`;
    }

    function renderReview(sheet, answers, item) {
      if (!sheet) return reviewEmptyHtml();
      const count = sheet.items.length;
      const n = reviewItem(sheet, item);
      const it = sheet.items[n - 1];
      const answer = reviewAnswer(sheet, answers, n);
      const done = reviewAnsweredCount(sheet, answers);
      const next = reviewNextUnanswered(sheet, answers, n);
      const strip = sheet.items.map((x, i) => {
        const k = i + 1;
        const on = reviewAnswer(sheet, answers, k) !== null;
        return `<button type="button" class="tool${on ? " is-answered" : ""}" data-act="review-goto" data-n="${k}"${k === n ? ' aria-current="true"' : ""}>${k}<span class="sr-only">${on ? ", answered" : ", not answered"}</span><span aria-hidden="true">${on ? " ✓" : ""}</span></button>`;
      }).join("");
      // A radio names its option by position: an option's text in an attribute would be parsed again
      // (a NUL becomes U+FFFD), and the answer would no longer be one of the options.
      const options = sheet.options.map((opt, i) =>
        `<input type="radio" name="review-answer" id="review-opt-${i}" data-act="review-answer" data-i="${i}" value="${i}"${answer === opt ? " checked" : ""}>` +
        `<label for="review-opt-${i}">${i < 9 ? `<kbd>${i + 1}</kbd> ` : ""}${esc(opt)}</label>`
      ).join("");
      // A newline right after <pre> is dropped by the HTML parser: one is given, so a state's own first
      // blank line is shown.
      const header = sheet.header ? `<pre class="review-state">\n${esc(sheet.header)}</pre>` : "";
      const unanswered = count - done;
      const downloadNote = [
        unanswered ? `${unanswered} of ${count} items are not answered yet: <code>s1 labelaudit estimate</code> needs every item answered.` : "Every item is answered.",
        sheet.question_id === null ? "This sheet does not name its question (s1ops 0.6.0): <code>s1 labelaudit estimate</code> scores it, <code>s1 labelaudit patch</code> needs a sheet from 0.7.0 or later." : "",
        sheet.memory_only
          ? "Bridge session. Download answers before closing or reloading this tab. Drafts stay in memory only."
          : sheet.temporary_demo
          ? "Practice answers reset on page reload. Download a copy to keep them."
          : "When browser storage is available, answers stay on this device even after download. Editing the sheet file starts a new draft.",
      ].filter(Boolean).join(" ");
      return `<div class="card">
        <h3>Blind label review: ${esc(sheet.file_name)}</h3>
        ${header}
        <progress class="review-progress" aria-label="Review progress" value="${done}" max="${count}"></progress>
        <div class="sub" aria-live="polite">${done} of ${count} answered</div>
        <div class="review-strip" role="group" aria-label="Items">${strip}</div>
      </div>
      <div class="card">
        <h3 id="review-item-heading" tabindex="-1">Item ${n} of ${count}</h3>
        <pre class="review-state">\n${esc(it.state)}</pre>
        <fieldset class="review-options"><legend>Answer for item ${n}</legend>${options}</fieldset>
        <div class="sub">${answer === null ? "Not answered yet" : `Your answer: <strong>${esc(answer)}</strong>`}</div>
        <div class="review-actions">
          <button type="button" class="tool" data-act="review-prev"${n === 1 ? " disabled" : ""}>Previous</button>
          <button type="button" class="tool" data-act="review-next"${n === count ? " disabled" : ""}>Next</button>
          <button type="button" class="tool" data-act="review-next-unanswered"${next === null ? " disabled" : ""}>Next unanswered</button>
          <button type="button" class="tool" data-act="review-clear"${answer === null ? " disabled" : ""}>Clear</button>
        </div>
        <div class="sub">Keys: <kbd>j</kbd> next, <kbd>k</kbd> previous, <kbd>1</kbd>–<kbd>9</kbd> answer, <kbd>u</kbd> clear, <kbd>n</kbd> next unanswered.</div>
      </div>
      <div class="card">
        <button type="button" class="tool primary" data-act="review-download">Download the sheet</button>
        <div class="sub">${downloadNote}</div>
      </div>`;
    }

    async function loadReview(ctx = {}) {
      const d = await fetchJson("/api/sheet", ctx.signal);
      if (isStale(ctx)) return;
      const el = document.getElementById("review-container");
      if (!d || !d.sheet) {
        el.innerHTML = reviewEmptyHtml();
        return;
      }
      const answers = readReviewDraft(d.sheet);
      const asked = ctx.item ? ctx.item() : 1;
      const item = reviewItem(d.sheet, asked);
      el.innerHTML = renderReview(d.sheet, answers, item);
      if (ctx.keep) ctx.keep({sheet: d.sheet, answers});
      if (ctx.setItem && asked !== item) ctx.setItem(item);
    }

    // What a key does in the review, or null: j / k move, n finds the next unanswered item, u clears,
    // and a digit answers with that option (one past the options is not a key here).
    function reviewKeyAction(key, sheet) {
      const moves = {j: "next", k: "prev", n: "next-unanswered", u: "clear"};
      if (Object.prototype.hasOwnProperty.call(moves, key)) return {act: moves[key], value: undefined};
      if (/^[1-9]$/.test(key) && Number(key) <= sheet.options.length) return {act: "answer", value: sheet.options[Number(key) - 1]};
      return null;
    }

    function reviewKey(ev) {
      const kept = viewData.review;
      if (STATE.view !== "review" || !kept || !kept.sheet) return;
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const target = ev.target || {};
      const tag = String(target.tagName || "").toLowerCase();
      const onRadio = tag === "input" && target.type === "radio";
      if (tag === "textarea" || tag === "select" || (tag === "input" && !onRadio) || target.isContentEditable) return;
      const action = reviewKeyAction(ev.key, kept.sheet);
      if (!action) return;
      ev.preventDefault();
      reviewAct(action.act, action.value, {radio: onRadio});
    }

    // One review action on the shown item. Moving rewrites the hash (one render); answering and
    // clearing change the kept answers, store the draft and re-render. Then the focus goes back.
    function reviewAct(act, value, focus) {
      const kept = viewData.review;
      if (!kept || !kept.sheet) return;
      const sheet = kept.sheet;
      const n = reviewItem(sheet, STATE.item);
      const count = sheet.items.length;
      let target = null;
      if (act === "prev" && n > 1) target = n - 1;
      if (act === "next" && n < count) target = n + 1;
      if (act === "next-unanswered") target = reviewNextUnanswered(sheet, kept.answers, n);
      if (act === "goto" && /^[1-9][0-9]*$/.test(String(value)) && Number(value) <= count) target = Number(value);
      if (target !== null) {
        commit({...STATE, item: target}, "replace");
      } else if (act === "clear" || (act === "answer" && sheet.options.includes(value))) {
        kept.answers = reviewWithAnswer(sheet, kept.answers, n, act === "clear" ? null : value);
        writeReviewDraft(sheet, kept.answers);
        rerenderView("review");
      } else {
        return;
      }
      reviewFocus(focus || {});
    }

    // After a re-render: the control that was used, when it is still there and enabled; else the
    // checked option (for a control, or a key pressed on an option); else the item's heading.
    function reviewFocus(hint) {
      const box = document.getElementById("review-container");
      if (!box || !box.querySelectorAll) return;
      const same = hint.act
        ? Array.from(box.querySelectorAll("[data-act]")).find(el =>
          el.dataset.act === hint.act && (hint.n === undefined || el.dataset.n === hint.n) &&
          (hint.i === undefined || el.dataset.i === hint.i) && !el.disabled)
        : null;
      const checked = hint.act || hint.radio ? box.querySelector('input[name="review-answer"]:checked') : null;
      const el = same || checked || document.getElementById("review-item-heading");
      if (el && el.focus) el.focus({preventScroll: true});
    }

    // The kept sheet's option at position `i` (a radio's data-i), or undefined.
    function reviewOption(i) {
      const kept = viewData.review;
      if (!kept || !kept.sheet || !/^[0-9]+$/.test(String(i))) return undefined;
      return kept.sheet.options[Number(i)];
    }

    function reviewDownload() {
      const kept = viewData.review;
      if (!kept || !kept.sheet) return;
      downloadText(kept.sheet.file_name || "review_sheet.md", fillSheet(kept.sheet, kept.answers), "text/markdown;charset=utf-8");
    }

