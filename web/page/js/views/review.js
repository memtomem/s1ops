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
      return `<div class="card state-card"><strong>${uiText("No review sheet is served.", "검토 시트가 없습니다.")}</strong>${uiText(" Start the workbench with\n        ", " 다음 명령으로 Workbench를 시작하세요.\n        ")}<code>s1 web --sheet PATH</code>${uiText(", giving a sheet written by ", ". 시트 생성 명령 ")}<code>s1 labelaudit sheet</code>${uiText(", to answer it here.\n        ", ". 생성한 시트를 지정하세요.\n        ")}<span class="only-project">${uiText("A workbench opened from a project registry (", "프로젝트 목록 (")}<code>s1 web --db</code>${uiText(") serves no review sheet:\n        use ", ")에서는 검토 시트를 열 수 없습니다. 다음 명령을 사용하세요. ")}<code>s1 web --workspace DIR --sheet PATH</code>.</span></div>`;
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
        return `<button type="button" class="tool${on ? " is-answered" : ""}" data-act="review-goto" data-n="${k}"${k === n ? ' aria-current="true"' : ""}>${k}<span class="sr-only">${on ? uiText(", answered", ", 답변 완료") : uiText(", not answered", ", 미답변")}</span><span aria-hidden="true">${on ? " ✓" : ""}</span></button>`;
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
        unanswered ? `${uiText("{0} of {1} items are not answered yet: ", "전체 {1}개 중 {0}개 미답변. ", unanswered, count)}<code>s1 labelaudit estimate</code>${uiText(" needs every item answered.", " 실행 전 모두 답변하세요.")}` : uiText("Every item is answered.", "모든 항목에 답변했습니다."),
        sheet.question_id === null ? `${uiText("This sheet does not name its question (s1ops 0.6.0): ", "이 시트에는 질문이 없습니다 (s1ops 0.6.0). ")}<code>s1 labelaudit estimate --allow-unverified-sheet</code>${uiText(" scores it, ", " 로 채점할 수 있습니다. ")}<code>s1 labelaudit patch</code>${uiText(" needs a sheet from 0.7.0 or later.", " 에는 0.7.0 이상 시트가 필요합니다.")}` : "",
        sheet.memory_only
          ? uiText("Bridge session. Download answers before closing or reloading this tab. Drafts stay in memory only.", "브리지 세션입니다. 임시 답변은 메모리에만 있습니다. 탭을 닫거나 새로고침하기 전에 다운로드하세요.")
          : sheet.temporary_demo
          ? uiText("Practice answers reset on page reload. Download a copy to keep them.", "연습 답변은 새로고침하면 초기화됩니다. 보관하려면 다운로드하세요.")
          : uiText("When browser storage is available, answers stay on this device even after download. Editing the sheet file starts a new draft.", "브라우저 저장소를 사용할 수 있으면 다운로드 후에도 기기에 답변이 남습니다. 시트 파일을 수정하면 새 초안이 시작됩니다."),
      ].filter(Boolean).join(" ");
      return `<div class="card">
        <h3>${uiText("Blind label review: {0}", "블라인드 정답 검토 {0}", esc(sheet.file_name))}</h3>
        ${header}
        <progress class="review-progress" aria-label="${uiText("Review progress", "검토 진행률")}" value="${done}" max="${count}"></progress>
        <div class="sub" aria-live="polite">${uiText("{0} of {1} answered", "전체 {1}개 중 {0}개 답변", done, count)}</div>
        <div class="review-strip" role="group" aria-label="${uiText("Items", "항목")}">${strip}</div>
      </div>
      <div class="card">
        <h3 id="review-item-heading" tabindex="-1">${uiText("Item {0} of {1}", "전체 {1}개 중 {0}번째 항목", n, count)}</h3>
        <pre class="review-state">\n${esc(it.state)}</pre>
        <fieldset class="review-options"><legend>${uiText("Answer for item {0}", "{0}번 항목의 답변", n)}</legend>${options}</fieldset>
        <div class="sub">${answer === null ? uiText("Not answered yet", "미답변") : `${uiText("Your answer: ", "내 답변 ")}<strong>${esc(answer)}</strong>`}</div>
        <div class="review-actions">
          <button type="button" class="tool" data-act="review-prev"${n === 1 ? " disabled" : ""}>${uiText("Previous", "이전")}</button>
          <button type="button" class="tool" data-act="review-next"${n === count ? " disabled" : ""}>${uiText("Next", "다음")}</button>
          <button type="button" class="tool" data-act="review-next-unanswered"${next === null ? " disabled" : ""}>${uiText("Next unanswered", "다음 미답변")}</button>
          <button type="button" class="tool" data-act="review-clear"${answer === null ? " disabled" : ""}>${uiText("Clear", "지우기")}</button>
        </div>
        <div class="sub">${uiText("Keys: ", "단축키 ")}<kbd>j</kbd>${uiText(" next, ", " 다음, ")}<kbd>k</kbd>${uiText(" previous, ", " 이전, ")}<kbd>1</kbd>–<kbd>9</kbd>${uiText(" answer, ", " 답변, ")}<kbd>u</kbd>${uiText(" clear, ", " 지우기, ")}<kbd>n</kbd>${uiText(" next unanswered.", " 다음 미답변.")}</div>
      </div>
      <div class="card">
        <button type="button" class="tool primary" data-act="review-download">${uiText("Download the sheet", "시트 다운로드")}</button>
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

