    function workspaceSharing() {
      const get = name => document.getElementById("sharing-" + name);
      const dialog = get("dialog"), cadence = get("frequency"), consent = get("consent");
      const days = get("days"), review = get("review"), note = get("notice");
      const duration = n => n === 1 ? uiText("1 day", "1일") : n + uiText(" days", "일");
      const when = n => n ? new Date(n * 1000).toLocaleString(uiText("en-US", "ko-KR")) : "—";
      const labels = () => ({0:uiText("Once", "한 번"), 3600:uiText("Hourly", "매시간"), 86400:uiText("Daily", "매일"), 604800:uiText("Weekly", "매주")});
      let approved = "", current = null, busy = false, seq = 0;
      let statusFailed = false;
      function showStatusFailure() {
        get("summary").textContent = uiText("Unable to check local status. Refresh to retry.", "로컬 상태를 확인하지 못했습니다. 새로고침하세요.");
      }
      const live = () => ["active", "pending", "stopping", "expired"].includes(current?.mode);
      function paint(data) {
        current = data;
        statusFailed = false;
        renderStatus(data);
      }
      function renderStatus(data) {
        const stopped = data.mode === "stopping";
        const scheduled = data.mode === "active" && data.cadence;
        const text = {active: scheduled ? labels()[data.cadence] : uiText("Sent once", "1회 전송 완료"), pending:uiText("Unconfirmed", "미확인"),
          stopping:uiText("Stopped locally", "로컬 중지"), expired:uiText("Expired", "만료"), stopped:uiText("Inactive", "비활성")};
        get("badge").textContent = text[data.mode] || uiText("Local only", "로컬 전용");
        const line = {active: scheduled && data.due && data.due < data.expires ? uiText("Next report ", "다음 보고서 ") + when(data.due) : uiText("No more reports scheduled.", "예정된 보고서가 없습니다."),
          pending:uiText("Check the receipt or withdraw before trying again.", "다시 시도하기 전에 수신 여부를 확인하거나 철회하세요."), stopping:uiText("Remote removal unconfirmed. Retry withdrawal.", "원격 삭제 미확인. 철회를 다시 시도하세요."),
          expired:uiText("Approval expired. No more reports will be sent.", "동의가 만료되어 더 이상 전송하지 않습니다."), stopped:uiText("No active sharing for this workspace. Preview again to start a new approval.", "공유 중이 아닙니다. 새로 동의하려면 다시 미리 보세요.")};
        if (statusFailed) showStatusFailure();
        else get("summary").textContent = data.issue || line[data.mode] || uiText("No reports are sent without your approval.", "동의 없이 보고서를 전송하지 않습니다.");
        get("to").textContent = data.destination;
        get("source").textContent = uiText("Source · ", "출처 · ") + data.source;
        get("live").hidden = !live();
        get("options").hidden = live();
        get("approve").hidden = live();
        get("revoke").hidden = !live();
        get("revoke").textContent = stopped ? uiText("Retry withdrawal", "철회 다시 시도") : uiText("Revoke and remove reports", "동의 철회 및 보고서 삭제");
        get("reload").textContent = live() ? uiText("Check status", "상태 확인") : uiText("Preview again", "다시 미리 보기");
        get("reload").hidden = stopped;
        get("live").replaceChildren();
        for (const value of [get("badge").textContent, get("summary").textContent,
          data.revision ? uiText("Notice v2 · Project policy ", "안내문 v2 · 프로젝트 정책 ") + data.revision + uiText(" · Up to ", " · 최대 ") + duration(data.days) : "",
          data.received ? uiText("Last sent ", "마지막 전송 ") + when(data.received) : "", data.expires ? uiText("Access ends ", "접근 종료 ") + when(data.expires) : ""]) {
          if (value) get("live").appendChild(document.createElement("div")).textContent = value;
        }
      }
      async function call(action, args = {}) {
        const response = await writeJson("POST", "/api/sharing", {action, ...args});
        return response.json();
      }
      function resetPreview() {
        approved = "";
        consent.checked = false;
        get("approve").disabled = consent.disabled = true;
        get("metrics").replaceChildren();
        get("accept").hidden = note.hidden = true;
        note.replaceChildren();
        review.hidden = false;
      }
      async function run(action) {
        if (busy) return;
        const frequency = Number(cadence.value), proof = approved, period = Number(days.value);
        if (action === "approve" && !(consent.checked && proof)) return;
        const request = ++seq;
        busy = true;
        resetPreview();
        get("feedback").className = "";
        get("feedback").textContent = action === "preview" ? uiText("Calculating locally…", "로컬 계산 중…") : uiText("Working…", "처리 중…");
        days.disabled = review.disabled = cadence.disabled = get("reload").disabled = get("revoke").disabled = true;
        const recurring = frequency !== 0;
        get("approve").textContent = recurring ? uiText("Start sharing", "공유 시작") : uiText("Send once", "한 번 전송");
        get("terms").textContent = (recurring ? uiText("Send now and repeat while the Workbench runs. Keep up to 30 snapshots.", "지금 전송한 후 Workbench 실행 중에 반복합니다. 최대 30개 스냅샷을 보관합니다.") : uiText("Send once.", "한 번 전송합니다.")) +
          uiText(" Replaces your prior dashboard reports. Timed and labeled totals below 20 appear as zero.", " 이전 대시보드 보고서를 대체합니다. 시간 측정 또는 정답 집계가 각각 20건 미만이면 0으로 표시합니다.");
        get("confirm").textContent = recurring ? uiText("I approve these counts and future updates on the selected schedule.", "이 집계와 선택한 일정에 따른 후속 업데이트 전송에 동의합니다.")
          : uiText("I approve sharing these counts once with the project above.", "위 프로젝트에 이 집계를 한 번 공유하는 데 동의합니다.");
        try {
          if (action === "preview" || action === "review") {
            const data = await call(action, action === "preview" ? {cadence:frequency} : {cadence:frequency, days:period});
            paint(data);
            const names = {attempted:uiText("Attempts", "시도"), failed:uiText("Failed", "실패"), measured:uiText("Timed", "시간 측정"), slow:uiText("At least 1 s", "1초 이상"), labeled:uiText("Labeled", "정답 있음"), errors:uiText("Incorrect", "오답")};
            for (const [field,label] of Object.entries(names)) {
              const tile = document.createElement("span");
              tile.textContent = label;
              tile.appendChild(document.createElement("strong")).textContent = data.counts[field].toLocaleString(uiText("en-US", "ko-KR"));
              get("metrics").appendChild(tile);
            }
            if (action === "review") {
              const policy = data.policy;
              days.value = String(data.days);
              for (const option of days.options) option.disabled = Number(option.value) > policy.days;
              note.hidden = get("accept").hidden = false;
              review.hidden = true;
              note.appendChild(document.createElement("strong")).textContent =
                uiText("Notice v2 · Project policy ", "안내문 v2 · 프로젝트 정책 ") + policy.revision + " · " + labels()[frequency];
              note.appendChild(document.createElement("div")).textContent =
                uiText("Automatic deletion after ", "자동 삭제 기한 ") + duration(data.days) + uiText(" from approval, or sooner if revoked or the project limit is shortened. No automatic renewal.", " 이내에 삭제합니다. 동의를 철회하거나 프로젝트 기한을 단축하면 더 일찍 삭제합니다. 자동 갱신되지 않습니다.");
              if (frequency >= data.days * 86400) {
                note.appendChild(document.createElement("div")).textContent =
                  uiText("Only the first report fits this period. Choose a shorter interval for repeat reports.", "이 기간에는 첫 보고서만 전송합니다. 반복하려면 더 짧은 간격을 선택하세요.");
                get("confirm").textContent = uiText("I approve the single report within this period.", "이 기간에 보고서 한 건 전송에 동의합니다.");
              }
              if (policy.note) note.appendChild(document.createElement("div")).textContent = uiText("Project note · ", "프로젝트 참고 · ") + policy.note;
              approved = data.approval;
              consent.disabled = false;
              get("feedback").textContent = period > data.days ? uiText("Reduced to the project limit of ", "프로젝트 제한에 따라 단축됨 ") + duration(data.days) + uiText(". Review before approving.", ". 동의 전에 확인하세요.") : uiText("Policy loaded. No counts sent.", "정책을 불러왔습니다. 집계는 전송하지 않았습니다.");
            } else {
              get("feedback").textContent = uiText("Local preview. Review policy contacts the recipient without sending counts.", "로컬 미리보기입니다. 정책 확인 시 수신처에 연결하지만 집계는 보내지 않습니다.");
            }
          } else {
            clearHistory();
            paint(await call(action, action === "approve" ? {approval:proof, confirmed:true, cadence:frequency, days:period} : {}));
            get("feedback").textContent = action === "withdraw" ? uiText("Sharing stopped. Remote removal confirmed.", "공유를 중지하고 원격 삭제를 확인했습니다.") :
              action === "approve" ? uiText("First report received.", "첫 보고서가 수신되었습니다.") : uiText("Status checked.", "상태를 확인했습니다.");
          }
        } catch (error) {
          get("feedback").className = "problem";
          get("feedback").textContent = error.status === 409 ? uiText("The preview changed or expired. Preview again before approving.", "미리보기가 변경되거나 만료됐습니다. 동의 전에 다시 확인하세요.") :
            action === "preview" ? uiText("Need at least 20 valid records. Check your file and preview again.", "유효한 기록이 20건 이상 필요합니다. 파일을 확인하세요.") :
            action === "review" ? uiText("Cannot load the recipient policy. No counts sent. Check the service and your access.", "수신처 정책을 불러올 수 없습니다. 집계는 보내지 않았습니다. 서비스와 권한을 확인하세요.") :
            uiText("Request unconfirmed. Policy or access may have changed. Check status before retrying.", "요청 결과를 확인할 수 없습니다. 정책이나 권한이 변경됐을 수 있습니다. 상태를 먼저 확인하세요.");
          try { paint(await call("status")); } catch (_) { /* keep the last known state */ }
        } finally {
          if (request === seq) busy = days.disabled = review.disabled = cadence.disabled = get("reload").disabled = get("revoke").disabled = false;
        }
      }
      get("open").onclick = () => {
        if (!live() && !busy) {
          cadence.value = "0";
          for (const option of days.options) option.disabled = false;
          days.value = "30";
          run("preview");
        }
        dialog.showModal();
      };
      consent.onchange = () => { get("approve").disabled = busy || !approved || !consent.checked; };
      review.onclick = () => run("review");
      days.onchange = cadence.onchange = () => run("preview");
      get("reload").onclick = () => run(live() ? "sync" : "preview");
      get("approve").onclick = () => run("approve");
      get("revoke").onclick = () => run("withdraw");
      let historySeq = 0;
      function clearHistory() {
        historySeq++;
        get("events").replaceChildren();
        get("older").disabled = false;
        get("older").hidden = true;
        get("history").disabled = false;
      }
      async function history(before = 0) {
        if (!before) clearHistory();
        const epoch = ++historySeq;
        get("history").disabled = get("older").disabled = true;
        const list = get("events");
        try {
          const res = await call("history", {before});
          if (epoch !== historySeq) return;
          const names = {approved:uiText("Personal report approved", "개인 보고서 동의"), revoked:uiText("Personal report revoked", "개인 보고서 철회"),
            personal_deleted:uiText("Personal report expired and deleted", "개인 보고서 만료 및 삭제"), dashboard_deleted:uiText("Dashboard reports expired and deleted", "대시보드 보고서 만료 및 삭제"),
            dashboard_withdrawn:uiText("Sharing withdrawn and reports deleted", "공유 철회 및 보고서 삭제"), dashboard_replaced:uiText("Dashboard approval replaced", "대시보드 동의 갱신"),
            personal_replaced:uiText("Personal report replaced", "개인 보고서 교체"), schedule_enabled:uiText("Schedule approved", "일정 동의"), dashboard_approved:uiText("One-time approval", "일회성 동의"),
            policy_changed:uiText("Project policy changed", "프로젝트 정책 변경")};
          if (!res.events.length) list.textContent = uiText("No history yet.", "이력이 없습니다.");
          for (const e of res.events) {
            const row = list.appendChild(document.createElement("div"));
            row.appendChild(document.createElement("strong")).textContent = names[e.event] || uiText("Sharing event", "공유 이벤트");
            row.appendChild(document.createElement("div")).textContent = [new Date(e.at).toLocaleString(uiText("en-US", "ko-KR")),
              labels()[e.cadence], e.days ? duration(e.days) : ""].filter(Boolean).join(" · ");
            if (e.revision) {
              const button = row.appendChild(document.createElement("button"));
              button.className = "tool";
              button.textContent = uiText("View policy ", "정책 보기 ") + e.revision;
              button.onclick = async () => {
                button.disabled = true;
                try {
                  const p = await call("notice", {revision:e.revision});
                  row.appendChild(document.createElement("div")).textContent = uiText("Notice v2 · Limit ", "안내문 v2 · 한도 ") + duration(p.days) +
                    (p.note ? " · " + p.note : uiText(" · No additional note", " · 추가 안내 없음"));
                  button.remove();
                } catch (_) { button.textContent = uiText("Retry policy", "정책 다시 확인"); button.disabled = false; }
              };
            }
          }
          get("older").hidden = !res.before;
          get("older").onclick = () => history(res.before);
        } catch (_) {
          clearHistory();
          list.textContent = uiText("Could not load your history. Check access and retry.", "이력을 불러올 수 없습니다. 권한을 확인하세요.");
        } finally {
          if (epoch === historySeq) get("history").disabled = get("older").disabled = false;
        }
      }
      get("history").onclick = () => history();
      dialog.onclose = () => {
        clearHistory();
        get("log").open = false;
        resetPreview();
        get("feedback").textContent = "";
        get("feedback").className = "";
      };
      async function refresh() {
        if (busy || (dialog.open && !live()) || document.hidden) return;
        const epoch = seq;
        try {
          const state = await call("status");
          if (epoch === seq) {
            paint(state);
            get("banner").hidden = false;
          }
        } catch (_) {
          if (epoch !== seq) return;
          statusFailed = true;
          if (current) renderStatus(current);
          else showStatusFailure();
        }
      }
      refresh();
      document.addEventListener("workbench-language", () => {
        if (current) renderStatus(current);
        else if (statusFailed) showStatusFailure();
      });
      setInterval(refresh, 30000);
    }
