    function workspaceSharing() {
      const get = name => document.getElementById("sharing-" + name);
      const dialog = get("dialog"), cadence = get("frequency"), consent = get("consent");
      const days = get("days"), review = get("review"), note = get("notice");
      const duration = n => n === 1 ? "1 day" : n + " days";
      const when = n => n ? new Date(n * 1000).toLocaleString() : "—";
      const labels = {0:"Once", 3600:"Hourly", 86400:"Daily", 604800:"Weekly"};
      let approved = "", current = {}, busy = false, seq = 0;
      const live = () => ["active", "pending", "stopping", "expired"].includes(current.mode);
      function paint(data) {
        current = data;
        const stopped = data.mode === "stopping";
        const scheduled = data.mode === "active" && data.cadence;
        const text = {active: scheduled ? labels[data.cadence] : "Sent once", pending:"Unconfirmed",
          stopping:"Stopped locally", expired:"Expired", stopped:"Inactive"};
        get("badge").textContent = text[data.mode] || "Local only";
        const line = {active: scheduled && data.due && data.due < data.expires ? "Next report " + when(data.due) : "No more reports scheduled.",
          pending:"Check the receipt or withdraw before trying again.", stopping:"Remote removal unconfirmed. Retry withdrawal.",
          expired:"Approval expired. No more reports will be sent.", stopped:"No active sharing for this workspace. Preview again to start a new approval."};
        get("summary").textContent = data.issue || line[data.mode] || "No reports are sent without your approval.";
        get("to").textContent = data.destination;
        get("source").textContent = "Source · " + data.source;
        get("live").hidden = !live();
        get("options").hidden = live();
        get("approve").hidden = live();
        get("revoke").hidden = !live();
        get("revoke").textContent = stopped ? "Retry withdrawal" : "Revoke and remove reports";
        get("reload").textContent = live() ? "Check status" : "Preview again";
        get("reload").hidden = stopped;
        get("live").replaceChildren();
        for (const value of [get("badge").textContent, get("summary").textContent,
          data.revision ? "Notice v2 · Project policy " + data.revision + " · Up to " + duration(data.days) : "",
          data.received ? "Last sent " + when(data.received) : "", data.expires ? "Access ends " + when(data.expires) : ""]) {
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
        get("feedback").textContent = action === "preview" ? "Calculating locally…" : "Working…";
        days.disabled = review.disabled = cadence.disabled = get("reload").disabled = get("revoke").disabled = true;
        const recurring = frequency !== 0;
        get("approve").textContent = recurring ? "Start sharing" : "Send once";
        get("terms").textContent = (recurring ? "Send now and repeat while the Workbench runs. Keep up to 30 snapshots." : "Send once.") +
          " Replaces your prior dashboard reports. Timed and labeled totals below 20 appear as zero.";
        get("confirm").textContent = recurring ? "I approve these counts and future updates on the selected schedule."
          : "I approve sharing these counts once with the project above.";
        try {
          if (action === "preview" || action === "review") {
            const data = await call(action, action === "preview" ? {cadence:frequency} : {cadence:frequency, days:period});
            paint(data);
            const names = {attempted:"Attempts", failed:"Failed", measured:"Timed", slow:"At least 1 s", labeled:"Labeled", errors:"Incorrect"};
            for (const [field,label] of Object.entries(names)) {
              const tile = document.createElement("span");
              tile.textContent = label;
              tile.appendChild(document.createElement("strong")).textContent = data.counts[field].toLocaleString();
              get("metrics").appendChild(tile);
            }
            if (action === "review") {
              const policy = data.policy;
              days.value = String(data.days);
              for (const option of days.options) option.disabled = Number(option.value) > policy.days;
              note.hidden = get("accept").hidden = false;
              review.hidden = true;
              note.appendChild(document.createElement("strong")).textContent =
                "Notice v2 · Project policy " + policy.revision + " · " + labels[frequency];
              note.appendChild(document.createElement("div")).textContent =
                "Automatic deletion after " + duration(data.days) + " from approval, or sooner if revoked or the project limit is shortened. No automatic renewal.";
              if (frequency >= data.days * 86400) {
                note.appendChild(document.createElement("div")).textContent =
                  "Only the first report fits this period. Choose a shorter interval for repeat reports.";
                get("confirm").textContent = "I approve the single report within this period.";
              }
              if (policy.note) note.appendChild(document.createElement("div")).textContent = "Project note · " + policy.note;
              approved = data.approval;
              consent.disabled = false;
              get("feedback").textContent = period > data.days ? "Reduced to the project limit of " + duration(data.days) + ". Review before approving." : "Policy loaded. No counts sent.";
            } else {
              get("feedback").textContent = "Local preview. Review policy contacts the recipient without sending counts.";
            }
          } else {
            clearHistory();
            paint(await call(action, action === "approve" ? {approval:proof, confirmed:true, cadence:frequency, days:period} : {}));
            get("feedback").textContent = action === "withdraw" ? "Sharing stopped. Remote removal confirmed." :
              action === "approve" ? "First report received." : "Status checked.";
          }
        } catch (error) {
          get("feedback").className = "problem";
          get("feedback").textContent = error.status === 409 ? "The preview changed or expired. Preview again before approving." :
            action === "preview" ? "Need at least 20 valid records. Check your file and preview again." :
            action === "review" ? "Cannot load the recipient policy. No counts sent. Check the service and your access." :
            "Request unconfirmed. Policy or access may have changed. Check status before retrying.";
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
          const names = {approved:"Personal report approved", revoked:"Personal report revoked",
            personal_deleted:"Personal report expired and deleted", dashboard_deleted:"Dashboard reports expired and deleted",
            dashboard_withdrawn:"Sharing withdrawn and reports deleted", dashboard_replaced:"Dashboard approval replaced",
            personal_replaced:"Personal report replaced", schedule_enabled:"Schedule approved", dashboard_approved:"One-time approval",
            policy_changed:"Project policy changed"};
          if (!res.events.length) list.textContent = "No history yet.";
          for (const e of res.events) {
            const row = list.appendChild(document.createElement("div"));
            row.appendChild(document.createElement("strong")).textContent = names[e.event] || "Sharing event";
            row.appendChild(document.createElement("div")).textContent = [new Date(e.at).toLocaleString(),
              labels[e.cadence], e.days ? duration(e.days) : ""].filter(Boolean).join(" · ");
            if (e.revision) {
              const button = row.appendChild(document.createElement("button"));
              button.className = "tool";
              button.textContent = "View policy " + e.revision;
              button.onclick = async () => {
                button.disabled = true;
                try {
                  const p = await call("notice", {revision:e.revision});
                  row.appendChild(document.createElement("div")).textContent = "Notice v2 · Limit " + duration(p.days) +
                    (p.note ? " · " + p.note : " · No additional note");
                  button.remove();
                } catch (_) { button.textContent = "Retry policy"; button.disabled = false; }
              };
            }
          }
          get("older").hidden = !res.before;
          get("older").onclick = () => history(res.before);
        } catch (_) {
          clearHistory();
          list.textContent = "Could not load your history. Check access and retry.";
        } finally {
          if (epoch === historySeq) get("history").disabled = get("older").disabled = false;
        }
      }
      get("history").onclick = () => history();
      dialog.onclose = () => { clearHistory(); get("log").open = false; resetPreview(); };
      async function refresh() {
        if (busy || (dialog.open && !live()) || document.hidden) return;
        const epoch = seq;
        try {
          const state = await call("status");
          if (epoch === seq) {
            paint(state);
            get("banner").hidden = false;
          }
        } catch (_) { get("summary").textContent = "Unable to check local status. Refresh to retry."; }
      }
      refresh();
      setInterval(refresh, 30000);
    }
