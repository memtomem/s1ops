
const paths = {
  inspect: "M9 5l7 7-7 7",
  help: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9a3 3 0 1 1 4 3q-1 .5-1 2m0 3v.1",
  rows: "M4 4h16v16H4zM4 9h16M4 15h16",
  route: "M5 20V7m-4 4 4-4 4 4m-4 9c0-9 13-4 13-16m-4 4 4-4 4 4",
  chart: "M3 3v18h18M8 15v-4m5 4V5m5 10V9",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  reset: "M4 11a8 8 0 1 1 2 7M4 4v7h7",
  moon: "M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z",
  tune: "M3 6h4m4 0h10M3 17h11m4 0h3M7 4h4v4H7zM14 15h4v4h-4z",
  data: "M3 6a9 3 0 1 0 18 0 9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0",
  correct: "M4 12l5 5L20 6",
  review: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v6l3 2",
  error: "M12 3 2 20h20L12 3Zm0 6v4m0 3v.2",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3m-4 4v3"
};
function icon(name) {
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
}
for (const node of document.querySelectorAll("[data-icon]")) {
  node.insertAdjacentHTML("afterbegin", icon(node.dataset.icon));
}

// Both cohorts use identical draws. Only the confidence distribution and error model change.
function simulate(shifted) {
  let seed = 173;
  function random() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const topics = ["Billing", "Account", "Delivery", "Returns"];
  return Array.from({length: 1200}, (_, i) => {
    const truth = Math.floor(random() * topics.length);
    const confidence = 50 + Math.floor(50 * random() ** (shifted ? 1.25 : 0.56));
    const correct = random() < confidence / 100 - (shifted ? 0.13 : 0.015);
    const alternate = (truth + 1 + Math.floor(random() * 3)) % topics.length;
    return {id: i + 1, confidence, correct, truth: topics[truth], prediction: topics[correct ? truth : alternate]};
  });
}
const cohorts = [simulate(false), simulate(true)];
const number = n => n.toLocaleString("en-US");
const percent = fraction => (100 * fraction).toFixed(1) + "%";
const delta = fraction => (fraction > 0 ? "+" : "") + (100 * fraction).toFixed(1) + (ko ? "%p" : " pp");
function metrics(data, cut) {
  const accepted = data.filter(t => t.confidence >= cut);
  const errors = accepted.filter(t => !t.correct).length;
  const bins = Array.from({length: 10}, () => ({n: 0, score: 0, hits: 0}));
  const counts = new Array(50).fill(0);
  for (const t of data) {
    counts[t.confidence - 50]++;
    const bin = bins[Math.floor((t.confidence - 50) / 5)];
    bin.n++;
    bin.score += t.confidence / 100;
    bin.hits += Number(t.correct);
  }
  const total = data.length;
  return {
    total, counts, bins, errors, auto: accepted.length, review: total - accepted.length,
    coverage: accepted.length / total,
    accuracy: bins.reduce((s,b) => s + b.hits, 0) / total,
    confidence: bins.reduce((s,b) => s + b.score, 0) / total,
    ece: bins.reduce((s,b) => s + Math.abs(b.hits - b.score), 0) / total
  };
}
let view = "routing", page = 0;
const views = {
  routing: ["Routing simulator", "Choose which support tickets to route automatically and which to review.",
            "Confidence distribution", "Needs review", "Auto-routed"],
  calibration: ["Calibration", "Compare the model’s confidence with how often it gets the ticket category right.",
                "Reliability by confidence", "Confidence", "Accuracy"],
  drift: ["Drift", "Compare the same policy before and after a shift in model behavior.",
          "Confidence shift", "Baseline", "After drift"]
};
const color = ["var(--blue)", "var(--teal)"];
function card(label, value, detail, symbol) {
  return `<div class="metric"><div class="label">${icon(symbol)}${tr(label)}</div>
    <strong>${value}</strong><small>${tr(detail)}</small></div>`;
}
function dashboard(m, base, after, cut) {
  const [title, subtitle, chart, first, second] = views[view].map(tr);
  $("current").textContent = document.querySelector('[data-view="' + view + '"]').textContent;
  $("title").textContent = title;
  $("subtitle").textContent = subtitle;
  $("chartTitle").textContent = chart;
  $("legend").innerHTML = [first, second].map((name, i) =>
    `<span><i class="dot" style="background:${color[i]}"></i>${name}</span>`).join("");
  const all = number(m.total);
  const precision = m.auto ? percent(1 - m.errors / m.auto) : "—";
  if (view === "routing") {
    $("cards").innerHTML =
      card("Auto-routed", percent(m.coverage), ko ? `${all}건 중 ${number(m.auto)}건` : number(m.auto) + " of " + all + " tickets", "route") +
      card("Auto accuracy", precision, "Among auto-routed tickets", "correct") +
      card("Needs review", number(m.review), ko ? "전체의 " + percent(m.review / m.total) : percent(m.review / m.total) + " of all tickets", "review") +
      card("Routing errors", number(m.errors), "Incorrect auto-routes", "error");
    $("noteTitle").textContent = ko ? "더 엄격한 기준 적용하기" : "Try a stricter policy";
    $("note").textContent = cut >= 95
      ? ko ? "기준을 낮추면 더 많은 티켓을 자동 분류합니다. 정책을 정하기 전에 오류 건수를 확인하세요." : "Lower the threshold to automate more tickets. Check the error count before choosing a policy."
      : ko ? "기준을 높여 직접 검토할 티켓을 늘려 보세요. 자동 분류 오류가 얼마나 남는지 확인하세요." : "Raise the threshold to send more tickets to review. Watch how many routing errors remain.";
    $("hint").textContent = ko ? `신뢰도가 ${cut}% 이상이면 자동 분류합니다. 막대를 선택해 티켓을 확인하세요.` : `Tickets from ${cut}% confidence are auto-routed. Select a bar to see tickets.`;
  } else if (view === "calibration") {
    $("cards").innerHTML =
      card("Mean confidence", percent(m.confidence), ko ? `예측 ${all}건` : all + " predictions", "chart") +
      card("Accuracy", percent(m.accuracy), "All predictions", "correct") +
      card("Calibration error", percent(m.ece), "Weighted absolute gap", "pulse") +
      card("Auto accuracy", precision, ko ? `자동 분류 ${number(m.auto)}건` : number(m.auto) + " auto-routed", "route");
    $("hint").textContent = ko ? "신뢰도 5%p 구간마다 평균 신뢰도와 실제 정확도를 나란히 표시합니다." : "Each pair shows mean confidence and observed accuracy in a 5-point confidence band.";
    $("noteTitle").textContent = ko ? "차이 해석하기" : "Reading the gap";
    $("note").textContent = ko ? "파란 막대가 더 높으면 모델이 실제보다 확신하는 경향이 있습니다. 기준을 바꾸면 자동 분류 여부만 달라집니다." : "When the blue bar is taller, the model is overconfident. Changing the threshold only affects routing.";
  } else {
    $("cards").innerHTML =
      card("Confidence", delta(after.confidence - base.confidence), "Mean change", "pulse") +
      card("Accuracy", delta(after.accuracy - base.accuracy), "All predictions", "correct") +
      card("Auto-routed", delta(after.coverage - base.coverage), "Coverage change", "route") +
      card("Review volume", (after.review > base.review ? "+" : "") + (after.review - base.review), "Additional tickets", "review");
    $("hint").textContent = ko ? `두 데이터셋에 각각 티켓이 ${all}건 있습니다. 막대를 선택하면 해당 티켓이 표시됩니다. 변화량의 단위는 %p 또는 건입니다.` : "Both cohorts contain " + all + " tickets. Select a bar to inspect that cohort. Changes use percentage points (pp) or tickets.";
    $("noteTitle").textContent = ko ? "두 데이터셋 비교하기" : "Compare both cohorts";
    $("note").textContent = ko ? "변화 후 신뢰도와 정확도가 떨어졌습니다. 데이터셋을 바꾸면 자동 분류 비율과 티켓 목록이 달라집니다." : "Confidence and accuracy fall after drift. The dataset selector changes the routing split and ticket list.";
  }
  if (view === "routing" && cut >= 95) $("noteTitle").textContent = ko ? "기준 낮춰 보기" : "Try a lower threshold";
  $("inspectChanges").hidden = view !== "drift";
  $("thresholdValue").textContent = cut + "%";
  $("threshold").setAttribute("aria-valuetext", cut + "%");
  $("autoPart").style.width = m.coverage * 100 + "%";
  $("splitLabel").innerHTML = ko ? `<small>자동 분류 ${number(m.auto)}건</small><small>직접 검토 ${number(m.review)}건</small>` : `<small>${number(m.auto)} auto-routed</small><small>${number(m.review)} for review</small>`;
  for (const b of document.querySelectorAll("[data-cut]")) b.setAttribute("aria-pressed", Number(b.dataset.cut) === cut);
  for (const b of document.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed", b.dataset.view === view);
}

// Use the measured viewport so labels remain legible on narrow screens.
function plot(m, base, after, cut) {
  const target = $("plot");
  const w = target.clientWidth, h = target.clientHeight;
  const left = 35, top = 37, bottom = h - 30, width = Math.max(1, w - left - 17);
  const routing = view === "routing", calibration = view === "calibration";
  const pairs = routing ? m.counts.map(n => [n]) : m.bins.map((b,i) =>
    calibration ? [100 * b.score / b.n, 100 * b.hits / b.n] : [base.bins[i].n, after.bins[i].n]);
  const max = calibration ? 100 : Math.ceil(Math.max(...pairs.flat()) / 20) * 20;
  const scale = (bottom - top) / max;
  const step = width / pairs.length;
  let svg = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
  for (let i = 0; i <= 4; i++) {
    const y = bottom - (bottom - top) * i / 4;
    svg += `<path d="M${left} ${y}h${width}" stroke="var(--grid)" stroke-dasharray="4 4"/>
      <text text-anchor="end" x="${left-7}" y="${y+4}">${max*i/4}${calibration ? "%" : ""}</text>`;
  }
  const ticks = w < 440 ? 5 : 10;
  for (let i = 0; i <= ticks; i++) {
    svg += `<text x="${left + width*i/ticks}" y="${bottom+20}" text-anchor="middle">${50+50*i/ticks}%</text>`;
  }
  const bandWidth = routing ? 1 : 5;
  const labels = pairs.map((_, i) => bandLabel(50+i*bandWidth));
  const values = pairs.map(pair => pair.map(v => calibration ? v.toFixed(1) + "%" : number(v)));
  if (band !== null) {
    svg += `<path class="highlight picked" d="M${left+step*(band-50)/bandWidth} ${top}h${step}V${bottom}h-${step}Z"/>`;
  }
  pairs.forEach((pair,i) => {
    const start = 50 + i * bandWidth;
    const barWidth = step * (routing ? 0.78 : 0.36);
    pair.forEach((value,j) => {
      const x = left + step * (i + 0.11 + j * 0.42);
      const fill = color[routing ? Number(start >= cut) : j];
      svg += `<rect data-series="${j}" x="${x}" y="${bottom-scale*value}" width="${barWidth}" height="${scale*value}"
        rx="${Math.min(3, barWidth/3)}" fill="${fill}"/>`;
    });
  });
  if (routing) {
    const x = left + width*(cut-50)/50;
    const center = Math.max(25, Math.min(w-25,x));
    svg += `<path d="M${x} 31V${bottom}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>
      <rect x="${center-23}" y="6" width="46" height="22" rx="6" fill="var(--accent)"/>
      <text class="badge" text-anchor="middle" x="${center}" y="21">${cut}%</text>`;
  }
  target.innerHTML = svg + '</svg><span id="plotTip" hidden></span>';
  target.setAttribute("aria-label", tr(views[view][2]) + ". " + $("hint").textContent);
  const headings = (routing ? ["Tickets"] : views[view].slice(3)).map(tr);
  function indexAt(event) {
    const bounds = target.getBoundingClientRect();
    const y = event.clientY - bounds.top;
    const i = Math.floor((event.clientX - bounds.left - left) / step);
    return y >= top && y <= bottom && i >= 0 && i < pairs.length ? i : -1;
  }
  target.onpointermove = event => {
    const i = indexAt(event);
    const tip = $("plotTip");
    tip.hidden = i < 0;
    if (tip.hidden) return;
    tip.textContent = labels[i] + " · " + headings.map((name,j) => name + " " + values[i][j]).join(" · ");
    tip.style.left = Math.max(0, Math.min(w-tip.offsetWidth, left+step*(i+0.5)-tip.offsetWidth/2)) + "px";
    tip.style.top = Math.max(0, bottom-scale*Math.max(...pairs[i])-tip.offsetHeight-6) + "px";
  };
  target.onpointerleave = () => { $("plotTip").hidden = true; };
  target.onclick = event => {
    const i = indexAt(event);
    if (i < 0) return;
    if (view === "drift" && event.target.hasAttribute("data-series")) {
      $("sample").value = event.target.dataset.series;
    }
    drill(50 + i*bandWidth);
  };
  const table = `<thead><tr><th>${ko ? "점수" : "Score"}</th>${headings.map(h => "<th>"+h+"</th>").join("")}</tr></thead>
    <tbody>${values.map((row,i) => `<tr><td><button data-start="${50+i*bandWidth}" aria-label="${ko ? labels[i] + " 티켓 보기" : "Show tickets at " + labels[i]}">${labels[i]}</button></td>
      ${row.map(v => "<td>"+v+"</td>").join("")}</tr>`).join("")}</tbody>`;
  if (table !== previousTable) {
    $("bands").innerHTML = table;
    previousTable = table;
  }
}
let previousTable = "", band = null;
function bandLabel(start) {
  return view === "routing" ? start+"%" : start+"–"+(start+4)+"%";
}
function clearBand() {
  band = null;
  $("band").hidden = true;
}
function updateBandLabel() {
  $("band").setAttribute("aria-label", (ko ? "신뢰도 필터 해제 " : "Remove confidence filter ") + bandLabel(band));
}
function drill(start) {
  band = start;
  $("band").hidden = false;
  $("band").textContent = bandLabel(start) + " ×";
  updateBandLabel();
  restartTable();
  $("band").focus({preventScroll:true});
  $("tableTitle").scrollIntoView({block:"center"});
}
// Keep the filtered list and dashboard page intact while comparing the same ID in both cohorts.
const ticketId = id => "TKT-" + String(id).padStart(4, "0");
let matchingTickets = [], ticketIndex = 0;
function previewTicket() {
  const id = matchingTickets[ticketIndex].id;
  const cut = Number($("previewCut").value);
  $("previewValue").textContent = cut + "%";
  $("previewCut").setAttribute("aria-valuetext", cut + "%");
  $("comparison").innerHTML = cohorts.map((data, i) => {
    const t = data[id - 1];
    const gap = t.confidence - cut;
    const selected = i === $("sample").selectedIndex;
    const distance = ko
      ? (gap === 0 ? "기준과 일치" : `기준보다 ${Math.abs(gap)}%p ${gap > 0 ? "높음" : "낮음"}`)
      : gap === 0 ? "At threshold" : Math.abs(gap) + (Math.abs(gap) === 1 ? " point " : " points ") + (gap > 0 ? "above" : "below");
    return `<section class="${selected ? "active" : ""} ${gap >= 0 ? "accepted" : ""}">
      <h3>${$("sample").options[i].textContent}<small>${selected ? tr("Active dataset") : ko ? "비교 데이터" : "Comparison"}</small></h3>
      <p class="prediction"><small>${tr("Prediction")}</small><span>${tr(t.prediction)}</span></p>
      <small class="${t.correct ? "correct" : "wrong"}">${ko ? (t.correct ? "정답" : "오답") : t.correct ? "Correct" : "Incorrect"}</small>
      <p class="score">${t.confidence}%</p>
      <small>${tr("Confidence")}</small>
      <div class="track" aria-hidden="true"><span style="width:${t.confidence}%"></span><i style="left:${cut}%"></i></div>
      <p class="decision">${tr(gap >= 0 ? "Auto-routed" : "Needs review")}</p>
      <small>${distance}</small>
    </section>`;
  }).join("");
}
function showTicket(index) {
  if (index < 0 || index >= matchingTickets.length) return;
  ticketIndex = index;
  const t = matchingTickets[index];
  $("ticketTitle").textContent = ticketId(t.id);
  $("actual").textContent = tr(t.truth);
  $("position").textContent = ko ? `일치하는 티켓 ${number(matchingTickets.length)}건 중 ${number(index+1)}번째` : number(index + 1) + " of " + number(matchingTickets.length) + " matching tickets";
  previewTicket();
  const previous = $("previousTicket"), next = $("nextTicket");
  const focused = document.activeElement;
  previous.disabled = index === 0;
  next.disabled = index === matchingTickets.length - 1;
  if (focused === previous && previous.disabled) next.focus();
  if (focused === next && next.disabled) previous.focus();
}
$("rows").onclick = event => {
  if (event.target.id === "clearTicketFilters") {
    clearBand();
    changeFilter = "all";
    $("filter").value = "all";
    restartTable();
    $("filter").focus();
    return;
  }
  const button = event.target.closest(".ticket-link");
  if (!button) return;
  $("previewCut").value = $("threshold").value;
  showTicket(Number(button.dataset.index));
  $("ticket").showModal();
};
$("dismissTicket").onclick = () => $("ticket").close();
$("previousTicket").onclick = () => showTicket(ticketIndex - 1);
$("nextTicket").onclick = () => showTicket(ticketIndex + 1);
$("previewCut").oninput = previewTicket;
$("ticket").onkeydown = event => {
  if (event.target === $("previewCut") || event.altKey || event.ctrlKey || event.shiftKey || event.metaKey) return;
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  showTicket(ticketIndex + (event.key === "ArrowRight" ? 1 : -1));
};
// Score and decision filters refer to the selected dataset. Changes compare the same IDs in both.
let changeFilter = "all";
function filterChanges(tickets, cut) {
  const groups = {all: tickets, error: [], review: [], both: []};
  for (const ticket of tickets) {
    const before = cohorts[0][ticket.id - 1], after = cohorts[1][ticket.id - 1];
    const error = before.correct && !after.correct;
    const review = before.confidence >= cut && after.confidence < cut;
    if (error) groups.error.push(ticket);
    if (review) groups.review.push(ticket);
    if (error && review) groups.both.push(ticket);
  }
  for (const button of $("changeOptions").querySelectorAll("button")) {
    const key = button.dataset.change;
    button.setAttribute("aria-pressed", key === changeFilter);
    button.querySelector("strong").textContent = number(groups[key].length);
  }
  const sample = $("sample").value === "1" ? "predictions after drift" : "baseline predictions";
  const descriptions = ko ? {
    all: "같은 티켓의 예측과 처리 결과를 비교하세요. 티켓 번호를 누르면 두 결과가 함께 표시됩니다.",
    error: "변화 전에는 맞혔지만 변화 후에는 틀린 티켓입니다. 검토 대상으로 분류한 티켓도 포함합니다.",
    review: `기존에는 자동 분류했지만 변화 후에는 신뢰도가 ${cut}% 미만인 티켓입니다.`,
    both: `기존에는 정확히 자동 분류했지만 변화 후에는 예측이 틀리고 신뢰도도 ${cut}% 미만인 티켓입니다.`
  } : {
    all: "Compare prediction and routing changes for the same tickets. Open an ID to see both outcomes.",
    error: "Correct at baseline, incorrect after drift. Includes tickets sent for review.",
    review: `Auto-routed at baseline, below the ${cut}% threshold after drift.`,
    both: `Correctly auto-routed before drift, now incorrect and below the ${cut}% threshold.`
  };
  $("changeHelp").textContent = descriptions[changeFilter] + (ko
    ? ` 표에는 ‘${$("sample").selectedOptions[0].textContent}’의 예측이 표시됩니다.`
    : " Rows show " + sample + ".");
  return groups[changeFilter];
}
$("inspectChanges").onclick = () => {
  $("changeOptions").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  $("tableTitle").scrollIntoView({block:"start"});
};
$("changeOptions").onclick = event => {
  const button = event.target.closest("[data-change]");
  if (!button) return;
  changeFilter = button.dataset.change;
  page = 0;
  results(cohorts[Number($("sample").value)], Number($("threshold").value));
  progress();
};
function results(data, cut) {
  const pageSize = Number($("size").value);
  const filter = $("filter").value;
  const candidates = data.filter(t => {
    if (band !== null && (t.confidence < band || t.confidence >= band + (view === "routing" ? 1 : 5))) return false;
    const accepted = t.confidence >= cut;
    if (filter === "review") return !accepted;
    if (filter === "auto") return accepted;
    if (filter === "error") return accepted && !t.correct;
    return true;
  });
  $("changes").hidden = view !== "drift";
  const matches = view === "drift" ? filterChanges(candidates, cut) : candidates;
  matchingTickets = matches;
  const start = page * pageSize;
  const slice = matches.slice(start, start + pageSize);
  $("rows").innerHTML = slice.map((t, i) => {
    const accepted = t.confidence >= cut;
    return `<tr>
      <td><button class="ticket-link" data-index="${start+i}" aria-haspopup="dialog"
        aria-label="${ko ? "" : "Compare "}${ticketId(t.id)} ${ko ? "변화 전후 비교" : "before and after drift"}">${ticketId(t.id)}${icon("inspect")}</button></td>
      <td data-label="${ko ? "예측" : "Predicted"} "><strong>${tr(t.prediction)}</strong></td>
      <td data-label="${ko ? "실제" : "Actual"} " class="${t.correct ? "" : "wrong"}">${tr(t.truth)}</td>
      <td data-label="${ko ? "신뢰도" : "Confidence"} "><meter aria-label="${tr("Confidence")}" min="0" max="100" value="${t.confidence}"></meter>${t.confidence}%</td>
      <td><span class="tag${accepted ? " auto" : ""}">${accepted ? tr("Auto-routed") : ko ? "검토" : "Review"}</span></td>
    </tr>`;
  }).join("") || `<tr><td colspan="5">${ko ? "조건에 맞는 티켓이 없습니다. 필터나 신뢰도 기준을 조정하세요." : "No matching tickets. Adjust the filters or threshold."}
    <button id="clearTicketFilters">${ko ? "티켓 필터 초기화" : "Clear ticket filters"}</button></td></tr>`;
  $("ticketSample").textContent = $("sample").selectedOptions[0].textContent;
  $("summary").textContent = ko
    ? (matches.length ? `총 ${number(matches.length)}건 중 ${start+1}–${start+slice.length}건` : "0건")
    : matches.length ? `${start+1}–${start+slice.length} of ${number(matches.length)} tickets` : "0 tickets";
  $("prev").disabled = page === 0;
  $("next").disabled = start + pageSize >= matches.length;
}
function drawChart() {
  if (lastPlot) plot(...lastPlot);
}
let lastPlot;
function render() {
  const cut = Number($("threshold").value);
  const [base, after] = cohorts.map(data => metrics(data, cut));
  const selected = Number($("sample").value);
  const m = selected ? after : base;
  dashboard(m, base, after, cut);
  lastPlot = [m, base, after, cut];
  drawChart();
  results(cohorts[selected], cut);
  progress();
}
function restartTable() {
  page = 0;
  render();
}
$("threshold").oninput = restartTable;
$("sample").onchange = restartTable;
$("filter").onchange = restartTable;
function movePage(direction) {
  page += direction;
  results(cohorts[Number($("sample").value)], Number($("threshold").value));
  if ($("tableTitle").getBoundingClientRect().top < 0 || document.activeElement.disabled) {
    $("tableTitle").focus({preventScroll:true});
    $("tableTitle").scrollIntoView({block:"start"});
  }
}
$("next").onclick = () => movePage(1);
$("prev").onclick = () => movePage(-1);
for (const b of document.querySelectorAll("[data-cut]")) {
  b.onclick = () => {
    $("threshold").value = b.dataset.cut;
    restartTable();
  };
}
// Narrow screens use the same navigation, with a disclosure and explicit focus return.
const narrow = matchMedia("(max-width: 960px)");
const tabs = Array.from(document.querySelectorAll("[data-view]"));
function menu(open) {
  $("menu").setAttribute("aria-expanded", String(open));
}
function closeMenu() {
  if ($("drawer").contains(document.activeElement)) $("menu").focus();
  menu(false);
}
$("menu").onclick = () => {
  const open = $("menu").getAttribute("aria-expanded") !== "true";
  menu(open);
  if (open) tabs.find(b => b.dataset.view === view).focus();
};
narrow.onchange = () => {
  if (narrow.matches) closeMenu();
  else if (document.activeElement === $("menu")) tabs.find(b => b.dataset.view === view).focus();
};
function selectView(name, close = true) {
  if (view !== name) {
    view = name;
    changeFilter = "all";
    clearBand();
    $("details").open = false;
    page = 0;
  }
  if (close && narrow.matches) closeMenu();
  render();
}
for (const b of tabs) b.onclick = () => selectView(b.dataset.view);
document.querySelector("nav").onkeydown = event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  const i = tabs.indexOf(event.target);
  const destinations = {ArrowUp:i-1, ArrowDown:i+1, Home:0, End:tabs.length-1};
  if (!Object.hasOwn(destinations, event.key)) return;
  event.preventDefault();
  const next = tabs[(destinations[event.key] + tabs.length) % tabs.length];
  selectView(next.dataset.view, false);
  next.focus();
};
$("help").onclick = () => $("keys").showModal();
$("close").onclick = () => $("keys").close();
document.addEventListener("keydown", event => {
  if (event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey || $("keys").open || $("ticket").open) return;
  const key = event.key;
  if (key === "Escape") $("plotTip").hidden = true;
  if (key === "Escape" && narrow.matches && $("menu").getAttribute("aria-expanded") === "true") {
    closeMenu();
    $("menu").focus();
    return;
  }
  if (event.target.closest("input,select,textarea,[contenteditable]") || event.repeat) return;
  if (!["?", "/", "[", "]"].includes(key)) return;
  event.preventDefault();
  if (key === "?") $("keys").showModal();
  else if (key === "/") {
    if (narrow.matches) closeMenu();
    $("filter").focus();
  } else {
    const i = tabs.findIndex(b => b.dataset.view === view);
    const next = tabs[(i + (key === "]" ? 1 : -1) + tabs.length) % tabs.length];
    selectView(next.dataset.view);
    (narrow.matches ? $("menu") : next).focus();
  }
});

const completed = new Set();
function progress() {
  if (Number($("threshold").value) > 80) completed.add("tryCut");
  if ($("filter").value === "error" && $("rows").querySelector("meter")) completed.add("tryErrors");
  if (view === "drift" && $("sample").value === "1") completed.add("tryDrift");
  $("progress").textContent = completed.size + " / 3";
  ["tryCut","tryErrors","tryDrift"].forEach((id, i) => {
    const done = completed.has(id);
    $(id).classList.toggle("done", done);
    $(id).querySelector(".step").textContent = done ? "✓" : i+1;
    $(id).querySelector(".step").setAttribute("aria-label", done ? (ko ? "완료" : "Completed") : ko ? (i+1) + "단계" : "Step " + (i+1));
  });
}
function guide(name, filter, target) {
  changeFilter = "all";
  clearBand();
  page = 0;
  $("filter").value = filter;
  selectView(name);
  $(target).focus({preventScroll:true});
  $(target).scrollIntoView({block:"center"});
}
$("tryCut").onclick = () => {
  $("threshold").value = "95";
  guide("routing", "all", "threshold");
};
$("tryErrors").onclick = () => {
  if (!metrics(cohorts[Number($("sample").value)], Number($("threshold").value)).errors) $("threshold").value = "80";
  guide("routing", "error", "filter");
};
$("tryDrift").onclick = () => {
  $("sample").value = "1";
  guide("drift", "all", "sample");
};
$("density").onclick = () => {
  const compact = document.body.classList.toggle("compact");
  $("density").setAttribute("aria-pressed", compact);
};
$("size").onchange = restartTable;
$("band").onclick = () => {
  clearBand();
  restartTable();
  $("filter").focus();
};
$("details").onclick = event => {
  const button = event.target.closest("[data-start]");
  if (button) drill(Number(button.dataset.start));
};
$("theme").onclick = () => {
  const dark = document.documentElement.classList.toggle("dark");
  $("theme").setAttribute("aria-pressed", dark);
};
$("reset").onclick = () => {
  $("sample").value = "0";
  $("filter").value = "all";
  $("size").value = "6";
  document.body.classList.remove("compact");
  $("density").setAttribute("aria-pressed", "false");
  $("threshold").value = "80";
  $("details").open = false;
  $("guide").open = true;
  clearBand();
  completed.clear();
  changeFilter = "all";
  view = "routing";
  page = 0;
  if (narrow.matches) closeMenu();
  render();
};
new ResizeObserver(drawChart).observe($("plot"));
applyLanguage();
