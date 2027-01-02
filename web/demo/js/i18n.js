"use strict";
const $ = id => document.getElementById(id);
const korean = {
  "Language": "언어",
  "Community demo": "Community 데모",
  "Keyboard shortcuts (?)": "키보드 단축키 (?)",
  "Shortcuts": "단축키",
  "Compact rows": "행 간격 좁히기",
  "Color theme: system, light or dark": "테마 선택 (시스템, 라이트 모드, 다크 모드)",
  "Reset demo": "데모 초기화",
  "Reset": "초기화",
  "Keyboard shortcuts": "키보드 단축키",
  "Close": "닫기",
  "View shortcuts pause while you adjust a control or use a dialog.": "입력 항목을 조작하거나 대화 상자를 열면 화면 전환 단축키가 잠시 꺼집니다.",
  "Show shortcuts": "단축키 보기",
  "Previous or next view": "이전 또는 다음 화면",
  "Focus ticket filter": "티켓 필터로 이동",
  "Move in the views list": "화면 목록에서 이동",
  "First or last view": "첫 화면 또는 마지막 화면",
  "Browse ticket comparisons": "비교할 티켓 이동",
  "Close menu or dialog": "메뉴 또는 대화 상자 닫기",
  "Label": "정답",
  "Preview threshold": "미리보기 기준",
  "Tickets at or above this score are accepted. Only the preview changes.": "신뢰도가 이 기준 이상이면 자동 분류합니다. 변경 사항은 미리보기에만 적용됩니다.",
  "← Previous": "← 이전",
  "Next →": "다음 →",
  "Workbench tools": "Workbench 도구",
  "Views": "화면",
  "Workbench views": "Workbench 화면",
  "Routing": "자동 분류",
  "Calibration": "신뢰도 보정",
  "Drift": "드리프트",
  "Quick start": "빠른 시작",
  "Try a stricter policy": "더 엄격한 기준 적용하기",
  "Inspect accepted errors": "자동 분류 오류 확인하기",
  "Compare reference and current": "기준과 현재 비교하기",
  "Synthetic data": "합성 데이터",
  "Active dataset": "선택한 데이터",
  "Reference": "기준",
  "Current": "현재",
  "Explore tickets by confidence": "신뢰도별 티켓 탐색",
  "Choose a score to filter the active dataset. The decision filter still applies.": "신뢰도를 선택하면 해당 티켓만 표시합니다. 처리 결과 필터도 계속 적용됩니다.",
  "Chart values": "차트 값",
  "Routing policy": "자동 분류 정책",
  "Confidence threshold": "최소 신뢰도",
  "Threshold presets": "신뢰도 기준 선택",
  "Relaxed": "완화",
  "Balanced": "균형",
  "Strict": "엄격",
  "Inspect changed tickets ↓": "달라진 티켓 확인 ↓",
  "Support tickets": "고객 문의 티켓",
  "Filter tickets": "티켓 필터",
  "All decisions": "모든 처리 결과",
  "Accepted": "자동 분류",
  "Escalated": "이관",
  "Accepted errors": "자동 분류 오류",
  "Impact of drift": "드리프트의 영향",
  "All matches": "전체",
  "New errors": "새 오류",
  "Newly escalated": "이관으로 전환",
  "Both changes": "두 변화 모두",
  "Ticket results": "티켓 검색 결과",
  "Ticket": "티켓",
  "Prediction": "예측",
  "Confidence": "신뢰도",
  "Decision": "처리 결과",
  "Rows": "행 수",
  "Rows per page": "페이지당 행 수",
  "Previous": "이전",
  "Next": "다음",
  "Try this with your own decisions": "내 모델의 예측으로 분석하기",
  "This demo only uses synthetic tickets. Keep your records on your machine.": "데모에서는 합성 티켓만 사용합니다. 실제 기록은 내 컴퓨터에 보관하세요.",
  "On macOS or Linux, in a Python 3.11+ virtual environment, run": "macOS 또는 Linux의 Python 3.11 이상 가상 환경에서 다음 명령을 실행하세요. ",
  "Follow": "예측 예시 300건을 직접 분석해 보세요. README의",
  "in the README at": "절을 따라 하면 됩니다. 저장소 주소:",
  "to test 300 sample decisions.": "",
  "Use a separate directory for your own data. Collect predictions with": "실제 데이터는 별도 폴더에 보관하세요. 예측을 수집할 때는",
  "and": "및",
  ". Add known labels to compare accuracy and confidence in Calibration.": " 함수를 사용하세요. 정답을 추가하면 신뢰도 보정에서 정확도와 신뢰도를 비교할 수 있습니다.",
  "Synthetic tickets only. All calculations run in this tab. Refresh to reset.": "합성 티켓만 사용하며 모든 계산은 이 탭에서 처리합니다. 새로고침하면 초기화됩니다.",
  "Routing simulator": "자동 분류 시뮬레이터",
  "Choose which support tickets to accept automatically and which to escalate.": "자동 분류할 문의와 이관할 문의를 나누는 기준을 정해 보세요.",
  "Confidence distribution": "신뢰도 분포",
  "Compare the model’s confidence with how often it gets the ticket category right.": "모델이 예측한 신뢰도와 실제로 문의 유형을 맞힌 비율을 비교하세요.",
  "Reliability by confidence": "신뢰도 구간별 정확도",
  "Accuracy": "정확도",
  "Compare the same policy before and after a shift in model behavior.": "모델의 예측 경향이 달라지기 전과 후에 같은 정책을 적용하고 결과를 비교하세요.",
  "Confidence shift": "신뢰도 분포 변화",
  "Accepted accuracy": "자동 분류 정확도",
  "Among accepted tickets": "자동 분류한 티켓 기준",
  "Incorrect accepted tickets": "잘못 분류한 티켓",
  "Mean confidence": "평균 신뢰도",
  "All predictions": "전체 예측 기준",
  "ECE": "ECE",
  "Weighted absolute gap": "절대 오차의 가중 평균",
  "Mean change": "평균 변화량",
  "Coverage change": "자동 분류 비율 변화",
  "Additional tickets": "추가 이관 티켓",
  "Tickets": "티켓 수",
  "Billing": "결제",
  "Account": "계정",
  "Delivery": "배송",
  "Returns": "반품"
};
// The link's language, else the browser's own first language when that is Korean.
const asked = new URLSearchParams(location.search).get("lang");
let ko = asked === null ? /^ko(-|$)/i.test(String((navigator.languages || [])[0] || "")) : asked === "ko";
const tr = key => ko && Object.hasOwn(korean, key) ? korean[key] : key;

// Capture static labels once, before charts and records are inserted. Keep controls intact.
const labels = [];
const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
for (let node = walker.nextNode(); node; node = walker.nextNode()) {
  const original = node.data, key = original.trim();
  if (!Object.hasOwn(korean, key)) continue;
  const label = node;
  labels.push(() => { label.data = original.replace(key, tr(key)); });
}
for (const attr of ["title", "aria-label"]) {
  for (const el of document.querySelectorAll("[" + attr + "]")) {
    const original = el.getAttribute(attr);
    labels.push(() => el.setAttribute(attr, tr(original)));
  }
}
let theme = "system";
const nextTheme = mode => ({system: "light", light: "dark", dark: "system"})[mode] || "system";
function applyTheme(mode) {
  theme = mode === "light" || mode === "dark" ? mode : "system";
  if (theme === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $("theme").querySelector("span").textContent = ko
    ? "테마 · " + ({system: "시스템", light: "라이트 모드", dark: "다크 모드"})[theme]
    : "Theme: " + theme;
}
function applyLanguage() {
  const lang = ko ? "ko" : "en";
  document.documentElement.lang = lang;
  document.title = "s1ops · " + tr("Community demo");
  $("language").value = lang;
  for (const update of labels) update();
  applyTheme(theme);
  if (band !== null) updateBandLabel();
  render();
}
$("language").onchange = () => {
  ko = $("language").value === "ko";
  if (location.protocol !== "file:") {
    const url = new URL(location.href);
    url.searchParams.set("lang", ko ? "ko" : "en");
    history.replaceState(null, "", url);
  }
  applyLanguage();
};
