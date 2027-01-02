"use strict";
const el = id => document.getElementById(id);

// Only authored interface labels enter this dictionary. Dataset names, trace
// values, errors and uploaded content stay opaque even if they match a label.
const korean={
  "Connect data": "데이터 연결",
  "1 \u00b7 Choose a source": "1 · 데이터 출처 선택",
  "Close guide": "가이드 닫기",
  "2 \u00b7 Send data": "2 · 데이터 전송",
  "Import a local file. Clear the dataset selection first for mixed files.": "로컬 파일을 가져오세요. 여러 데이터셋이 섞인 파일은 먼저 모든 데이터셋을 선택하세요.",
  "Choose file": "파일 선택",
  "Install s1ops with pip. Use the host directory mounted at /data. Run this example to add one labeled prediction.": "pip로 s1ops를 설치하고 /data에 연결한 호스트 경로를 사용하세요. 예제를 실행하면 정답이 있는 예측 한 건이 추가됩니다.",
  "3 \u00b7 Verify the connection": "3 · 연결 확인",
  "Select a dataset below, then open analysis. The live monitor checks for committed batches every two seconds while live.": "아래에서 데이터셋을 선택하고 분석을 여세요. 실시간 모니터는 2초마다 저장된 배치를 확인합니다.",
  "Check datasets": "데이터셋 확인",
  "Open analysis": "분석 열기",
  "Compare by ingestion time": "수집 시각 기준 비교",
  "All time": "전체 기간",
  "Last hour": "최근 1시간",
  "Last 24 hours": "최근 24시간",
  "Last 7 days": "최근 7일",
  "Last 30 days": "최근 30일",
  "Accept at \u2265": "자동 분류 기준 ≥",
  "Choose a confidence bar to inspect calls. Accuracy uses labeled predictions. Dashboard and exports remain cumulative.": "신뢰도 막대를 누르면 해당 호출을 봅니다. 정확도는 정답이 있는 예측 기준이며 대시보드와 내보내기는 누적 기준입니다.",
  "Clear drilldown": "드릴다운 해제",
  "Current": "현재 기간",
  "Accepted": "자동 분류",
  "Errors / labeled accepted": "오류 / 정답 있는 자동 분류",
  "No ingestion time": "수집 시각 없음",
  "Excluded without ingestion time": "수집 시각 미상으로 제외",
  "Computing\u2026": "집계 중…",
  "Analysis unavailable. Retry search.": "분석을 불러오지 못했습니다. 다시 검색하세요.",
  "New data available. Search to refresh.": "새 데이터가 있습니다. 검색을 눌러 갱신하세요.",
  "Confidence": "신뢰도",
  "Failures": "실패",
  "No matching calls": "일치하는 호출 없음",
  "Analysis & logs": "분석 및 로그",
  "Close analysis": "분석 닫기",
  "Calls": "호출",
  "Failure rate": "실패율",
  "Change": "변화",
  "pp": "%p",

  "/ Live monitor": "/ 실시간 모니터",
  "Color theme: system, light or dark": "테마 선택 (시스템, 라이트 모드, 다크 모드)",
  "Connecting": "연결 중",
  "Pause": "일시 정지",
  "Refresh": "새로고침",
  "Decision quality": "예측 품질",
  "Reading local store…": "로컬 저장소 읽는 중…",
  "Import file": "파일 가져오기",
  "Export CSV": "CSV 내보내기",
  "Export JSON": "JSON 내보내기",
  "Dataset": "데이터셋",
  "All datasets": "모든 데이터셋",
  "Previous datasets": "이전 데이터셋",
  "More datasets": "다음 데이터셋",
  "Follow live": "실시간 분석",
  "Select a dataset to investigate calls and traces.": "데이터셋을 선택하면 호출과 트레이스를 확인할 수 있습니다.",
  "Search calls": "호출 검색",
  "ID, model, error or trace": "ID, 모델, 오류 또는 트레이스",
  "Outcome": "결과",
  "All calls": "모든 호출",
  "Failures only": "실패만",
  "Minimum latency (ms)": "최소 지연 시간 (ms)",
  "Any": "제한 없음",
  "Order": "정렬",
  "Newest first": "최신순",
  "Slowest first": "느린 순",
  "Search": "검색",
  "Reset": "초기화",
  "Search again to include later calls.": "새 호출을 포함하려면 다시 검색하세요.",
  "Previous calls": "이전 호출",
  "Next calls": "다음 호출",
  "Trace details": "트레이스 상세",
  "Close": "닫기",
  "Previous steps": "이전 단계",
  "Next steps": "다음 단계",
  "Attempts": "시도",
  "All models": "모든 모델",
  "Answered": "응답",
  "Served predictions": "모델이 반환한 예측",
  "Failed": "실패",
  "Of all attempts": "전체 시도 기준",
  "Label coverage": "정답 보유율",
  "Of answered calls": "응답한 호출 기준",
  "Incoming decisions": "새 예측",
  "New attempts between checks in this tab": "이 탭에서 확인 사이에 추가된 시도",
  "Awaiting first check": "첫 확인 대기 중",
  "Last 30 checks": "최근 30회",
  "Model performance": "모델 성능",
  "Raw predictions · grouped by model, question and primitive": "보정 전 예측 · 모델, 질문, 예측 방식별",
  "Start with a CSV or JSONL file": "CSV 또는 JSONL 파일로 시작하세요",
  "Or write decisions to this directory with the Python SDK.": "Python SDK로 이 폴더에 예측을 기록할 수도 있습니다.",
  "Download sample CSV": "예제 CSV 다운로드",
  "Group metrics": "그룹별 지표",
  "Model / question": "모델 / 질문",
  "Labeled": "정답 있음",
  "Accuracy": "정확도",
  "Latency p95": "지연 시간 p95",
  "Previous": "이전",
  "Next": "다음",
  "Accuracy uses labeled answers. Latency uses measured answers. Reports include all groups and their identifiers. Individual records stay in this workspace.": "정확도는 정답이 있는 응답, 지연 시간은 측정한 응답을 사용합니다. 보고서에는 모든 그룹과 식별자가 포함됩니다. 개별 기록은 이 작업 공간에 남습니다.",
  "Import decisions": "예측 가져오기",
  "On Docker Desktop, one side writes a store. If Python on your computer already writes this one, import there with DecisionStore.import_file: this page then only reads it.": "Docker Desktop에서는 한쪽만 이 저장소에 기록할 수 있습니다. 내 컴퓨터의 Python이 이미 기록하고 있다면 거기서 DecisionStore.import_file로 가져오세요. 그때 이 화면은 읽기만 합니다.",
  "Python on your computer writes this store, so this page only reads it. Import there with DecisionStore.import_file.": "내 컴퓨터의 Python이 이 저장소에 기록하므로 이 화면은 읽기만 합니다. 거기서 DecisionStore.import_file로 가져오세요.",
  "Choose a UTF-8 CSV or JSONL file up to 64 MiB. Only import data approved for this local store.": "최대 64 MiB의 UTF-8 CSV 또는 JSONL 파일을 선택하세요. 이 로컬 저장소에서 사용을 승인한 데이터만 가져오세요.",
  "Decision file": "예측 파일",
  "File format and limits": "파일 형식 및 제한",
  "CSV requires item_id, question_id and model_served. For binary predictions include p and optionally label (true or false) and latency_ms. JSONL accepts one SDK build_record row per line.": "CSV에는 item_id, question_id, model_served가 필요합니다. 이진 예측은 p를 포함하고 선택적으로 label(true 또는 false)과 latency_ms를 추가하세요. JSONL은 SDK build_record 기록을 한 줄에 하나씩 사용합니다.",
  "For larger files run DecisionStore.import_file in Python. Use an opaque ID for each attempt.": "큰 파일은 Python에서 DecisionStore.import_file을 실행하세요. 시도마다 익명 ID를 사용하세요.",
  "Exact retries are skipped. Missing labels can be filled. Any conflicting or invalid row cancels the entire batch.": "같은 기록은 건너뛰며 누락된 정답을 채울 수 있습니다. 충돌하거나 잘못된 행이 하나라도 있으면 전체 배치를 취소합니다.",
  "Cancel": "취소",
  "Dataset list unavailable. Press Refresh to retry.": "데이터셋 목록을 불러오지 못했습니다. 새로고침하세요.",
  "Choose one dataset above to open its logs.": "데이터셋 하나를 선택하면 로그를 열 수 있습니다.",
  "Metrics, logs, imports and exports are limited to this dataset.": "지표, 로그, 가져오기와 내보내기에 선택한 데이터셋만 사용합니다.",
  "Loading selection…": "선택 항목 불러오는 중…",
  "Reading calls…": "호출 읽는 중…",
  "No matching calls. Try resetting the filters.": "일치하는 호출이 없습니다. 필터를 초기화하세요.",
  "View trace": "트레이스 보기",
  "View call": "호출 보기",
  "Unable to load calls. Try Search again.": "호출을 불러올 수 없습니다. 다시 검색하세요.",
  "Reading steps…": "단계 읽는 중…",
  "Call details": "호출 상세",
  "Standalone call": "단일 호출",
  " calls · ": "건 · 실패 ",
  " failed · In ingestion order": "건 · 수집 순서",
  "Requested ": "요청 모델 ",
  " · Served ": " · 응답 모델 ",
  "Prediction ": "예측 ",
  " · Confidence ": " · 신뢰도 ",
  " · Label ": " · 정답 ",
  "Cannot load this call in the selected dataset.": "선택한 데이터셋에서 이 호출을 불러올 수 없습니다.",
  " of attempts": " (전체 시도 기준)",
  " awaiting labels": "건 정답 대기",
  " group": "개 그룹",
  " groups": "개 그룹",
  "Last write ": "마지막 기록 ",
  " · Revision ": " · 버전 ",
  "Waiting for the first batch": "첫 배치 대기 중",
  "All attempts failed. Check the requested model and error codes.": "모든 시도가 실패했습니다. 요청 모델과 오류 코드를 확인하세요.",
  " of ": " / ",
  "Raw accuracy": "보정 전 정확도",
  " measured": "건 측정",
  " new attempts": "건 추가",
  "Last ": "최근 ",
  " check": "회 확인",
  " checks": "회 확인",
  " · Peak +": " · 최대 +",
  "Checked ": "확인 시각 ",
  " since last check": "건 증가",
  "Baseline recorded": "기준 데이터 기록 완료",
  "Live · 2s": "실시간 · 2초",
  "Paused": "일시 정지",
  "Offline": "오프라인",
  "Cannot refresh. Showing the last successful check. Verify the local server and sign-in.": "새로고침 실패. 마지막으로 확인한 결과입니다. 로컬 서버와 로그인 상태를 확인하세요.",
  "Resume": "재개",
  "Every row must belong to ": "모든 행이 다음 데이터셋에 속해야 합니다. ",
  "Each record uses its own dataset. Omitted CSV datasets use default.": "각 기록의 데이터셋을 사용합니다. CSV에 데이터셋을 생략하면 default를 사용합니다.",
  "Ready to import.": "가져올 준비가 됐습니다.",
  "Choose a non-empty CSV or JSONL up to 64 MiB.": "비어 있지 않은 64 MiB 이하 CSV 또는 JSONL을 선택하세요.",
  "Validating and importing…": "검증 및 가져오는 중…",
  "Import failed.": "가져오기 실패.",
  " added · ": "건 추가 · 정답 ",
  " labels filled · ": "건 보완 · ",
  " unchanged": "건 유지",
  "Connection interrupted. Refresh to check the result. Replaying the file is safe.": "연결이 끊겼습니다. 새로고침해 확인하세요. 같은 파일을 다시 가져와도 됩니다.",
  " calls": "건",
  "(unnamed)": "(이름 없음)",
  "unknown": "미확인",
  "Language": "언어"
};
const tr=key=>language==="ko" && Object.hasOwn(korean,key)?korean[key]:key;
const explicit=new URLSearchParams(location.search).get("lang");
let language=explicit;
if(explicit===null){
  try{language=localStorage.getItem("s1ops:v1:language");}catch{}
  // Nothing chosen before in this browser: its own first language, when that is Korean.
  if(language!=="ko"&&language!=="en")language=/^ko(-|$)/i.test(String((navigator.languages||[])[0]||""))?"ko":"en";
}
const labels=[], messages=new Map();
let paintLogs=null, redrawActivity=null;
function setCopy(id,format){
  messages.set(id,format);
  el(id).textContent=format();
}
const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
while(walker.nextNode()){
  const n=walker.currentNode;
  if(n.parentElement.tagName==="SCRIPT")continue;
  const original=n.data,key=original.trim();
  if(Object.hasOwn(korean,key))labels.push(()=>{n.data=original.replace(key,tr(key));});
}
for(const attr of ["aria-label","placeholder","title"]){
  for(const n of document.querySelectorAll("["+attr+"]")){
    const key=n.getAttribute(attr);
    labels.push(()=>n.setAttribute(attr,tr(key)));
  }
}
const nextTheme=mode=>({system:"light",light:"dark",dark:"system"})[mode]||"system";
let themeMode="system";
try{
  const savedTheme=localStorage.getItem("s1ops:v1:theme");
  if(savedTheme==="light"||savedTheme==="dark")themeMode=savedTheme;
}catch{}
function applyTheme(mode){
  themeMode=mode==="light"||mode==="dark"?mode:"system";
  if(themeMode==="system")delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme=themeMode;
  el("theme").textContent=language==="ko"?"테마 · "+({system:"시스템",light:"라이트 모드",dark:"다크 모드"})[themeMode]:"Theme: "+themeMode;
  try{
    if(themeMode==="system")localStorage.removeItem("s1ops:v1:theme");
    else localStorage.setItem("s1ops:v1:theme",themeMode);
  }catch{}
}
function localize(lang){
  language=document.documentElement.lang=el("language").value=lang==="ko"?"ko":"en";
  document.title=language==="ko"?"s1ops · 실시간 모니터":"s1ops · Live monitor";
  for(const label of labels)label();
  applyTheme(themeMode);
}
localize(language);
