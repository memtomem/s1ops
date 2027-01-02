el("language").onchange=()=>{
  localize(el("language").value);
  try{localStorage.setItem("s1ops:v1:language",language);}catch{}
  const url=new URL(location.href);
  url.searchParams.set("lang",language);
  history.replaceState(history.state,"",url);
  for(const option of el("dataset").options){
    if(!option.value)option.text=tr("All datasets");
    else if(option.hasAttribute("data-unnamed"))option.text=unnamedLabel(option.value);
  }
  el("pause").textContent=tr(active?"Pause":"Resume");
  if(status.key)el("state").textContent=tr(status.key);
  for(const [id,format] of messages)el(id).textContent=format();
  if(current){draw(current);redrawActivity?.();}
  paintLogs?.();
  paintAnalysis();
};
el("theme").onclick=()=>applyTheme(nextTheme(themeMode));
const periodTitle=key=>key==="Previous"?(language==="ko"?"이전 기간":"Previous"):tr(key);
const count = n => n.toLocaleString("en-US");
const rate = (a,b) => b ? (100*a/b).toFixed(1)+"%" : "—";
let page=0, current=null, active=true, busy=false, pending=false, uploading=false, timer;
const samples=[];
const scope = () => el("dataset").value;
const suffix = () => scope() ? "?dataset_id="+scope() : "";
let generation=0, catalogOffset=0, logSeq=0, traceSeq=0, snapshot=null;
let logQuery=null, selectedCall=null, catalogSeq=0, catalogBusy=false, catalogPending=false;
async function getPage(path){
  const response=await fetch("/api/monitor/"+path,{cache:"no-store",signal:AbortSignal.timeout(15000)});
  if(!response.ok)throw Error();
  return response.json();
}
function unnamedLabel(id){
  return tr("(unnamed)")+" · #"+id;
}
async function catalog(offset=0){
  const seq=++catalogSeq;
  catalogBusy=true;
  try{
    const data=await getPage("datasets?offset="+offset);
    if(seq!==catalogSeq)return;
    const chosen=scope(), select=el("dataset");
    const options=[new Option(tr("All datasets"),"")];
    for(const ds of data.items){
      const unnamed=ds.name==null;
      const option=new Option(unnamed?unnamedLabel(ds.id):ds.name+" · #"+ds.id,ds.id);
      // A user may literally name a dataset "(unnamed)". Only translate the fallback.
      option.toggleAttribute("data-unnamed",unnamed);
      options.push(option);
    }
    if(chosen && !options.some(o=>o.value===chosen))options.push(select.selectedOptions[0]);
    select.replaceChildren(...options);
    select.value=chosen;
    catalogOffset=offset;
    el("ds-back").hidden=!offset;
    el("ds-more").hidden=!data.more;
  }catch{
    if(seq===catalogSeq)setCopy("scope-note",()=>tr("Dataset list unavailable. Press Refresh to retry."));
  }finally{
    if(seq===catalogSeq){
      catalogBusy=false;
      if(catalogPending){catalogPending=false;catalog(catalogOffset);}
    }
  }
}
// A refresh waits for a list request that is out, so it never replaces the page someone asked for.
function refreshCatalog(){
  if(catalogBusy)catalogPending=true;else catalog(catalogOffset);
}
el("ds-back").onclick=()=>catalog(Math.max(0,catalogOffset-100));
el("ds-more").onclick=()=>catalog(catalogOffset+100);
const fields=["search","outcome","min-ms","order","period","threshold"];
// A dataset without a name is shown under a translated word. Its filters are kept under the English one in
// either language; the Korean one is read too, for what a tab kept there before.
const storageKey=(word="(unnamed)")=>{
  const option=el("dataset").selectedOptions[0];
  const name=option.hasAttribute("data-unnamed")?word+" · #"+option.value:option.text;
  return "s1ops:analysis:"+location.pathname+":"+scope()+":"+name;
};
function remember(){
  try{
    sessionStorage.setItem(storageKey(),JSON.stringify(fields.map(id=>el(id).value)));
  }catch{}
}
function restoreFilters(){
  try{
    const saved=JSON.parse(sessionStorage.getItem(storageKey())??sessionStorage.getItem(storageKey(korean["(unnamed)"])));
    if(!Array.isArray(saved))return;
    fields.forEach((id,i)=>{
      const field=el(id),value=saved[i];
      if(typeof value!=="string"||value.length>128)return;
      if(field.tagName==="SELECT" && !Array.from(field.options).some(o=>o.value===value))return;
      field.value=value;
      if(!field.validity.valid)field.value="";
    });
  }catch{}
}
el("connect").onclick=()=>{
  el("wizard").hidden=false;
  el("via-file").focus();
};
el("dismiss").onclick=()=>{el("wizard").hidden=true;el("connect").focus();};
for(const source of ["file","sdk"]){
  el("via-"+source).onclick=()=>{
    for(const mode of ["file","sdk"]){
      el("via-"+mode).setAttribute("aria-pressed",String(mode===source));
      el("guide-"+mode).hidden=mode!==source;
    }
  };
}
el("pick").onclick=()=>el("open").click();
el("example").onclick=()=>el("sample").click();
el("recheck").onclick=async()=>{await catalog(0);el("dataset").focus();};
el("finish").onclick=()=>{
  if(!scope()){el("inspect").click();return;}
  el("wizard").hidden=true;
  toggleLogs(true);
};
let analysis=null, baseQuery=null, drill=null, following=false, refreshing=false, lastAnalysis=0;
function follow(value){
  following=value;
  el("follow").setAttribute("aria-pressed",String(value));
}
el("follow").onclick=()=>{
  follow(!following);
  if(following)analyze();
};
el("calls").oninput=()=>follow(false);
async function updateAnalysis(){
  if(!following || !analysis || refreshing || !active || document.hidden || el("trace").open)return;
  const age=Date.now()-lastAnalysis;
  if(age<5000 || (analysis.revision===current.revision && (!analysis.previous || age<60000)))return;
  const ticket=logSeq;
  const params=new URLSearchParams(baseQuery);
  params.delete("slowest");
  params.set("seconds",el("period").value);
  params.set("threshold",el("threshold").value);
  refreshing=true;
  try{
    const data=await getPage("analysis?"+params);
    if(ticket!==logSeq || !following || !active || el("trace").open)return;
    lastAnalysis=Date.now();
    analysis=data;
    paintAnalysis();
    displayPeriod();
  }catch{
    if(ticket===logSeq)el("analysis-status").textContent=tr("Analysis unavailable. Retry search.");
  }finally{refreshing=false;}
}
function analysisStatus(){
  if(!analysis)return;
  const stale=current && current.revision>analysis.revision;
  const summary=(stale?tr("New data available. Search to refresh.")+" ":"")+
    (analysis.unknown?tr(analysis.previous?"Excluded without ingestion time":"No ingestion time")+" · "+count(analysis.unknown):"");
  if(el("analysis-status").textContent!==summary)el("analysis-status").textContent=summary;
}
function rangeName(bucket){
  if(bucket===-1)return tr("Failures");
  return bucket*10+(bucket===9?"–":"–<")+(bucket+1)*10+"%";
}
function showSlice(){
  el("unslice").hidden=!drill;
  el("slice").textContent=drill?periodTitle(drill.title)+" · "+rangeName(drill.bucket):"";
}
function displayPeriod(period=analysis.current,bucket=null){
  logQuery=new URLSearchParams(baseQuery);
  if(period.start!==null){
    logQuery.set("start",period.start);
    logQuery.set("end",period.end);
  }
  if(bucket!==null)logQuery.set("bucket",bucket);
  snapshot=analysis.through;
  showSlice();
  searchCalls(0);
}
el("unslice").onclick=()=>{drill=null;displayPeriod();};
function paintAnalysis(){
  if(!analysis)return;
  analysisStatus();
  showSlice();
  const panel=el("comparison");
  panel.replaceChildren();
  const {current:now,previous:prior}=analysis;
  const scale=Math.max(1,...now.bins.concat(prior?.bins||[]).map(b=>b.calls));
  for(const [title,period] of [["Current",now],["Previous",prior]]){
    if(!period)continue;
    const block=node("div","","period-card");
    const stamp=t=>new Date(t*1000).toLocaleString(language==="ko"?"ko-KR":"en-US");
    block.append(node("h3",prior?periodTitle(title):tr("All time")));
    if(prior)block.append(node("small",stamp(period.start)+" → "+stamp(period.end)));
    const failures=period.bins.find(b=>b.bucket===-1)?.calls||0;
    block.append(node("p",tr("Calls")+" "+count(period.calls)+" · "+tr("Failure rate")+" "+rate(failures,period.calls)));
    block.append(node("strong",tr("Accuracy")+" "+rate(period.correct,period.labeled)+" ("+count(period.correct)+"/"+count(period.labeled)+")"));
    if(period===now && prior?.labeled && now.labeled){
      const delta=100*(now.correct/now.labeled-prior.correct/prior.labeled);
      block.append(node("span"," · "+tr("Change")+" "+(delta>0?"+":"")+delta.toFixed(1)+(language==="ko"?"%p":" pp")));
    }
    block.append(node("p",tr("Accepted")+" "+rate(period.accepted,period.calls)+" · "+tr("Errors / labeled accepted")+" "+count(period.mistakes)+"/"+count(period.reviewed)));
    if(!period.calls)block.append(node("p",tr("No matching calls")));
    else block.append(node("small",tr("Confidence")+" · "+tr("Calls")));
    for(const b of period.bins){
      const btn=node("button","","bin");
      const bar=document.createElement("progress");
      bar.max=scale;bar.value=b.calls;bar.setAttribute("aria-hidden","true");
      btn.append(node("span",rangeName(b.bucket)),bar,node("span",count(b.calls)));
      btn.onclick=()=>{
        follow(false);
        drill={title,bucket:b.bucket};
        displayPeriod(period,b.bucket);
        el("unslice").focus();
      };
      block.append(btn);
    }
    panel.append(block);
  }
}
async function analyze(){
  if(!scope()||!el("min-ms").reportValidity())return;
  remember();
  const query=new URLSearchParams({dataset_id:scope(),search:el("search").value,failed:el("outcome").value==="failed"});
  if(el("min-ms").value!=="")query.set("min_ms",el("min-ms").value);
  const params=new URLSearchParams(query);
  params.set("seconds",el("period").value);
  params.set("threshold",el("threshold").value);
  query.set("slowest",el("order").value==="slow");
  clearLogs(false);
  const seq=logSeq;
  el("analysis-status").textContent=tr("Computing…");
  try{
    const data=await getPage("analysis?"+params);
    if(seq!==logSeq)return;
    analysis=data;
    lastAnalysis=Date.now();
    baseQuery=query;
    paintAnalysis();
    displayPeriod();
  }catch{
    if(seq===logSeq)el("analysis-status").textContent=tr("Analysis unavailable. Retry search.");
  }
}
function clearLogs(reset=true){
  analysis=baseQuery=drill=null;
  showSlice();
  el("comparison").replaceChildren();
  el("analysis-status").textContent="";
  el("log-prev").disabled=el("log-next").disabled=true;
  ++logSeq;
  ++traceSeq;
  el("trace").close();
  el("steps").replaceChildren();
  el("trace-summary").textContent="";
  el("log-rows").replaceChildren();
  setCopy("log-status",()=>"");
  if(reset){
    follow(false);
    for(const id of ["search","outcome","min-ms"])el(id).value="";
    el("order").value="new";
    el("period").value="0";
    el("threshold").value="0.8";
  }
  paintLogs=null;
  snapshot=logQuery=selectedCall=null;
}
function toggleLogs(open){
  clearLogs();
  el("calls").hidden=!open;
  el("inspect").setAttribute("aria-expanded",String(open));
  if(open){restoreFilters();analyze();el("search").focus();}else el("inspect").focus();
}
el("inspect").onclick=()=>{
  if(!scope()){
    setCopy("scope-note",()=>tr("Choose one dataset above to open its logs."));
    el("dataset").focus();
    return;
  }
  toggleLogs(el("calls").hidden);
};
el("close-logs").onclick=()=>toggleLogs(false);
el("dataset").onchange=()=>{
  ++generation;
  const open=!!scope()&&!el("calls").hidden;
  clearLogs();
  el("calls").hidden=!open;
  el("inspect").setAttribute("aria-expanded",String(open));
  if(open){restoreFilters();analyze();}
  setCopy("scope-note",()=>scope()?tr("Metrics, logs, imports and exports are limited to this dataset."):tr("Select a dataset to investigate calls and traces."));
  for(const a of document.querySelectorAll("a[download]"))a.search=suffix();
  el("overview").hidden=true;
  el("rows").replaceChildren();
  setCopy("result",()=>"");setCopy("error",()=>"");
  setCopy("updated",()=>tr("Loading selection…"));
  page=0;current=null;samples.length=0;
  check(0,true);
};
function node(tag,text,cls=""){
  const n=document.createElement(tag);
  n.textContent=text;n.className=cls;
  return n;
}
async function searchCalls(offset){
  if(!logQuery)return;
  const seq=++logSeq;
  const params=new URLSearchParams(logQuery);
  params.set("offset",offset);
  if(snapshot!==null)params.set("through",snapshot);
  paintLogs=null;
  const list=el("log-rows");
  list.replaceChildren();
  setCopy("log-status",()=>tr("Reading calls…"));
  el("log-prev").disabled=el("log-next").disabled=true;
  try{
    const data=await getPage("logs?"+params);
    if(seq!==logSeq)return;
    snapshot=data.through;
    setCopy("log-status",()=>data.total?(offset+1)+"–"+(offset+data.rows.length)+tr(" of ")+count(data.total)+tr(" calls"):tr("No matching calls. Try resetting the filters."));
    paintLogs=()=>{
      list.replaceChildren();
      for(const r of data.rows){
        const row=node("div","","call");
        const item=node("div",r.item_id);
        item.append(node("small",r.model+(r.trace_id?" · "+r.trace_id:"")));
        const action=node("button",r.trace_id?tr("View trace"):tr("View call"));
        action.onclick=()=>openTrace(r.id);
        row.append(item,node("span",r.error_code||tr("Answered"),r.error_code?"warn":""),
                   node("span",r.latency===null?"—":count(r.latency)+" ms"),action);
        list.append(row);
      }
    };
    paintLogs();
    el("log-prev").disabled=!offset;
    el("log-next").disabled=offset+25>=data.total;
    el("log-prev").onclick=()=>searchCalls(offset-25);
    el("log-next").onclick=()=>{follow(false);searchCalls(offset+25);};
  }catch{
    if(seq===logSeq)setCopy("log-status",()=>tr("Unable to load calls. Try Search again."));
  }
}
el("apply").onclick=el("period").onchange=el("threshold").onchange=analyze;
el("reset-log").onclick=()=>{clearLogs();analyze();};
el("calls").onkeydown=e=>{if(e.key==="Enter" && e.target.tagName==="INPUT")analyze();};
el("trace-close").onclick=()=>el("trace").close();
el("trace").onclose=()=>{++traceSeq;};
async function openTrace(id,offset=0){
  const seq=++traceSeq;
  selectedCall=id;
  el("steps").replaceChildren();
  el("trace-prev").disabled=el("trace-next").disabled=true;
  el("trace-summary").textContent=tr("Reading steps…");
  if(!el("trace").open)el("trace").showModal();
  try{
    const data=await getPage("trace/"+id+suffix()+"&offset="+offset);
    if(seq!==traceSeq)return;
    el("trace-title").textContent=data.trace_id?tr("Trace details"):tr("Call details");
    el("trace-summary").textContent=(data.trace_id||tr("Standalone call"))+" · "+data.total+tr(" calls · ")+data.failed+tr(" failed · In ingestion order");
    el("steps").start=offset+1;
    for(const r of data.steps){
      const step=node("li","",r.id===selectedCall?"selected":"");
      step.append(node("strong",r.item_id+" · "+r.question_id),
        node("p",tr("Requested ")+r.model_requested+tr(" · Served ")+(r.model_served??"—")));
      const answer=r.p!==undefined?"p = "+r.p:tr("Prediction ")+(r.choice??r.score)+tr(" · Confidence ")+r.confidence;
      step.append(node("p",r.error_code||answer+tr(" · Label ")+(r.label??tr("unknown"))+
        (r.latency_ms!==undefined?" · "+count(r.latency_ms)+" ms":""),r.error_code?"warn":""));
      el("steps").append(step);
    }
    el("trace-prev").disabled=!offset;
    el("trace-next").disabled=offset+25>=data.total;
    el("trace-prev").onclick=()=>openTrace(id,offset-25);
    el("trace-next").onclick=()=>openTrace(id,offset+25);
  }catch{
    if(seq===traceSeq)el("trace-summary").textContent=tr("Cannot load this call in the selected dataset.");
  }
}

function draw(data){
  const answered=data.attempted-data.failed;
  el("attempted").textContent=count(data.attempted);
  el("answered").textContent=count(answered);
  el("failed").textContent=count(data.failed);
  el("failed").className=data.failed?"warn":"";
  el("failrate").textContent=rate(data.failed,data.attempted)+tr(" of attempts");
  el("coverage").textContent=rate(data.labeled,answered);
  el("waiting").textContent=count(answered-data.labeled)+tr(" awaiting labels");
  el("groups").textContent=count(data.groups_count)+(data.groups_count===1?tr(" group"):tr(" groups"));
  el("version").textContent=data.version?"v"+data.version:"";
  el("updated").textContent=data.updated_at?tr("Last write ")+new Date(data.updated_at).toLocaleString(language==="ko"?"ko-KR":"en-US")+tr(" · Revision ")+data.revision:tr("Waiting for the first batch");
  el("empty").hidden=!!data.groups_count;
  el("empty").querySelector("strong").textContent=data.failed?tr("All attempts failed. Check the requested model and error codes."):tr("Start with a CSV or JSONL file");
  el("table").hidden=!data.groups_count;
  el("pager").hidden=!data.groups_count;
  el("range").textContent=(page*25+1)+"–"+(page*25+data.groups.length)+tr(" of ")+count(data.groups_count)+tr(" groups");
  el("rows").replaceChildren();
  for(const g of data.groups){
    const row=el("rows").insertRow();
    const name=row.insertCell();
    name.textContent=g.model_served;
    const sub=document.createElement("small");
    sub.textContent=g.question_id+" · "+g.primitive+("dataset" in g?" · "+(g.dataset??tr("(unnamed)")):"");
    name.append(sub);
    row.insertCell().textContent=count(g.answered);
    row.insertCell().textContent=count(g.labeled);
    const accuracy=row.insertCell();
    if(g.accuracy!==null){
      const meter=document.createElement("meter");
      meter.value=g.accuracy;
      meter.setAttribute("aria-label",tr("Raw accuracy"));
      accuracy.append(meter);
    }
    accuracy.append(rate(g.correct,g.labeled));
    const latency=row.insertCell();
    latency.textContent=g.p95_ms===null?"—":count(g.p95_ms)+" ms";
    const measured=document.createElement("small");
    measured.textContent=count(g.measured)+tr(" measured");
    latency.append(measured);
    row.setAttribute("role","row");
    for(const cell of row.cells){
      cell.setAttribute("role","cell");
      if(cell.cellIndex)cell.dataset.label=el("table").querySelectorAll("th")[cell.cellIndex].textContent;
    }
  }
}
function plot(data){
  const delta=current?data.attempted-current.attempted:0;
  samples.push(Math.max(0,delta));
  if(samples.length>30)samples.shift();
  const checked=new Date(), baseline=!current;
  redrawActivity=()=>{
    const max=Math.max(...samples,1);
    const chart=el("activity");
    chart.replaceChildren();
    for(const value of Array(30-samples.length).fill(0).concat(samples)){
      const bar=document.createElement("span");
      bar.style.height=(100*value/max)+"%";
      bar.className=value?"":"zero";
      bar.title=count(value)+tr(" new attempts");
      chart.append(bar);
    }
    el("history").textContent=tr("Last ")+samples.length+(samples.length===1?tr(" check"):tr(" checks"))+tr(" · Peak +")+count(Math.max(...samples));
    el("last").textContent=tr("Checked ")+checked.toLocaleTimeString(language==="ko"?"ko-KR":"en-US");
    el("delta").textContent=!baseline?"+"+count(delta)+tr(" since last check"):tr("Baseline recorded");
  };
  redrawActivity();
}
function status(text,style=""){
  status.key=text;
  el("state").textContent=tr(text);
  el("state").className="push "+style;
}
function schedule(){
  clearTimeout(timer);
  if(active && !document.hidden)timer=setTimeout(()=>check(),2000);
}
async function check(target=page,force=false){
  if(busy){pending=true;return;}
  busy=true;
  clearTimeout(timer);
  el("prev").disabled=el("next").disabled=true;
  const ticket=generation;
  const query=new URLSearchParams({offset:target*25});
  if(scope())query.set("dataset_id",scope());
  if(current && target===page && !force)query.set("since",current.revision);
  try{
    const response=await fetch("/api/monitor?"+query,{cache:"no-store",signal:AbortSignal.timeout(15000)});
    if(!response.ok)throw Error();
    const data=response.status===204?current:await response.json();
    if(ticket!==generation)return;
    if(response.status!==204){
      page=target;draw(data);
      el("overview").hidden=false;
      if(!scope() || force)refreshCatalog();
    }
    plot(data);
    current=data;
    analysisStatus();
    updateAnalysis();
    setCopy("error",()=>"");
    if(active)status("Live · 2s");else status("Paused","idle");
  }catch{
    if(ticket!==generation)return;
    status("Offline","warn");
    setCopy("error",()=>tr("Cannot refresh. Showing the last successful check. Verify the local server and sign-in."));
  }finally{
    busy=false;
    el("prev").disabled=page===0;
    el("next").disabled=!current || (page+1)*25>=current.groups_count;
    if(pending){pending=false;check(page,true);}else schedule();
  }
}
el("prev").onclick=()=>check(page-1);
el("next").onclick=()=>check(page+1);
el("refresh").onclick=()=>check(page,true);
el("pause").onclick=()=>{
  active=!active;
  el("pause").textContent=active?tr("Pause"):tr("Resume");
  clearTimeout(timer);
  if(active)check(page,true);else status("Paused","idle");
};
document.addEventListener("visibilitychange",()=>{
  clearTimeout(timer);
  if(active && !document.hidden)check(page,true);
});
el("template").onclick=el("sample").onclick=()=>{
  const csv=["item_id,model_served,question_id,p,label,latency_ms"];
  for(let i=0;i<40;i++)csv.push(["sample-"+i,"demo-v1","demo-refund",i%2?0.8:0.2,Number(!!(i%2)!==(i%5===0)),30+i].join(","));
  const link=document.createElement("a");
  link.download="sample-decisions.csv";
  link.href=URL.createObjectURL(new Blob([csv.join("\n")],{type:"text/csv"}));
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
const dialog=el("dialog"),file=el("file");
el("open").onclick=()=>{
  file.value="";
  el("message").textContent="";
  el("submit").disabled=true;
  el("target").textContent=scope()?tr("Every row must belong to ")+el("dataset").selectedOptions[0].text+".":tr("Each record uses its own dataset. Omitted CSV datasets use default.");
  dialog.showModal();
};
el("close").onclick=()=>dialog.close();
dialog.oncancel=e=>{if(uploading)e.preventDefault();};
file.onchange=()=>{
  const f=file.files[0];
  const ok=f && /\.(csv|jsonl)$/i.test(f.name) && f.size>0 && f.size<=64*1024*1024;
  el("message").textContent=ok?tr("Ready to import."):tr("Choose a non-empty CSV or JSONL up to 64 MiB.");
  el("submit").disabled=!ok;
};
el("submit").onclick=async ()=>{
  const f=file.files[0];
  if(!f || uploading)return;
  uploading=true;
  el("submit").disabled=el("close").disabled=file.disabled=true;
  el("message").textContent=tr("Validating and importing…");
  setCopy("result",()=>"");
  try{
    const response=await fetch("/api/monitor/import/"+f.name.split(".").pop().toLowerCase()+suffix(),{
      method:"POST",headers:{"Content-Type":"application/octet-stream"},body:f
    });
    const data=await response.json();
    if(!response.ok){
      el("message").textContent=typeof data.detail==="string"?tr(data.detail):tr("Import failed.");
      return;
    }
    dialog.close();
    setCopy("result",()=>count(data.inserted)+tr(" added · ")+count(data.labels_filled)+tr(" labels filled · ")+count(data.unchanged)+tr(" unchanged"));
    check(page,true);
  }catch{
    el("message").textContent=tr("Connection interrupted. Refresh to check the result. Replaying the file is safe.");
  }finally{
    uploading=false;
    el("submit").disabled=el("close").disabled=file.disabled=false;
  }
};
check();
