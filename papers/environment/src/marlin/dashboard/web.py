"""The dashboard's single-page web UI.

One self-contained HTML string — no CDNs, no build step — served by
:mod:`marlin.dashboard.server`.  Vanilla JS renders three views from the
JSON API: a training-run overview (curriculum stage chains), a stage detail with an
interactive training curve (click an evaluation point to load that
checkpoint's episodes), and an environment panel that names the acoustic
propagation setting and shows the rendered environment figure.
"""

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MARLIN training dashboard</title>
<style>
:root{
  --bg:#0b0e13;--panel:#12161f;--panel2:#171c27;--line:rgba(148,163,184,.16);
  --text:#e5eaf2;--dim:#8b96a8;--acc:#38bdf8;--good:#22c55e;--warn:#f59e0b;
  --bad:#ef4444;--start:#84cc16;--ret:#f59e0b;--target:#a78bfa;
  color-scheme:dark;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
  font:14px/1.5 -apple-system,"SF Pro Text",Segoe UI,Roboto,sans-serif}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
a{color:var(--acc);text-decoration:none}
header{position:sticky;top:0;z-index:5;display:flex;align-items:center;
  gap:1rem;padding:.7rem 1.2rem;background:rgba(11,14,19,.85);
  backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
header h1{font-size:1rem;margin:0;letter-spacing:.04em;font-weight:700}
header h1 span{color:var(--acc)}
#counts{display:flex;gap:.4rem;flex-wrap:wrap}
.chip{font-size:.72rem;font-weight:600;padding:.15rem .55rem;
  border-radius:999px;border:1px solid var(--line);color:var(--dim)}
.chip b{color:var(--text)}
#filter{margin-left:auto;background:var(--panel);border:1px solid var(--line);
  color:var(--text);border-radius:8px;padding:.35rem .7rem;width:200px;
  outline:none}
#filter:focus{border-color:var(--acc)}
#stamp{font-size:.72rem;color:var(--dim)}
main{padding:1.1rem 1.2rem 3rem;max-width:1180px;margin:0 auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  padding:.9rem 1.05rem;margin-bottom:.8rem;transition:border-color .15s}
.card.click:hover{border-color:var(--acc);cursor:pointer}
.rowh{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
.tag{font-size:.66rem;font-weight:700;letter-spacing:.07em;
  padding:.18rem .55rem;border-radius:999px;color:#08111c}
.t-running{background:var(--acc)} .t-start{background:var(--start)}
.t-done{background:var(--good)} .t-stale{background:var(--warn)}
.t-error{background:var(--bad)}
.name{font-weight:700}
.prop{font-size:.7rem;color:var(--dim);border:1px solid var(--line);
  border-radius:6px;padding:.1rem .45rem}
.chain{display:flex;gap:.3rem;flex-wrap:wrap;margin:.55rem 0 .2rem}
.stagepill{font-size:.7rem;padding:.16rem .5rem;border-radius:6px;
  border:1px solid var(--line);color:var(--dim);display:flex;gap:.3rem;
  align-items:center}
.stagepill.on{border-color:var(--acc);color:var(--text)}
.stagepill.ok{color:var(--good);border-color:rgba(34,197,94,.4)}
.stagepill.bad{color:var(--bad);border-color:rgba(239,68,68,.4)}
.bar{position:relative;height:7px;border-radius:999px;
  background:rgba(148,163,184,.15);overflow:hidden;margin:.5rem 0}
.bar>i{position:absolute;inset:0 auto 0 0;background:var(--acc);
  border-radius:999px;transition:width .6s}
.done .bar>i{background:var(--good)} .stale .bar>i{background:var(--warn)}
.grid{display:grid;gap:.1rem .9rem;font-size:.8rem;
  grid-template-columns:repeat(auto-fit,minmax(140px,1fr))}
.k{color:var(--dim)}
.mini{margin-top:.45rem;opacity:.9}
button,.btn{background:var(--panel2);border:1px solid var(--line);
  color:var(--text);border-radius:8px;padding:.35rem .8rem;cursor:pointer;
  font-size:.8rem}
button:hover,.btn:hover{border-color:var(--acc)}
.seg{display:inline-flex;flex-wrap:wrap;border:1px solid var(--line);
  border-radius:8px;overflow:hidden}
.seg button{border:0;border-radius:0;background:transparent}
.seg button.on{background:var(--acc);color:#08111c;font-weight:700}
#detail .banner{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;
  margin-bottom:.6rem}
svg text{fill:var(--dim);font-size:10px;font-family:ui-monospace,Menlo,monospace}
.axis line,.axis path{stroke:var(--line)}
.hint{color:var(--dim);font-size:.78rem}
.split{display:grid;grid-template-columns:minmax(340px,1fr) minmax(300px,.9fr);
  gap:.9rem}
@media(max-width:900px){.split{grid-template-columns:1fr}}
.eplist{display:flex;flex-direction:column;gap:.35rem;max-height:430px;
  overflow-y:auto}
.eprow{display:flex;gap:.6rem;align-items:center;padding:.35rem .55rem;
  border:1px solid var(--line);border-radius:8px;cursor:pointer;
  font-size:.78rem}
.eprow:hover,.eprow.on{border-color:var(--acc)}
.dot{width:9px;height:9px;border-radius:50%;flex:none}
.envimg{width:100%;border-radius:10px;border:1px solid var(--line);
  margin-top:.6rem;background:#fff}
.cmd{display:flex;gap:.5rem;align-items:center;margin-top:.5rem}
.cmd code{flex:1;background:var(--panel2);border:1px solid var(--line);
  border-radius:8px;padding:.45rem .6rem;font-size:.72rem;overflow-x:auto;
  white-space:nowrap}
.spin{display:inline-block;width:14px;height:14px;border:2px solid var(--line);
  border-top-color:var(--acc);border-radius:50%;
  animation:sp .8s linear infinite;vertical-align:-2px}
@keyframes sp{to{transform:rotate(360deg)}}
.provenance{font-size:.7rem;color:var(--dim)}
.legend{display:flex;flex-wrap:wrap;gap:.4rem .95rem;align-items:center;
  margin:.15rem 0 .4rem;font-size:.75rem;color:var(--dim)}
.legend .it{display:inline-flex;align-items:center;gap:.35rem}
.legend svg{display:block}
h2{font-size:.92rem;margin:.4rem 0 .5rem}
h3{font-size:.8rem;margin:.6rem 0 .35rem;color:var(--dim);
  text-transform:uppercase;letter-spacing:.06em}
</style></head><body>
<header>
  <h1>MARLIN <span>training dashboard</span></h1>
  <div id="counts"></div>
  <input id="filter" placeholder="filter runs…">
  <div id="stamp"></div>
</header>
<main>
  <div id="overview"></div>
  <div id="detail" style="display:none"></div>
</main>
<script>
"use strict";
const $=(s,el)=>(el||document).querySelector(s);
const fmtSteps=n=>n>=1e9?(n/1e9).toFixed(2)+"G":n>=1e6?(n/1e6).toFixed(1)+"M"
  :n>=1e3?(n/1e3).toFixed(0)+"k":(n|0)+"";
const fmtDur=s=>{if(!isFinite(s)||s<0)return"–";s|=0;
  const d=s/86400|0,h=s%86400/3600|0,m=s%3600/60|0;
  return d?d+"d "+h+"h":h?h+"h "+String(m).padStart(2,"0")+"m":m+"m";};
const pc=v=>v==null?"–":(100*v).toFixed(0)+"%";
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",
  ">":"&gt;",'"':"&quot;"}[c]));
let RUNS=[],FILTER="",CURRENT=null,XAXIS="steps",TIMER=null;

/* ── overview ─────────────────────────────────────────────────────── */
async function loadOverview(){
  try{
    const r=await fetch("/api/overview");const j=await r.json();
    RUNS=j.runs;$("#stamp").textContent=new Date().toLocaleTimeString();
    renderOverview();
  }catch(e){$("#overview").innerHTML=
    '<p class="hint">API unreachable: '+esc(e)+'</p>';}
}
function renderOverview(){
  const el=$("#overview");
  const counts={};let shown=0;
  for(const a of RUNS)counts[a.status]=(counts[a.status]||0)+1;
  $("#counts").innerHTML=["running","start","done","stale","error"]
    .filter(k=>counts[k])
    .map(k=>`<span class="chip"><b>${counts[k]}</b> ${k}</span>`).join("");
  const frag=[];
  for(const a of RUNS){
    if(FILTER&&!a.label.toLowerCase().includes(FILTER))continue;
    shown++;
    const cur=a.current||{};
    const chain=a.stages.map(s=>{
      const cls=s.status==="done"?(s.promoted?"ok":"")
        :["running","start"].includes(s.status)?"on"
        :s.status==="error"?"bad":"";
      const mark=s.status==="done"?(s.promoted?"✓":"■")
        :["running","start"].includes(s.status)?"▶":"…";
      return `<span class="stagepill ${cls}" title="${esc(s.stage)}">`
        +`${mark} ${esc(s.stage_name)}</span>`;}).join("");
    const pctv=cur.budget?100*cur.steps/cur.budget:0;
    frag.push(`<div class="card click ${a.status}" data-run="${esc(a.label)}">
      <div class="rowh"><span class="tag t-${a.status}">${a.status.toUpperCase()}</span>
        <span class="name">${esc(a.label)}</span>
        ${cur.propagation?`<span class="prop">${esc(cur.propagation)}</span>`:""}
      </div>
      <div class="chain">${chain}</div>
      <div class="bar"><i style="width:${Math.min(100,pctv).toFixed(1)}%"></i></div>
      <div class="grid">
        <div><span class="k">stage</span> ${esc(cur.stage_name||"–")}
          ${fmtSteps(cur.steps||0)}/${fmtSteps(cur.budget||0)}${
          cur.live_source?` <span class="k">(live${
          cur.live_source==="log"?", from log":""})</span>`:""}</div>
        <div><span class="k">success</span> ${pc(cur.success)}
          <span class="k">best</span> ${pc(cur.best)}</div>
        <div><span class="k">run steps</span> ${fmtSteps(a.total_steps)}</div>
        <div><span class="k">run time</span> ${fmtDur(a.total_elapsed_s)}</div>
        <div><span class="k">rate</span> ${cur.steps_per_s
          ?fmtSteps(cur.steps_per_s*3600)+"/h"
          :cur.live_rate?fmtSteps(cur.live_rate*3600)+"/h"
          :"–"}
          ${cur.eta_s?`<span class="k">ETA</span> ${fmtDur(cur.eta_s)}`
          :cur.live_rate&&cur.budget?`<span class="k">ETA</span> ${
            fmtDur((cur.budget-(cur.live_steps||0))/cur.live_rate)}`:""}</div>
      </div></div>`);
  }
  el.innerHTML=frag.join("")||'<p class="hint">No runs match.</p>';
  el.querySelectorAll(".card").forEach(c=>c.onclick=
    ()=>openRun(c.dataset.run));
}

/* ── detail ───────────────────────────────────────────────────────── */
async function openRun(label,stageIdx){
  const run=RUNS.find(a=>a.label===label);if(!run)return;
  CURRENT={label,stage:stageIdx??run.stages.indexOf(
    run.stages.find(s=>["running","start"].includes(s.status))
    ??run.stages[run.stages.length-1])};
  if(CURRENT.stage<0)CURRENT.stage=run.stages.length-1;
  $("#overview").style.display="none";
  const d=$("#detail");d.style.display="";
  d.innerHTML='<p class="hint"><span class="spin"></span> loading…</p>';
  const stage=run.stages[CURRENT.stage];
  const r=await fetch("/api/run?path="+encodeURIComponent(stage.path));
  const j=await r.json();
  renderDetail(run,stage,j);
  history.replaceState(null,"","#"+encodeURIComponent(label));
}
function backToOverview(){
  CURRENT=null;$("#detail").style.display="none";
  $("#overview").style.display="";history.replaceState(null,"","#");
  loadOverview();
}
function renderDetail(run,stage,data){
  const d=$("#detail");
  const tabs=run.stages.map((s,i)=>`<button class="${i===CURRENT.stage?"on":""}"
    data-i="${i}">${esc(s.stage_name)}</button>`).join("");
  d.innerHTML=`
   <div class="banner">
     <button id="back">← all runs</button>
     <span class="tag t-${stage.status}">${stage.status.toUpperCase()}</span>
     <span class="name">${esc(run.label)}</span>
     <span class="seg" id="stagetabs">${tabs}</span>
   </div>
   <div class="card">
     <div class="rowh">
       <span class="prop">${esc(data.env&&data.env.propagation||stage.propagation||"propagation: unknown")}</span>
       <span class="hint">promotion: Wilson LCB95 ≥ threshold${
         stage.promoted_step?` — passed at ${fmtSteps(stage.promoted_step)} steps`:""}</span>
       <span class="seg" style="margin-left:auto">
         <button id="ax-steps" class="${XAXIS==="steps"?"on":""}">steps</button>
         <button id="ax-hours" class="${XAXIS==="hours"?"on":""}">wall-clock</button>
       </span>
     </div>
     <div id="chart"></div>
     <p class="hint">Click an evaluation point to view the episodes
       recorded (or rolled out) at that stage of training.</p>
   </div>
   <div class="card" id="epcard" style="display:none">
     <h2 id="eptitle"></h2>
     <div class="split">
       <div><svg id="epsvg" viewBox="0 0 460 460" width="100%"></svg></div>
       <div>
         <div id="eplist" class="eplist"></div>
         <div id="epmeta" class="hint" style="margin-top:.5rem"></div>
       </div>
     </div>
   </div>
   <div class="card">
     <h2>Environment</h2>
     <div class="grid" id="envgrid"></div>
     <img class="envimg" id="envimg" alt="environment figure"
       style="display:none">
     <div id="envmsg" class="hint"></div>
     <h3>Run control</h3>
     <div class="rowh">
       <span class="hint" id="livestate">${
         data.live_pids&&data.live_pids.length
         ?`live process: PID ${data.live_pids.join(", ")}`
         :"no live process for this run"}</span>
       <button id="stopbtn" ${data.live_pids&&data.live_pids.length?"":"disabled"}
         style="border-color:rgba(239,68,68,.5)">⏹ stop run</button>
       <button id="restartbtn">⟳ restart run</button>
     </div>
     <div id="ctlmsg" class="hint" style="margin:.35rem 0 0"></div>
     <h3>Relaunch line (same model)</h3>
     <div class="cmd"><code id="restart">${esc(data.restart||"")}</code>
       <button id="copy">copy</button></div>
     <p class="hint">Completed stages are skip-loaded and the current
       stage resumes from its latest checkpoint, so restarting (button or
       line) continues the same model.</p>
   </div>`;
  $("#back").onclick=backToOverview;
  $("#stagetabs").querySelectorAll("button").forEach(b=>
    b.onclick=()=>openRun(run.label,+b.dataset.i));
  $("#ax-steps").onclick=()=>{XAXIS="steps";renderDetail(run,stage,data);};
  $("#ax-hours").onclick=()=>{XAXIS="hours";renderDetail(run,stage,data);};
  $("#copy").onclick=()=>navigator.clipboard.writeText(
    $("#restart").textContent);
  const ctl=async(route,confirmMsg)=>{
    if(!confirm(confirmMsg))return;
    $("#ctlmsg").innerHTML='<span class="spin"></span> working…';
    let j;
    try{
      const r=await fetch(route,{method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({path:stage.path})});
      j=await r.json();
    }catch(e){j={error:String(e)};}
    $("#ctlmsg").textContent=j.error?("error: "+j.error)
      :(j.message||JSON.stringify(j));
    setTimeout(()=>openRun(run.label,CURRENT.stage),2500);
  };
  $("#stopbtn").onclick=()=>ctl("/api/kill",
    `Stop the training process for ${run.label}?\n\nTraining can be `
    +`resumed later from its latest checkpoint.`);
  $("#restartbtn").onclick=()=>ctl("/api/restart",
    `Restart ${run.label}?\n\nAny live process is stopped first; the run `
    +`relaunches and resumes the same model from completed stages and `
    +`the latest checkpoint.`);
  drawChart($("#chart"),data,stage);
  renderEnv(data,stage);
}
function renderEnv(data,stage){
  const g=$("#envgrid"),env=data.env||{};
  if(env.error){$("#envmsg").textContent=env.error;return;}
  const o=env.ocean||{},s=env.source||{},p=env.platform||{};
  const rows=[["ocean",`${o.type||"–"}${o.mismatch_scale!=null
      ?` (λ=${o.mismatch_scale})`:""}`],
    ["domain",`${o.domain_km?o.domain_km.join("×")+" km":"–"}, seabed ${
      o.seabed_m??"real"} m`],
    ["sound speed",o.sound_speed||"–"],
    ["source",`${s.frequency_hz??"–"} Hz, ${s.level_db??"–"} dB, ${
      esc(s.position||"–")}`],
    ["platform",`${esc(p.position||"–")}, ${p.speed_ms??"–"} m/s, battery ${
      p.battery_h??"–"} h`],
    ["actions",p.n_actions??"–"],
    ["sensor",`threshold ${p.sensor_threshold_db??"–"} dB, noise ${
      env.noise_db??"–"} dB`],
    ["capture",`${env.capture_radius_km??"–"} km, Δt ${
      env.time_step_s??"–"} s`]];
  g.innerHTML=rows.map(([k,v])=>
    `<div><span class="k">${k}</span> ${v}</div>`).join("");
  const img=$("#envimg");
  img.src="/api/envfig?path="+encodeURIComponent(stage.path);
  img.onload=()=>{img.style.display="";$("#envmsg").textContent="";};
  img.onerror=()=>{$("#envmsg").textContent=
    "environment figure renders on first request — retrying…";
    setTimeout(()=>{img.src=img.src.split("&")[0]+"&t="+Date.now();},4000);};
}

/* ── chart ────────────────────────────────────────────────────────── */
function drawChart(el,data,stage){
  const s=data.series||{};const n=(s.success||[]).length;
  const roll=s.rollout||{};
  const rx=XAXIS==="hours"?(roll.wall_h||[]):(roll.stage_step||[]);
  const hasRoll=rx.some(v=>v!=null);
  if(!n&&!hasRoll){
    const rr=data.stage||stage;
    el.innerHTML='<p class="hint">No evaluations or rollout statistics yet'
      +(rr.live_steps
      ?` — <b>${fmtSteps(rr.live_steps)}</b> steps done (live${
        rr.live_source==="log"?", from log":""}${
        rr.live_rate?", "+fmtSteps(rr.live_rate*3600)+"/h":""})`
      :"")+'. The first heartbeat after a rollout starts the curve.</p>';
    return;}
  const W=980,H=300,L=46,R=56,T=14,B=30;
  const xs=XAXIS==="hours"?(s.wall_h||[]):(s.stage_step||[]);
  const xvals=[...xs,...rx].filter(v=>v!=null);
  const xmax=Math.max(...xvals),xmin=0;
  const X=v=>L+(W-L-R)*(v-xmin)/(xmax-xmin||1);
  const Y=v=>T+(H-T-B)*(1-v);
  const rewvals=[...(s.reward||[]),...(roll.rew||[])].filter(v=>v!=null);
  const rmax=Math.max(1000,...rewvals);
  const rmin=Math.min(0,...rewvals);
  const pi=(s.promoted||[]).indexOf(true);
  const YR=v=>T+(H-T-B)*(1-(v-rmin)/(rmax-rmin||1));
  const mkline=(xarr,arr,y)=>(arr||[]).map((v,i)=>v==null||xarr[i]==null?null
    :[X(xarr[i]),y(v)]).filter(Boolean)
    .map((p,i)=>(i?"L":"M")+p[0].toFixed(1)+","+p[1].toFixed(1)).join("");
  const line=(arr,y)=>mkline(xs,arr,y);
  const band=[];
  for(let i=0;i<n;i++)if(s.success[i]!=null&&xs[i]!=null)
    band.push([X(xs[i]),Y(s.success[i])]);
  for(let i=n-1;i>=0;i--)if(s.lcb[i]!=null&&xs[i]!=null)
    band.push([X(xs[i]),Y(s.lcb[i])]);
  const bandPath=band.map((p,i)=>(i?"L":"M")+p[0].toFixed(1)+","
    +p[1].toFixed(1)).join("")+(band.length?"Z":"");
  let promo="";
  if(pi>=0&&xs[pi]!=null)promo=`<line x1="${X(xs[pi])}" x2="${X(xs[pi])}"
    y1="${T}" y2="${H-B}" stroke="var(--good)" stroke-dasharray="4 3"/>`;
  const ticks=[];
  for(let i=0;i<=5;i++){const v=xmin+(xmax-xmin)*i/5;
    ticks.push(`<line x1="${X(v)}" x2="${X(v)}" y1="${H-B}" y2="${H-B+4}"
      stroke="var(--line)"/><text x="${X(v)}" y="${H-B+15}"
      text-anchor="middle">${XAXIS==="hours"?v.toFixed(1)+"h"
      :fmtSteps(v)}</text>`);}
  for(let i=0;i<=4;i++){const v=i/4;const rv=rmin+(rmax-rmin)*v;
    ticks.push(`<line x1="${L-4}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}"
      stroke="var(--line)" opacity=".5"/><text x="${L-8}" y="${Y(v)+3}"
      text-anchor="end">${(v*100)|0}%</text>
      <text x="${W-R+8}" y="${YR(rv)+3}"
        text-anchor="start" fill="var(--ret)">${rv|0}</text>`);}
  if(rmin<0)ticks.push(`<line x1="${L}" x2="${W-R}" y1="${YR(0)}"
    y2="${YR(0)}" stroke="var(--ret)" opacity=".25"
    stroke-dasharray="2 5"/>`);
  const dots=[];
  for(let i=0;i<n;i++){
    if(s.success[i]==null||xs[i]==null)continue;
    dots.push(`<circle cx="${X(xs[i])}" cy="${Y(s.success[i])}" r="7"
      fill="transparent" stroke="transparent" class="pt"
      data-step="${s.stage_step[i]}" data-i="${i}"
      style="cursor:pointer"><title>step ${fmtSteps(s.stage_step[i]||0)}
 success ${pc(s.success[i])} return ${(s.reward[i]??0).toFixed(0)}</title>
      </circle>`);}
  const sw=(stroke,dash,wdt)=>`<svg width="26" height="10">
    <line x1="1" y1="5" x2="25" y2="5" stroke="${stroke}"
      stroke-width="${wdt||2}"${dash?` stroke-dasharray="${dash}"`:""}/></svg>`;
  const legend=['<div class="legend">',
    (n?`<span class="it">${sw("var(--acc)")}evaluation success</span>`:""),
    (n?`<span class="it"><svg width="26" height="10"><rect x="1" y="1"
      width="24" height="8" fill="var(--acc)" opacity=".2"/></svg>
      Wilson 95% band</span>`:""),
    (n?`<span class="it">${sw("var(--ret)","3 3",1.4)}eval return
      <span class="k">(right axis)</span></span>`:""),
    (hasRoll?`<span class="it">${sw("#2dd4bf","2 3",1.2)}rollout success
      proxy <span class="k">(stochastic policy)</span></span>`:""),
    (hasRoll?`<span class="it">${sw("#d97706","1 3",1.1)}rollout return
      <span class="k">(right axis, last 100 eps)</span></span>`:""),
    (s.target_success&&s.target_success.some(v=>v!=null)
      ?`<span class="it">${sw("var(--target)")}target-task success</span>`:""),
    (pi>=0?`<span class="it">${sw("var(--good)","4 3",1.6)}promotion
      gate</span>`:""),
    `<span class="it">${sw("0.4","", .8)}0.7 threshold</span>`,
    '</div>'].join("");
  const rollNote=(!n&&hasRoll)
    ?`<p class="hint" style="margin:.1rem 0 .25rem">Showing training-rollout
 statistics (stochastic policy, rolling last-100-episode means) — the
 first deterministic evaluation is still pending and will draw the solid
 curve.</p>`
    :"";
  el.innerHTML=legend+rollNote+`<svg viewBox="0 0 ${W} ${H}" width="100%">
    ${band.length?`<path d="${bandPath}" fill="var(--acc)" opacity=".13"/>`:""}
    ${promo}
    ${hasRoll?`<path d="${mkline(rx,roll.rew,YR)}" fill="none"
      stroke="#d97706" stroke-width="1.1" stroke-dasharray="1 3"
      opacity=".55"/>
    <path d="${mkline(rx,roll.frac_positive,Y)}" fill="none"
      stroke="#2dd4bf" stroke-width="1.2" stroke-dasharray="2 3"
      opacity=".7"/>`:""}
    ${n?`<path d="${line(s.reward,YR)}" fill="none" stroke="var(--ret)"
      stroke-width="1" stroke-dasharray="3 3" opacity=".8"/>`:""}
    ${s.target_success&&s.target_success.some(v=>v!=null)
      ?`<path d="${line(s.target_success,Y)}" fill="none"
         stroke="var(--target)" stroke-width="1.2" opacity=".85"/>`:""}
    ${n?`<path d="${line(s.success,Y)}" fill="none" stroke="var(--acc)"
      stroke-width="1.8"/>`:""}
    <g class="axis">${ticks.join("")}</g>
    ${dots.join("")}
    <text x="${L}" y="${T-2}">success</text>
    <text x="${W-R}" y="${T-2}" text-anchor="end"
      fill="var(--ret)">return</text>
  </svg>`;
  el.querySelectorAll(".pt").forEach(c=>{
    c.onclick=()=>loadEpisodes(stage,+c.dataset.step);
    c.onmouseenter=()=>{c.setAttribute("fill","var(--acc)");
      c.setAttribute("r","4");};
    c.onmouseleave=()=>{c.setAttribute("fill","transparent");
      c.setAttribute("r","7");};});
}

/* ── episodes ─────────────────────────────────────────────────────── */
async function loadEpisodes(stage,step){
  const card=$("#epcard");card.style.display="";
  $("#eptitle").innerHTML=`Episodes at step ${fmtSteps(step)}
    <span class="provenance">(<span class="spin"></span> loading — a
    first-time rollout can take a minute)</span>`;
  $("#eplist").innerHTML="";$("#epsvg").innerHTML="";
  card.scrollIntoView({behavior:"smooth",block:"nearest"});
  let j;
  try{
    const r=await fetch("/api/episodes?path="+encodeURIComponent(stage.path)
      +"&step="+step);
    j=await r.json();
  }catch(e){j={error:String(e)};}
  if(j.error){$("#eptitle").innerHTML=
    `Episodes at step ${fmtSteps(step)} <span class="provenance">${
    esc(j.error)}</span>`;return;}
  const src={recorded:"recorded during training",
    rollout:"rolled out from nearest checkpoint",
    "rollout-cache":"rolled out from nearest checkpoint (cached)"}[j.source]
    ||j.source;
  $("#eptitle").innerHTML=`Episodes at step ${fmtSteps(j.step??step)}
    <span class="provenance">${esc(src)} · ${j.episodes.length} episodes ·
    same seeded tasks at every evaluation</span>`;
  const eps=j.episodes;
  const dom=(CURRENT&&runDomain())||[40,40];
  const list=$("#eplist");
  list.innerHTML=eps.map((e,i)=>`<div class="eprow" data-i="${i}">
    <span class="dot" style="background:${e.success
      ?"var(--good)":"var(--bad)"}"></span>
    <b>ep ${e.episode}</b>
    <span>${e.steps} steps</span>
    <span>${(e.total_reward??0).toFixed(0)} return</span>
    <span class="k">${esc(e.outcome)}</span></div>`).join("");
  const draw=i=>{
    list.querySelectorAll(".eprow").forEach((r,k)=>
      r.classList.toggle("on",k===i));
    drawEpisode($("#epsvg"),eps[i],dom);
    const e=eps[i];
    const det=e.snr_db&&e.snr_db.some(v=>v!=null)
      ?` · SNR ${Math.min(...e.snr_db.filter(v=>v!=null)).toFixed(0)}…${
        Math.max(...e.snr_db.filter(v=>v!=null)).toFixed(0)} dB`:"";
    $("#epmeta").textContent=`outcome: ${e.outcome} · ${e.steps} steps · `
      +`return ${(e.total_reward??0).toFixed(0)}${det}`;};
  list.querySelectorAll(".eprow").forEach((r,i)=>r.onclick=()=>draw(i));
  if(eps.length)draw(0);
}
function runDomain(){
  const run=RUNS.find(a=>a.label===CURRENT.label);
  const stage=run&&run.stages[CURRENT.stage];
  return stage&&stage.domain_km?stage.domain_km:[40,40];
}
function drawEpisode(svg,e,dom){
  const S=460,pad=34;
  const [xk,yk]=dom;
  const X=m=>pad+(S-2*pad)*(m/1000)/xk;
  const Y=m=>S-pad-(S-2*pad)*(m/1000)/yk;
  const tr=e.track_m||[];
  const path=tr.map((p,i)=>(i?"L":"M")+X(p[0]).toFixed(1)+","
    +Y(p[1]).toFixed(1)).join("");
  const [sx,sy]=e.source_m||[0,0];
  const col=e.success?"var(--acc)":"var(--bad)";
  const cap=3;   /* km capture ring */
  const rpx=(S-2*pad)*cap/xk;
  const L=tr.length?path.length:0;
  svg.innerHTML=`
    <rect x="${pad}" y="${pad}" width="${S-2*pad}" height="${S-2*pad}"
      fill="var(--panel2)" stroke="var(--line)" rx="8"/>
    <circle cx="${X(sx)}" cy="${Y(sy)}" r="${rpx}" fill="none"
      stroke="#D81B60" stroke-dasharray="5 4" opacity=".8"/>
    <path d="${path}" fill="none" stroke="${col}" stroke-width="1.6"
      stroke-linejoin="round" id="track"/>
    ${tr.length?`<rect x="${X(tr[0][0])-4}" y="${Y(tr[0][1])-4}"
      width="8" height="8" fill="var(--text)"/>`:""}
    <text x="${X(sx)}" y="${Y(sy)+4}" text-anchor="middle"
      font-size="15" fill="#D81B60">★</text>
    <text x="${pad}" y="${S-pad+16}">0</text>
    <text x="${S-pad}" y="${S-pad+16}" text-anchor="end">${xk} km</text>`;
  const track=svg.querySelector("#track");
  if(track){const len=track.getTotalLength();
    track.style.strokeDasharray=len;
    track.style.strokeDashoffset=len;
    track.getBoundingClientRect();
    track.style.transition="stroke-dashoffset 1.6s ease-out";
    track.style.strokeDashoffset="0";}
}

/* ── boot ─────────────────────────────────────────────────────────── */
$("#filter").addEventListener("input",e=>{
  FILTER=e.target.value.toLowerCase();renderOverview();});
async function tick(){
  if(CURRENT===null)await loadOverview();
}
loadOverview().then(()=>{
  const h=decodeURIComponent(location.hash.slice(1));
  if(h)openRun(h);
});
TIMER=setInterval(tick,15000);
</script></body></html>
"""  # noqa: E501 — the page template is served verbatim; one markup line exceeds the limit
