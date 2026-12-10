"use strict";
(() => {
  const $ = id => document.getElementById(id);
  $("app").append($("layout").content.cloneNode(true));
  const paths={
    grid:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    history:"M3 11a9 9 0 1 1 2 7 M3 5v6h6 M12 7v5l3 2",sliders:"M3 6h7m4 0h7 M3 12h12m4 0h2 M3 18h3m4 0h11 M10 3v6m5 0v6M7 15v6",
    plus:"M12 5v14M5 12h14",pencil:"M4 16L16 4l4 4L8 20l-5 1z M13 7l4 4",
    activity:"M2 13h4l3-7 5 13 3-8 2 2h3",play:"M7 4l13 8-13 8z",stop:"M5 5h14v14H5z",
    copy:"M9 8h11v13H9z M6 16H3V3h12v2",x:"M5 5l14 14M19 5L5 19",
    chip:"M6 6h12v12H6z M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4",
    folder:"M3 6h7l2 2h9v12H3z",download:"M12 3v12m-5-5 5 5 5-5 M4 17v4h16v-4"
  };
  function icon(name) {return '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[name]+'"></path></svg>';}
  document.querySelectorAll("[data-icon]").forEach(i=>{i.outerHTML=icon(i.dataset.icon);});
  const json=id=>JSON.parse($(id).textContent);
  const key="xiaohua-studio-v1:"+location.pathname;
  const assetInfo=json("model-info");
  let info=assetInfo, imported=null, pendingFile=null, engine=null, healthy=false, toastTimer=null;
  let storageEnabled=true, counter=0, runtimeLabel="",deviceDetail="";
  const uid=()=>Date.now().toString(36)+"-"+(++counter)+"-"+Math.random().toString(36).slice(2,8);
  const choices=[1,2,4,8,16];
  const jobs=new Map();
  function notify(s){$("toast").textContent=s;$("toast").hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$("toast").hidden=true,4500);}
  function loadStore(){try{return JSON.parse(localStorage.getItem(key))||{};}catch{return {};}}
  const stored=loadStore();
  let prefs={temp:.7,limit:112,backend:"auto",follow:true,...stored.prefs};
  let sessions=Array.isArray(stored.sessions)?stored.sessions:[], current=stored.current;
  const active=()=>sessions.find(x=>x.id===current);
  const currentTurn=s=>s.turns[s.view];
  const isLive=t=>t && ["queued","running"].includes(t.state);
  const running=s=>s.turns.find(isLive);
  for(const s of sessions){
    s.view=s.turns.length-1;
    if(s.demo && s.draft===s.turns[0]?.question)s.draft="";
    if(s.demo && s.turns[0])s.turns[0].example=true;
    for(const t of s.turns)if(isLive(t))t.state="stopped";
  }
  function save(){
    if(!storageEnabled) return;
    try{localStorage.setItem(key,JSON.stringify({sessions,current,prefs}));}
    catch{storageEnabled=false;notify("浏览器存储已满或不可用，本次对话保留在当前页面。");}
  }
  function fresh(count=1){const s={id:uid(),title:"新会话",draft:"",count,turns:[],view:-1};sessions.unshift(s);current=s.id;return s;}
  if(!sessions.length){
    const d=json("example"), s=fresh(d?4:1);
    if(d){
      s.title="示例会话";s.demo=true;s.view=0;
      s.turns.push({id:uid(),question:d.question,count:d.count,limit:d.limit,lanes:d.lanes,example:true,
        trace:[[0,0],...d.trace],elapsed:d.elapsed,promptTokens:d.promptTokens,state:"done",selected:0,model:assetInfo.label});
    }
  }
  if(!active()) current=sessions[0].id;
  function health(state,message){$("health").dataset.state=state;$("health").lastChild.textContent=message;}
  function graph(t){
    const canvas=$("chart"), rect=canvas.getBoundingClientRect();
    if(!rect.width) return;
    const dpr=Math.min(2,window.devicePixelRatio||1), w=rect.width,h=rect.height;
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
    const c=canvas.getContext("2d");c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
    const pts=t?.trace||[], top=9,bottom=h-18,left=32,right=w-13;
    const last=pts.at(-1)||[0,0], span=Math.max(last[0],1);
    const rough=Math.max(last[1],4),unit=10**Math.floor(Math.log10(rough)),max=Math.ceil(rough/unit*2)/2*unit;
    const px=v=>left+v/span*(right-left),py=v=>bottom-v/max*(bottom-top);
    c.font='10px Consolas, monospace';c.fillStyle="#715f5a";
    c.setLineDash([3,4]);c.strokeStyle="#dccdc0";c.lineWidth=1;
    for(const f of [0,.5,1]){const y=py(max*f);c.beginPath();c.moveTo(left,y);c.lineTo(right,y);c.stroke();c.textAlign="right";c.fillText(String(Math.round(max*f)),left-6,y+3);}
    c.setLineDash([]); c.textAlign="left";c.fillText("0 s",left,h-4);
    if(last[0]){c.textAlign="right";c.fillText((last[0]/1000).toFixed(1)+" s",right,h-4);}
    if(!last[1]) return;
    const line=new Path2D();line.moveTo(left,bottom);
    for(const [x,y] of pts){line.lineTo(px(x),py(y));}
    const fill=new Path2D(line);fill.lineTo(px(last[0]),bottom);fill.closePath();
    const grad=c.createLinearGradient(0,top,0,bottom);
    grad.addColorStop(0,"#7ec6a8");grad.addColorStop(1,"#c6e6cc99");
    c.fillStyle=grad;c.fill(fill);c.strokeStyle="#334d43";c.lineWidth=2;c.lineJoin="round";c.stroke(line);
    c.beginPath();c.arc(px(last[0]),py(last[1]),4.3,0,2*Math.PI);c.fillStyle="#ecae59";c.fill();c.strokeStyle="#282431";c.lineWidth=1.6;c.stroke();
  }
  let redraw=0;
  function scheduleGraph(){cancelAnimationFrame(redraw);redraw=requestAnimationFrame(()=>graph(currentTurn(active())));}
  new ResizeObserver(scheduleGraph).observe($("chart"));
  function blankLane(){return {text:"",tokens:0,ms:0,finish:null,first:null};}
  function newCard(i){
    const a=document.createElement("article");a.className="lane";
    a.innerHTML='<div class="card-top"><h3><b class="channel-dot"></b>分支 '+String(i+1).padStart(2,"0")+'</h3><span class="lane-speed"></span></div><div class="meter" aria-hidden="true"><i></i></div><div class="chat-stream" tabindex="0" role="region" aria-label="分支 '+(i+1)+' 聊天记录"></div><div class="card-foot"><span></span><button type="button">单独续聊 ↗</button></div>';
    return a;
  }
  const fmt=v=>v>=100?v.toFixed(0):v.toFixed(1);
  function previousLane(s,idx,lane){
    const parent=s.turns[idx].parents?.[lane]??s.turns[idx-1]?.selected??0;
    return Math.max(0,Math.min(s.turns[idx-1]?.lanes.length-1||0,parent));
  }
  function conversationPath(s,idx,lane){
    const path=[];
    for(;idx>=0;idx--){
      const t=s.turns[idx];
      path.push({turn:t,lane:t.lanes[lane]});
      lane=previousLane(s,idx,lane);
    }
    return path.reverse();
  }
  function appendExchange(stream,question,reply){
    if(question!==null){
      const user=document.createElement("div");user.className="user-bubble";
      user.innerHTML='<b>你</b><div class="question"></div>';
      user.lastChild.textContent=question;stream.append(user);
    }
    const assistant=document.createElement("div");assistant.className="assistant-bubble";
    assistant.innerHTML='<b>小话</b><div class="response"></div>';
    assistant.lastChild.textContent=reply;stream.append(assistant);
    return assistant.lastChild;
  }
  function paintCard(node,s,t,idx,i,live){
    const l=t?.lanes[i]||blankLane(), speed=node.querySelector(".lane-speed");
    speed.innerHTML=(l.tokens&&l.ms?fmt(l.tokens*1000/l.ms):"—")+' <small>tok/s</small>';
    const stream=node.querySelector(".chat-stream"),key=s.id+"/"+(t?.id||"empty");
    const changed=stream.dataset.thread!==key;
    const atBottom=changed||stream.scrollHeight-stream.clientHeight-stream.scrollTop<=24;
    if(changed){
      const fragment=document.createDocumentFragment();
      if(t){
        for(const {turn,lane} of conversationPath(s,idx,i))
          appendExchange(fragment,turn.question,lane?.text||turn.error||"本路未生成正文");
      }else appendExchange(fragment,null,"等待提示词");
      stream.replaceChildren(fragment);stream.dataset.thread=key;
    }
    const response=stream.lastElementChild.lastElementChild;
    const text=l.text||(live?"正在生成…":t?.state==="error"?(t.error||"生成出错"):t?"本路未生成正文":"等待提示词");
    if(response.textContent!==text)response.textContent=text;
    response.className="response"+(!l.text?" empty":"")+(live&&!l.finish?" live":"");
    if(atBottom)stream.scrollTop=stream.scrollHeight;
    node.querySelector(".meter i").style.width=Math.min(100,l.tokens/(t?.limit||prefs.limit)*100)+"%";
    const why=({eos:"自然结束",limit:"达到上限",stop:"已停止",error:"出错"})[l.finish];
    const parent=idx>0?previousLane(s,idx,i):i;
    node.querySelector(".card-foot span").textContent=l.tokens+" tokens"+(why?" · "+why:"")+(idx>0 && parent!==i?" · 接分支 "+(parent+1):"");
    const btn=node.querySelector("button");btn.disabled=!l.text||live;btn.onclick=()=>branch(idx,i);
  }
  function renderOutputs(){
    const s=active(),t=currentTurn(s), n=t?t.count:s.count,live=isLive(t);
    const state=$("runStatus");state.dataset.run=live?"live":"idle";
    state.textContent=t?.example?"示例回放":t?({done:"已完成",running:"生成中",queued:"等待计算",stopped:"已停止",error:"生成出错"}[t.state]):"等待输入";
    const total=t?t.lanes.reduce((v,l)=>v+l.tokens,0):0,elapsed=t?.elapsed||0;
    $("rate").textContent=elapsed&&total?fmt(total*1000/elapsed):"—";$("tokens").textContent=total.toLocaleString();$("time").textContent=elapsed?(elapsed/1000).toFixed(2):"—";
    $("laneCount").textContent=n+" 路";$("copyAll").disabled=!t||!total;
    const box=$("cards");box.dataset.count=n;box.style.setProperty("--cols",Math.min(4,n));
    while(box.children.length>n)box.lastChild.remove();
    while(box.children.length<n)box.append(newCard(box.children.length));
    Array.from(box.children).forEach((node,i)=>paintCard(node,s,t,s.view,i,live));
    const r=running(s),send=$("send");
    send.classList.toggle("stopping",!!r);send.innerHTML=icon(r?"stop":"play")+"<span>"+(r?"停止生成":"发送")+"</span>";
    send.disabled=!healthy&&!r;
    $("backend").disabled=!healthy||jobs.size>0;
    scheduleGraph();
  }
  function render(){
    const s=active();
    $("prompt").value=s.draft||"";$("conversationName").textContent=s.title;
    $("follow").setAttribute("aria-checked",String(prefs.follow));
    $("follow").querySelector("span").textContent=prefs.follow?"追问开":"追问关";
    $("follow").title=prefs.follow?"发送时沿用各路上下文":"发送时清空各路上下文，重新开始";
    $("prompt").placeholder=!prefs.follow?"输入新问题，发送时重新开始…":s.turns.length?"接着聊，各路会沿自己的回答继续…":"说点什么，或让小话帮你想个点子…";
    $("backend").value=prefs.backend;
    const b=$("counts");b.replaceChildren();
    for(const n of choices){const btn=document.createElement("button");btn.textContent=n;btn.setAttribute("aria-pressed",String(s.count===n));btn.setAttribute("aria-label",n+" 路并发");
      btn.onclick=()=>{s.count=n;save();render();};b.append(btn);}
    $("modelName").textContent=info.label;$("temperature").value=prefs.temp;$("tempValue").textContent=Number(prefs.temp).toFixed(2);$("maxNew").value=prefs.limit;
    renderOutputs();
  }
  function newChat(){fresh(active().count);save();$("historyDialog").close();render();$("prompt").focus();}
  function cloneThrough(s,idx,lane){
    const prefix=JSON.parse(JSON.stringify(s.turns.slice(0,idx+1)));
    let ancestor=lane;
    for(let i=idx;i>=0;i--){
      const p=prefix[i];p.lanes=[p.lanes[ancestor]];p.count=1;p.selected=0;p.parents=i?[0]:[];
      p.trace=[];p.elapsed=p.lanes[0].ms;
      ancestor=previousLane(s,i,ancestor);
    }
    const next=fresh(1);next.turns=prefix;next.view=prefix.length-1;
    next.title=(prefix.at(-1)?.question||"对话").slice(0,15)+" · 分支 "+(lane+1);return next;
  }
  function branch(idx,i){const s=active();cloneThrough(s,idx,i);prefs.follow=true;save();render();$("prompt").focus();notify("已单独打开分支 "+(i+1)+"。");}
  function showHistory(){
    const list=$("historyList");list.replaceChildren();
    for(const s of sessions){const b=document.createElement("button");b.className="session-link"+(s.id===current?" active":"");const title=document.createElement("strong"),meta=document.createElement("small");
      title.textContent=s.title;meta.textContent=s.turns.length+" 轮对话"+(running(s)?" · 生成中":"");b.append(title,meta);b.onclick=()=>{current=s.id;$("historyDialog").close();save();render();};list.append(b);}
    const s=active(),archived=document.createElement("details"),summary=document.createElement("summary");
    summary.textContent="当前会话已收起的分支";archived.append(summary);
    s.turns.slice(0,-1).forEach((turn,idx)=>{
      const used=new Set(s.turns[idx+1].lanes.map((_,i)=>previousLane(s,idx+1,i)));
      turn.lanes.forEach((lane,i)=>{
        if(used.has(i)||!lane.text)return;
        const button=document.createElement("button");button.className="session-link";
        button.textContent="分支 "+(i+1)+" · "+turn.question.slice(0,22)+" / "+lane.text.slice(0,28);
        button.onclick=()=>{$("historyDialog").close();branch(idx,i);};archived.append(button);
      });
    });
    if(archived.childElementCount>1)list.append(archived);
    $("historyDialog").showModal();
  }
  const dialogClose=()=>document.querySelectorAll("dialog[open]").forEach(d=>d.close());
  $("backend").onchange=e=>{
    if(jobs.size||!healthy)return;
    prefs.backend=e.target.value;save();healthy=false;health("loading","切换设备");renderOutputs();
    engine.postMessage({type:"backend",preference:prefs.backend});
  };
  document.querySelectorAll("dialog .close").forEach(b=>b.onclick=dialogClose);
  document.querySelectorAll("dialog").forEach(d=>d.addEventListener("click",e=>{if(e.target===d){const r=d.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close();}}));
  $("deskTab").onclick=()=>{dialogClose();$("prompt").focus();};$("historyTab").onclick=showHistory;
  $("newBtn").onclick=$("newFromHistory").onclick=newChat;
  $("settingsBtn").onclick=()=>$("settingsDialog").showModal();
  $("follow").onclick=()=>{prefs.follow=!prefs.follow;save();render();};
  $("temperature").oninput=e=>{prefs.temp=Number(e.target.value);$("tempValue").textContent=prefs.temp.toFixed(2);save();};
  $("maxNew").onchange=e=>{prefs.limit=Number(e.target.value);save();};
  let saveTimer=0;
  $("prompt").oninput=e=>{active().draft=e.target.value;clearTimeout(saveTimer);saveTimer=setTimeout(save,400);};
  document.querySelectorAll("[data-prompt]").forEach(b=>b.onclick=()=>{active().draft=b.dataset.prompt;$("prompt").value=active().draft;save();$("prompt").focus();});
  function send(){
    let s=active();const r=running(s);
    if(r){engine.postMessage({type:"stop",id:r.id});return;}
    if(!healthy){notify("请等待模型就绪。");return;}
    const q=$("prompt").value.trim(), n=s.count;
    if(!q){$("prompt").focus();notify("先写一句提示词。");return;}
    if(!prefs.follow && s.turns.length){s.draft="";s=fresh(n);}
    if(s.demo){s.demo=false;s.title=q.slice(0,24);}
    const prev=currentTurn(s);
    const parents=prev?Array.from({length:n},(_,i)=>i%prev.lanes.length):[];
    const histories=Array.from({length:n},(_,i)=>conversationPath(s,s.view,parents[i]||0)
      .filter(({lane})=>lane?.text).map(({turn,lane})=>[turn.question,lane.text]));
    const t={id:uid(),question:q,count:n,parents,selected:0,limit:prefs.limit,model:info.label,state:"queued",trace:[[0,0]],lanes:Array.from({length:n},blankLane),elapsed:0};
    if(!s.turns.length)s.title=q.slice(0,24);
    s.draft="";s.turns.push(t);s.view=s.turns.length-1;jobs.set(t.id,{s,t});save();render();
    engine.postMessage({type:"start",id:t.id,question:q,histories,count:n,temp:prefs.temp,limit:prefs.limit,seed:crypto.getRandomValues(new Uint32Array(1))[0]});
  }
  $("send").onclick=send;
  $("prompt").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();if(!running(active())&&!e.repeat)send();}};
  $("copyAll").onclick=async()=>{
    const t=currentTurn(active());if(!t)return;
    const text=t.question+"\n\n"+t.lanes.map((l,i)=>"分支 "+(i+1)+"\n"+l.text).join("\n\n");
    try{await navigator.clipboard.writeText(text);notify("已复制本轮回答。");}
    catch{const a=document.createElement("textarea");a.value=text;document.body.append(a);a.select();const ok=document.execCommand("copy");a.remove();notify(ok?"已复制本轮回答。":"浏览器未允许复制，可直接选择回答文字。");}
  };
  function decode64(text){if(Uint8Array.fromBase64)return Uint8Array.fromBase64(text);const s=atob(text),a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return a;}
  function failAll(message){healthy=false;health("error","模型不可用");for(const {t} of jobs.values()){t.state="error";t.error=message;}jobs.clear();save();render();notify(message);}
  function incoming({data:m}){
    if(["ready","loaded","device"].includes(m.type)){
      healthy=true;
      const vendor=/nvidia/i.test(m.device)?"NVIDIA":/intel/i.test(m.device)?"Intel":/amd/i.test(m.device)?"AMD":/apple/i.test(m.device)?"Apple":"";
      runtimeLabel=m.backend==="WebGPU"?[vendor,"GPU"].filter(Boolean).join(" "):"CPU";
      deviceDetail=m.backend==="WebGPU"?"WebGPU · "+m.device:"CPU · WebAssembly SIMD · "+m.device;
      health("ready",runtimeLabel+" 就绪");$("health").title=deviceDetail;$("runtime").textContent=deviceDetail;
      $("deviceDetail").textContent=deviceDetail+(vendor==="Intel"?"。Windows 上可完全退出 Edge，再用「优先独显启动.cmd」打开。":"");
      if(m.type==="loaded"&&pendingFile){imported=pendingFile;info={label:imported.name,file:imported.name};pendingFile=null;notify("已载入 "+info.label+"。可导出带此权重的离线网页。");}
      render();return;
    }
    if(m.type==="error"&&!m.id){
      if(m.action==="load"){pendingFile=null;healthy=true;health("ready",runtimeLabel+" 就绪");render();notify(m.message);}
      else failAll("模型加载失败："+m.message);
      return;
    }
    const j=jobs.get(m.id);if(!j)return;
    const {s,t}=j;
    if(m.type==="update"){
      t.lanes=m.lanes;t.elapsed=m.elapsed;t.promptTokens=m.promptTokens;
      t.state=m.done?(m.lanes.some(l=>l.finish==="stop")?"stopped":"done"):"running";
      t.trace.push([m.elapsed,m.lanes.reduce((n,l)=>n+l.tokens,0)]);
      if(t.trace.length>2000)t.trace=t.trace.filter((_,i)=>i%2===0||i===t.trace.length-1);
    }else if(m.type==="cancelled")t.state="stopped";
    else {t.state="error";t.error=m.message;notify(m.message);}
    if(!isLive(t)){jobs.delete(m.id);save();}
    if(current===s.id)renderOutputs();
    else $("backend").disabled=!healthy||jobs.size>0;
  }
  async function init(){
    try{
      const url=URL.createObjectURL(new Blob([$("worker").textContent],{type:"text/javascript"}));
      engine=new Worker(url);engine.onmessage=incoming;engine.onerror=e=>failAll("推理引擎出错："+e.message);
      const wasm=decode64($("wasm").textContent).buffer, model=decode64($("weights").textContent).buffer;
      engine.postMessage({type:"init",preference:prefs.backend,wasm,model,tokenizer:json("tokenizer"),schema:json("schema")},[wasm,model]);
      setTimeout(()=>URL.revokeObjectURL(url),10000);
    }catch(e){failAll("无法启动离线引擎："+e.message);}
  }
  $("openFile").onclick=()=>{if(!healthy||jobs.size){notify("请等当前生成结束后再载入模型。");return;}$("file").click();};
  $("file").onchange=async e=>{
    const f=e.target.files[0];e.target.value="";if(!f)return;
    if(f.size>65e6 || f.size<50e6){notify("请选择本项目约 50.6 MB 的 BF16 权重。");return;}
    healthy=false;pendingFile=f;health("loading","载入权重");renderOutputs();
    try{const buf=await f.arrayBuffer();engine.postMessage({type:"load",model:buf},[buf]);}
    catch(err){pendingFile=null;healthy=true;health("ready",runtimeLabel+" 就绪");renderOutputs();notify(err.message);}
  };
  $("exportBtn").onclick=async()=>{
    if(!healthy){notify("请等模型就绪。");return;}
    const button=$("exportBtn");button.disabled=true;
    try{
      const parts=["<!doctype html><html lang=\"zh-CN\">",document.head.outerHTML,"<body>",$("layout").outerHTML,'<div id="app"></div>'];
      for(const id of ["model-info","tokenizer","schema","example","wasm","weights","worker","ui"]){
        if(imported&&["model-info","weights","example"].includes(id)){
          const el=document.createElement("script");el.id=id;el.type=$(id).type;
          if(id==="weights"){
            const b64=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(",")[1]);r.onerror=()=>reject(Error("无法读取权重"));r.readAsDataURL(imported);});el.textContent=b64;
          } else el.textContent=id==="example"?"null":JSON.stringify(info).replaceAll("<","\\u003c");
          parts.push(el.outerHTML);
        }else parts.push($(id).outerHTML);
      }
      parts.push("</body></html>");const url=URL.createObjectURL(new Blob(parts,{type:"text/html;charset=utf-8"}));
      const a=document.createElement("a");a.href=url;a.download="小话对话台.html";a.click();setTimeout(()=>URL.revokeObjectURL(url),60000);notify("离线网页已交给浏览器下载。");
    }catch(err){notify("导出失败："+err.message);}finally{button.disabled=false;}
  };
  window.addEventListener("pagehide",save);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)save();});
  render();setTimeout(init,30);
})();
