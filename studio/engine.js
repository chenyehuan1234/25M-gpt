"use strict";
// Runs in a dedicated browser worker. All model data stays on this device.
const D = 512, V = 6400, CONTEXT = 384, CAPACITY = 16;
const utf8 = new TextEncoder(), textDecoder = new TextDecoder();
let core, memory, inputIds, slotIds, logits, tokenizer, schema, weightParts, ready = false;
const jobs = new Map(), waiting = [], free = new Set(Array.from({length:CAPACITY}, (_,i)=>i));
let scheduled=false, busy=false, gpu=null, cpuLogits, deviceNote="";
const ticks=new MessageChannel();
ticks.port1.onmessage=()=>tick();
const runtime=()=>({backend:gpu?"WebGPU":"CPU",device:gpu?gpu.name:deviceNote});
async function selectBackend(preference) {
  if(preference==="cpu"){gpu?.device.destroy();gpu=null;deviceNote="手动选择";return;}
  if(gpu&&!gpu.lost)return;
  let candidate;
  try{
    candidate=await WebGpuModel.open();
    await candidate.upload(weightParts);gpu=candidate;
    candidate.device.lost.then(reason=>{
      if(gpu!==candidate)return;
      gpu=null;deviceNote=reason.message||"显卡断开";logits=cpuLogits;
      for(const j of jobs.values())j.invalid=true;
      postMessage({type:"device",...runtime()});
    });
  }catch(err){candidate?.device.destroy();gpu=null;deviceNote=err.message||"显卡初始化失败";}
}

class ByteBPE {
  constructor(spec) {
    const {vocab, merges} = spec.model;
    this.bytes = new Map();
    this.idBytes = [];
    const visible = [];
    for (let b=0; b<256; b++) if ((b>=33 && b<=126)||(b>=161 && b<=172)||b>=174) visible.push(b);
    let next=256;
    const symbols = Array.from({length:256}, (_,b)=>String.fromCharCode(visible.includes(b)?b:next++));
    symbols.forEach((s,b)=>this.bytes.set(s,b));
    this.byteIds = symbols.map(s=>vocab[s]);
    for (const [s,i] of Object.entries(vocab)) this.idBytes[i] = Uint8Array.from(Array.from(s,c=>this.bytes.get(c)));
    this.rules = new Map();
    merges.forEach((pair,rank)=>{
      const [a,b] = Array.isArray(pair)?pair:pair.split(" ");
      this.rules.set(vocab[a]*V+vocab[b], [rank,vocab[a+b]]);
    });
    this.cache = new Map();
  }
  piece(text) {
    if (this.cache.has(text)) return this.cache.get(text);
    let ids = Array.from(utf8.encode(text), b=>this.byteIds[b]);
    while (ids.length>1) {
      let best=Infinity, target=-1, merged=-1;
      for (let i=1;i<ids.length;i++) {
        const key=ids[i-1]*V+ids[i], rule=this.rules.get(key);
        if (rule && rule[0]<best) {best=rule[0]; target=key; merged=rule[1];}
      }
      if (target<0) break;
      const output=[];
      for (let i=0;i<ids.length;i++) {
        if (i+1<ids.length && ids[i]*V+ids[i+1]===target) {output.push(merged); i++;}
        else output.push(ids[i]);
      }
      ids=output;
    }
    if (this.cache.size>=4096) this.cache.clear();
    this.cache.set(text,ids);
    return ids;
  }
  encode(text) {
    const pieces=text.replaceAll("<|","＜|").match(/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu) || [];
    return pieces.flatMap(s=>this.piece(s));
  }
  prompt(question, history, maxNew) {
    const u=[1,...this.encode("user\n")], a=[1,...this.encode("assistant\n")], reserve=Math.min(192,maxNew);
    let ids=[...u,...this.encode(question).slice(-(CONTEXT-u.length-a.length-reserve-1)),2,...a];
    for (const [q, reply] of [...history].reverse()) {
      let questionIds=this.encode(q), answerIds=this.encode(reply);
      const room=CONTEXT-ids.length-reserve-u.length-a.length-2;
      if(room<2)break;
      if(questionIds.length+answerIds.length>room){
        const keepQ=Math.min(questionIds.length,Math.max(1,room-Math.min(answerIds.length,Math.ceil(room*.7))));
        const keepA=room-keepQ;
        questionIds=questionIds.slice(-keepQ);answerIds=keepA?answerIds.slice(-keepA):[];
      }
      const prev=[...u,...questionIds,2,...a,...answerIds,2];
      ids=prev.concat(ids);
    }
    return ids;
  }
}

function checkpoint(buffer) {
  const dv=new DataView(buffer), bytes=new Uint8Array(buffer), files=new Map();
  const fail=()=>{throw new Error("请选择本项目训练器保存的 25.3M BF16 .pt 权重。");};
  let end=buffer.byteLength-22;
  for (;end>=Math.max(0,buffer.byteLength-65557);end--) if(dv.getUint32(end,true)===0x06054b50) break;
  if(end<0 || dv.getUint32(end,true)!==0x06054b50) fail();
  let p=dv.getUint32(end+16,true);
  for(let n=0;n<dv.getUint16(end+10,true);n++) {
    if(dv.getUint32(p,true)!==0x02014b50 || dv.getUint16(p+10,true)!==0) fail();
    const size=dv.getUint32(p+24,true), nameLen=dv.getUint16(p+28,true), local=dv.getUint32(p+42,true);
    const name=textDecoder.decode(bytes.subarray(p+46,p+46+nameLen)).replace(/^[^/]+\//,"");
    if(dv.getUint32(local,true)!==0x04034b50) fail();
    const start=local+30+dv.getUint16(local+26,true)+dv.getUint16(local+28,true);
    if(start+size>buffer.byteLength || files.has(name)) fail();
    files.set(name,{start,size});
    p+=46+nameLen+dv.getUint16(p+30,true)+dv.getUint16(p+32,true);
  }
  const meta=files.get("data.pkl");
  if(!meta || meta.size<schema.header.length || !schema.header.every((b,i)=>bytes[meta.start+i]===b)) fail();
  const order=files.get("byteorder");
  if(!order || textDecoder.decode(bytes.subarray(order.start,order.start+order.size))!=="little") fail();
  const arrays=schema.sizes.map((size,i)=>{
    const f=files.get("data/"+i);
    if(!f || f.size!==size || f.start%2) fail();
    return new Uint16Array(buffer,f.start,size/2);
  });
  const dst=new Uint32Array(memory.buffer,core.weight_ptr(),25305600);
  let offset=0;
  for(const a of arrays) {for(let i=0;i<a.length;i++) dst[offset+i]=a[i]<<16; offset+=a.length;}
  weightParts=arrays;
}

function makeRng(seed) {
  let s=seed>>>0;
  return ()=>{s=(s+0x6D2B79F5)>>>0; let v=Math.imul(s^(s>>>15),1|s); v^=v+Math.imul(v^(v>>>7),61|v); return ((v^(v>>>14))>>>0)/4294967296;};
}
function sample(row,temp,random) {
  const top=[], vals=[];
  for(let i=2;i<V;i++) {
    const v=logits[row*V+i];
    if(vals.length===32 && v<=vals[31]) continue;
    let j=vals.length;
    while(j && vals[j-1]<v) j--;
    vals.splice(j,0,v); top.splice(j,0,i);
    if(vals.length>32){vals.pop();top.pop();}
  }
  if(!temp) return top[0];
  const prob=vals.map(v=>Math.exp((v-vals[0])/temp));
  let pick=random()*prob.reduce((a,b)=>a+b,0);
  for(let i=0;i<prob.length;i++) if((pick-=prob[i])<=0) return top[i];
  return top.at(-1);
}
async function step(slots,ids,mode) {
  if(gpu){const result=await gpu.advance(slots,ids,mode);if(result)logits=result;return;}
  logits=cpuLogits;
  slotIds.set(slots); inputIds.set(ids);
  if(core.advance(ids.length,mode)!==0) throw new Error("输入超过模型支持的长度。");
}
function report(j,force=false) {
  const now=performance.now();
  if(!force && now-j.sent<48) return;
  j.sent=now;
  postMessage({type:"update",id:j.id, elapsed:now-j.start, promptTokens:j.promptTokens,
    lanes:j.lanes.map(l=>({text:l.text,tokens:l.tokens,ms:l.ms,first:l.first,finish:l.finish})),
    done:j.lanes.every(l=>l.finish)});
}
function finish(l,why) {
  if(l.finish) return;
  l.finish=why; l.text+=l.decoder.decode(); free.add(l.slot);
}
function consume(j,l,token) {
  l.ms=performance.now()-j.start;
  if(token===2) {finish(l,"eos");return;}
  if(!l.tokens) l.first=l.ms;
  l.tokens++; l.last=token;
  l.text+=l.decoder.decode(tokenizer.idBytes[token],{stream:true});
  if(l.tokens>=j.limit) finish(l,"limit");
}
function admit(j) {
  j.start=performance.now(); j.sent=0;
  const slots=[...free].slice(0,j.count);
  j.lanes=slots.map((slot,i)=>{
    free.delete(slot); if(gpu)gpu.reset(slot);else core.reset_slot(slot);
    return {slot,decoder:new TextDecoder(),rng:makeRng(j.seed+i*2654435761),tokens:0,text:"",ms:0,first:null,finish:null};
  });
  const grouped=new Map();
  j.prompts.forEach((prompt,i)=>{
    const key=prompt.join(",");
    if(!grouped.has(key))grouped.set(key,{prompt,lanes:[],offset:0});
    grouped.get(key).lanes.push(j.lanes[i]);
  });
  j.groups=[...grouped.values()];
  jobs.set(j.id,j);
}
function schedule() {if(!busy&&!scheduled){scheduled=true;ticks.port2.postMessage(0);}}
async function tick() {
  scheduled=false;busy=true;
  try {
    while(waiting.length && waiting[0].count<=free.size) admit(waiting.shift());
    const active=[];
    for(const j of jobs.values()) {
      if(j.invalid){j.lanes.forEach(l=>finish(l,"error"));postMessage({type:"jobError",id:j.id,message:"显卡连接中断，请重新发送。"});jobs.delete(j.id);continue;}
      if(j.cancel){j.lanes.forEach(l=>finish(l,"stop"));continue;}
      if(j.groups.length) {
        const group=j.groups[0],ids=group.prompt.slice(group.offset,group.offset+32);group.offset+=ids.length;
        const final=group.offset===group.prompt.length, first=group.lanes[0].slot;
        await step(ids.map(()=>first),ids,final?2:0);
        if(final) {
          const others=group.lanes.slice(1).map(l=>l.slot);
          if(gpu)gpu.copy(first,others);else for(const slot of others)core.copy_slot(first,slot);
          for(const l of group.lanes) consume(j,l,sample(0,j.temp,l.rng));
          j.groups.shift();
        }
      } else for(const l of j.lanes) if(!l.finish) active.push([j,l]);
    }
    if(active.length && gpu) {
      const steps=Math.min(GPU_DECODE_STEPS,Math.max(...active.map(([j,l])=>j.limit-l.tokens)));
      const tokens=await gpu.decode(active,steps);
      active.forEach(([j,l],i)=>{
        if(j.cancel || j.invalid)return;
        for(let k=0;k<steps&&!l.finish;k++)consume(j,l,tokens[i*GPU_DECODE_STEPS+k]);
      });
    } else if(active.length) {
      await step(active.map(([,l])=>l.slot),active.map(([,l])=>l.last),1);
      active.forEach(([j,l],i)=>consume(j,l,sample(i,j.temp,l.rng)));
    }
    for(const j of jobs.values()) {
      const done=j.lanes.every(l=>l.finish);
      report(j,done);
      if(done) jobs.delete(j.id);
    }
  } catch(err) {
    for(const j of jobs.values()) {
      j.lanes.forEach(l=>finish(l,"error"));
      postMessage({type:"jobError",id:j.id,message:err.message});
    }
    jobs.clear();
  }
  busy=false;if(jobs.size || waiting.length) schedule();
}

self.onmessage=async ({data:m})=>{
  try {
    if(m.type==="init") {
      const {instance}=await WebAssembly.instantiate(m.wasm,{});
      core=instance.exports; memory=core.memory;
      core._initialize?.(); core.init_rope();
      slotIds=new Int32Array(memory.buffer,core.slot_ptr(),32);
      inputIds=new Int32Array(memory.buffer,core.token_ptr(),32);
      logits=cpuLogits=new Float32Array(memory.buffer,core.logit_ptr(),32*V);
      tokenizer=new ByteBPE(m.tokenizer); schema=m.schema;
      checkpoint(m.model);await selectBackend(m.preference);ready=true;postMessage({type:"ready",...runtime()});return;
    }
    if(!ready) throw new Error("模型尚未就绪。");
    if(m.type==="load") {
      if(jobs.size || waiting.length) throw new Error("请先停止正在生成的会话。");
      checkpoint(m.model);
      if(gpu){try{await gpu.upload(weightParts);}catch(e){gpu?.device.destroy();gpu=null;deviceNote=e.message;}}
      postMessage({type:"loaded",...runtime()});return;
    }
    if(m.type==="backend"){
      if(jobs.size||waiting.length)throw Error("请先停止正在生成的会话。");
      await selectBackend(m.preference);postMessage({type:"device",...runtime()});return;
    }
    if(m.type==="start") {
      if(![1,2,4,8,16].includes(m.count) || !Number.isInteger(m.limit) || m.limit<1 || m.limit>512 || !Number.isFinite(m.temp) || m.temp<0 || m.temp>1.5) throw new Error("无效的生成设置。");
      const prompts=Array.from({length:m.count},(_,i)=>tokenizer.prompt(m.question,m.histories?.[i]||m.history||[],m.limit));
      waiting.push({...m,prompts,promptTokens:Math.max(...prompts.map(p=>p.length))}); schedule();
    }
    if(m.type==="stop") {
      const i=waiting.findIndex(j=>j.id===m.id);
      if(i>=0) {waiting.splice(i,1);postMessage({type:"cancelled",id:m.id});}
      const j=jobs.get(m.id);
      if(j){j.cancel=true;schedule();}
    }
  } catch(err) {postMessage({type:"error",action:m.type,id:m.id,message:err.message});}
};
