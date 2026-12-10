"use strict";

// Keep the weights in BF16 and do the math in FP32. Decode several positions on
// the device before mapping any results back to the worker.
const GPU_DECODE_STEPS = 8;
class WebGpuModel {
  static async open() {
    if (!navigator.gpu) throw Error("此浏览器未提供 WebGPU");
    const adapter = await navigator.gpu.requestAdapter({powerPreference:"high-performance"});
    if (!adapter) throw Error("浏览器未提供可用显卡");
    const info = adapter.info || {};
    const name = [info.vendor, info.architecture, info.description].filter(Boolean).join(" · ");
    if (info.isFallbackAdapter || adapter.isFallbackAdapter || /swiftshader|llvmpipe|basic render|software/i.test(name))
      throw Error("浏览器只提供了软件图形适配器");
    const device = await adapter.requestDevice();
    const gpu = new WebGpuModel(device, name || "浏览器硬件适配器");
    try { await gpu.prepare(); return gpu; }
    catch (e) { device.destroy(); throw e; }
  }
  constructor(device,name) {
    this.device=device; this.name=name; this.lengths=new Uint32Array(16);
    this.lost=null;
    device.lost.then(info=>{this.lost=info.message||"显卡设备已断开";});
  }
  buffer(bytes,usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST) {
    return this.device.createBuffer({size:bytes,usage});
  }
  async kernel(types, body) {
    const prefix=types.map(([name,type,write],i)=>
      `@group(0) @binding(${i}) var<storage,${write?"read_write":"read"}> ${name}:array<${type}>;`).join("\n");
    const module=this.device.createShaderModule({code:prefix+"\n"+body});
    let pipeline;
    try{
      pipeline=await this.device.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}});
    }catch(error){
      const details=await module.getCompilationInfo();
      throw Error(details.messages.find(m=>m.type==="error")?.message||error.message);
    }
    return (...buffers)=>{
      const entries=buffers.map((buffer,binding)=>({binding,resource:{buffer}}));
      const group=this.device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries});
      return (pass,x,y=1)=>{pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(x,y);};
    };
  }
  async prepare() {
    const T="vec4<f32>", F="f32", M=["idx","vec4<u32>"];
    const packed="vec2<u32>";
    const unpack=`fn unpackWeights(p:vec2<u32>)->vec4<f32>{
      return bitcast<vec4<f32>>(vec4<u32>(p.x<<16,p.x&0xffff0000,p.y<<16,p.y&0xffff0000));
    }`;
    const wg="@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3<u32>)";
    const linear=(input,output,residual=false)=>Promise.all([1,4].map(rows=>{
      const type=rows===1?F:T, offset=(row,k)=>`x[(row+${row}u)*${input/4}u+${k}]`;
      const dots=Array.from({length:rows},(_,i)=>`dot(weight,${offset(i,"k")})`).join(",");
      const result=Array.from({length:rows},(_,i)=>`y[(row+${i}u)*${output}u+o]${residual?"+=":"="}sum${rows===1?"":"["+i+"]"};`).join("\n");
      return this.kernel([["w",packed],["x",T],["y",F,true]],unpack+`
        var<workgroup> partial:array<${type},64>;
        @compute @workgroup_size(8,8) fn main(@builtin(local_invocation_id) l:vec3<u32>,@builtin(workgroup_id) g:vec3<u32>){
          let o=g.x*8+l.y;let row=g.y*${rows}u;var s:${type};
          for(var k=l.x;k<${input/4}u;k+=8){let weight=unpackWeights(w[o*${input/4}u+k]);s+=${type}(${dots});}
          let ix=l.y*8+l.x;partial[ix]=s;workgroupBarrier();
          if(l.x==0){let a=l.y*8;let sum=partial[a]+partial[a+1]+partial[a+2]+partial[a+3]+partial[a+4]+partial[a+5]+partial[a+6]+partial[a+7];
            ${result}}
        }`);
    })).then(([single,multiple])=>(...buffers)=>{
      const one=single(...buffers), four=multiple(...buffers);
      return (pass,groups,rows=1)=>rows>=4?four(pass,groups,Math.ceil(rows/4)):one(pass,groups,rows);
    });
    const [embed,norm,qkv,proj,gate,down,head,rotate,attention,silu,sortBlocks,pickToken]=await Promise.all([
      this.kernel([["w",packed],M,["x",T,true]],unpack+wg+`{let row=g.x;let token=idx[row].x;
        for(var j=i;j<128;j+=64){x[row*128+j]=unpackWeights(w[token*128+j]);}}`),
      this.kernel([["w",packed],["x",T],["y",T,true]],unpack+`var<workgroup> sums:array<f32,64>;`+wg+`{
        let a=x[g.x*128+i];let b=x[g.x*128+i+64];sums[i]=dot(a,a)+dot(b,b);workgroupBarrier();
        for(var stride=32u;stride>0;stride/=2){if(i<stride){sums[i]+=sums[i+stride];}workgroupBarrier();}
        let r=inverseSqrt(sums[0]/512.0+0.00001);y[g.x*128+i]=a*r*unpackWeights(w[i]);y[g.x*128+i+64]=b*r*unpackWeights(w[i+64]);}`),
      linear(512,1024),linear(512,512,true),linear(512,2560),linear(1280,512,true),linear(512,6400),
      this.kernel([["q",F,true],M,["angles","vec2<f32>"],["cache",F,true]],wg+`{
        let row=g.x;let slot=idx[row].y;let pos=idx[row].z;let base=(slot*384+pos%384)*256;
        for(var j=i;j<384;j+=64){
          let h=j/32;let d=j%32;let k=row*1024+h*64+d;let a=q[k];let b=q[k+32];let cs=angles[pos*32+d];
          let x=a*cs.x-b*cs.y;let y=b*cs.x+a*cs.y;
          if(h<8){q[k]=x;q[k+32]=y;}else{let off=(h-8)*64+d;
            cache[base+off]=x;cache[base+off+32]=y;cache[1572864+base+off]=q[k+256];cache[1572864+base+off+32]=q[k+288];}
        }}`),
      this.kernel([["q",T],M,["cache",T],["y",F,true]],`
        var<workgroup> scores:array<f32,384>;var<workgroup> reduce:array<f32,64>;
        `+wg+`{
          let row=g.y;let h=g.x;let slot=idx[row].y;let pos=idx[row].z;let n=min(pos+1,384u);let start=pos+1-n;
          let base=slot*384*64+h/2*16;let qo=row*256+h*16;var peak=-3.4e38f;
          for(var j=i;j<n;j+=64){let k=base+(start+j)%384*64;var s=0.f;
            for(var d=0u;d<16;d++){s+=dot(q[qo+d],cache[k+d]);}
            scores[j]=s*0.125;peak=max(peak,scores[j]);}
          reduce[i]=peak;workgroupBarrier();
          for(var stride=32u;stride>0;stride/=2){if(i<stride){reduce[i]=max(reduce[i],reduce[i+stride]);}workgroupBarrier();}
          let globalPeak=reduce[0];workgroupBarrier();var total=0.f;
          for(var j=i;j<n;j+=64){scores[j]=exp(scores[j]-globalPeak);total+=scores[j];}
          reduce[i]=total;workgroupBarrier();
          for(var stride=32u;stride>0;stride/=2){if(i<stride){reduce[i]+=reduce[i+stride];}workgroupBarrier();}
          var value=0.f;for(var j=0u;j<n;j++){let k=393216+base+(start+j)%384*64;value+=scores[j]*cache[k+i/4][i%4];}
          y[row*512+h*64+i]=value/reduce[0];}`),
      this.kernel([["a",T],["y",T,true]],wg+`{for(var k=i;k<320;k+=64){let v=a[g.x*640+k];
          y[g.x*320+k]=v*a[g.x*640+320+k]/(vec4<f32>(1)+exp(-v));}}`),
      this.kernel([["scores",F],["chunks","vec2<u32>",true]],`
        // A global top-32 token must also be in the top 32 of its own tile.
        var<workgroup> keys:array<vec2<u32>,256>;
        fn better(a:vec2<u32>, b:vec2<u32>)->bool {
          return a.x>b.x || (a.x==b.x && a.y<b.y);
        }
        @compute @workgroup_size(128) fn main(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3<u32>){
          for(var j=i;j<256;j+=128){
            let id=g.x*256+j;
            let bits=bitcast<u32>(scores[g.y*6400+id]);
            let key=select(~bits,bits^0x80000000,(bits&0x80000000)==0);
            keys[j]=vec2<u32>(select(0u,key,id>=2),id);
          }
          workgroupBarrier();
          for(var size=2u;size<=256;size*=2){
            for(var distance=size/2;distance>0;distance/=2){
              let low=2*i-(i&(distance-1));
              let high=low+distance;
              let a=keys[low];let b=keys[high];
              if(better(b,a)==((low&size)==0)){keys[low]=b;keys[high]=a;}
              workgroupBarrier();
            }
          }
          if(i<32){chunks[(g.y*25+g.x)*32+i]=keys[i];}
        }`),
      this.kernel([["chunks","vec2<u32>"],["settings","vec2<f32>"],["randoms",F],
        ["idx","vec4<u32>",true],["tokens","u32",true]],`
        // Merge the sorted tile lists. Consume one seeded random value per token.
        fn score(key:u32)->f32 {return bitcast<f32>(select(~key,key^0x80000000,(key&0x80000000)!=0));}
        @compute @workgroup_size(1) fn main(@builtin(workgroup_id) g:vec3<u32>){
          let row=g.x;
          let index=idx[row];
          let step=index.z-u32(settings[row].y);
          let base=row*800;
          var token=2u;
          if(index.w!=0){
            var offsets:array<u32,25>;
            var ids:array<u32,32>;
            var probabilities:array<f32,32>;
            let temperature=settings[row].x;
            let count=select(1u,32u,temperature>0);
            var peak=0.f;var total=0.f;
            for(var k=0u;k<count;k++){
              var best=vec2<u32>(0,0xffffffff);var source=0u;
              for(var tile=0u;tile<25;tile++){
                let a=chunks[base+tile*32+offsets[tile]];
                if(a.x>best.x || (a.x==best.x && a.y<best.y)){best=a;source=tile;}
              }
              offsets[source]++;
              ids[k]=best.y;
              if(k==0){peak=score(best.x);}
              if(temperature>0){probabilities[k]=exp((score(best.x)-peak)/temperature);total+=probabilities[k];}
            }
            token=ids[0];
            if(temperature>0){
              var draw=randoms[row*${GPU_DECODE_STEPS}u+step]*total;
              token=ids[31];
              for(var k=0u;k<32;k++){draw-=probabilities[k];if(draw<=0){token=ids[k];break;}}
            }
          }
          idx[row]=vec4<u32>(token,index.y,index.z+1,select(0u,index.w-1,token!=2));
          tokens[row*${GPU_DECODE_STEPS}u+step]=token;
        }`)
    ]);
    const tensor=dim=>this.buffer(32*dim*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    const x=tensor(512), normal=tensor(512), joined=tensor(1024), mix=tensor(512), gates=tensor(2560), hidden=tensor(1280);
    const storageCopy=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST;
    this.meta=this.buffer(32*16);
    this.output=this.buffer(32*6400*4,storageCopy);
    this.read=this.buffer(32*6400*4,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    this.settings=this.buffer(16*8);
    this.randoms=this.buffer(16*GPU_DECODE_STEPS*4);
    this.tokens=this.buffer(16*GPU_DECODE_STEPS*4,storageCopy);
    const chunks=this.buffer(16*25*32*8);
    this.sortBlocks=sortBlocks(this.output,chunks);
    this.pickToken=pickToken(chunks,this.settings,this.randoms,this.meta,this.tokens);
    this.scratch=this.buffer(384*256*4,GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST);
    const angles=new Float32Array(1024*32*2);
    for(let p=0;p<1024;p++)for(let i=0;i<32;i++){const a=p*10000**(-i/32);angles[(p*32+i)*2]=Math.cos(a);angles[(p*32+i)*2+1]=Math.sin(a);}
    const rope=this.buffer(angles.byteLength);this.device.queue.writeBuffer(rope,0,angles);
    // The checkpoint schema lists the original bfloat16 byte lengths.
    this.weights=schema.sizes.map(size=>this.buffer(size));
    this.embed=embed(this.weights[0],this.meta,x);
    this.blocks=Array.from({length:8},(_,i)=>{
      const [att,ff,q,p,g,d]=this.weights.slice(1+6*i,7+6*i);
      const cache=this.buffer(2*16*384*256*4,storageCopy);
      return {cache,att:norm(att,x,normal),q:qkv(q,normal,joined),rotate:rotate(joined,this.meta,rope,cache),
        attention:attention(joined,this.meta,cache,mix),p:proj(p,mix,x),ff:norm(ff,x,normal),
        g:gate(g,normal,gates),silu:silu(gates,hidden),d:down(d,hidden,x)};
    });
    this.norm=norm(this.weights.at(-1),x,normal);
    this.head=head(this.weights[0],normal,this.output);
    this.headRow=this.buffer(512*4,storageCopy);
    // For a shared prompt the vocabulary projection only needs the final row.
    this.normal=normal;
    this.headLast=head(this.weights[0],this.headRow,this.output);
  }
  async upload(parts) {
    this.weights.forEach((buffer,i)=>this.device.queue.writeBuffer(buffer,0,parts[i]));
    await this.device.queue.onSubmittedWorkDone();
    if(this.lost)throw Error(this.lost);
  }
  reset(slot){this.lengths[slot]=0;}
  copy(source,others) {
    if(!others.length)return;
    const encoder=this.device.createCommandEncoder(), stride=384*256*4, n=this.lengths[source];
    for(const {cache} of this.blocks)for(const base of [0,16*stride]){
      const bytes=Math.min(n,384)*256*4;
      encoder.copyBufferToBuffer(cache,base+source*stride,this.scratch,0,bytes);
      for(const dest of others)encoder.copyBufferToBuffer(this.scratch,0,cache,base+dest*stride,bytes);
    }
    this.device.queue.submit([encoder.finish()]);
    for(const dest of others)this.lengths[dest]=n;
  }
  forward(pass,n) {
    this.embed(pass,n);
    for(const b of this.blocks){
      b.att(pass,n);b.q(pass,128,n);b.rotate(pass,n);b.attention(pass,8,n);b.p(pass,64,n);
      b.ff(pass,n);b.g(pass,320,n);b.silu(pass,n);b.d(pass,64,n);
    }
  }
  async readback(enc,source,bytes,Type) {
    enc.copyBufferToBuffer(source,0,this.read,0,bytes);
    this.device.queue.submit([enc.finish()]);
    await this.read.mapAsync(GPUMapMode.READ,0,bytes);
    try{return new Type(this.read.getMappedRange(0,bytes).slice(0));}
    finally{this.read.unmap();}
  }
  async decode(active,steps) {
    if(this.lost)throw Error(this.lost);
    const n=active.length, meta=new Uint32Array(n*4), settings=new Float32Array(n*2);
    const randoms=new Float32Array(n*GPU_DECODE_STEPS);
    active.forEach(([job,lane],i)=>{
      const position=this.lengths[lane.slot];
      meta.set([lane.last,lane.slot,position,Math.min(steps,job.limit-lane.tokens)],i*4);
      settings.set([job.temp,position],i*2);
      if(job.temp>0)for(let k=0;k<steps;k++)randoms[i*GPU_DECODE_STEPS+k]=lane.rng();
      this.lengths[lane.slot]+=steps;
    });
    const queue=this.device.queue;
    queue.writeBuffer(this.meta,0,meta);
    queue.writeBuffer(this.settings,0,settings);
    queue.writeBuffer(this.randoms,0,randoms);
    const enc=this.device.createCommandEncoder(),pass=enc.beginComputePass();
    for(let step=0;step<steps;step++){
      this.forward(pass,n);
      this.norm(pass,n);
      this.head(pass,800,n);
      this.sortBlocks(pass,25,n);
      this.pickToken(pass,n);
    }
    pass.end();
    return this.readback(enc,this.tokens,n*GPU_DECODE_STEPS*4,Uint32Array);
  }
  async advance(slots,ids,mode) {
    if(this.lost)throw Error(this.lost);
    const n=ids.length, meta=new Uint32Array(n*4);
    for(let i=0;i<n;i++){const slot=slots[i];meta.set([ids[i],slot,this.lengths[slot]++,0],i*4);}
    this.device.queue.writeBuffer(this.meta,0,meta);
    const enc=this.device.createCommandEncoder();let pass=enc.beginComputePass();
    this.forward(pass,n);
    if(mode){
      this.norm(pass,n);
      if(mode===2 && n>1){
        pass.end();enc.copyBufferToBuffer(this.normal,(n-1)*512*4,this.headRow,0,512*4);
        pass=enc.beginComputePass();this.headLast(pass,800);
      }else this.head(pass,800,n);
    }
    pass.end();
    if(mode)return this.readback(enc,this.output,(mode===2?1:n)*6400*4,Float32Array);
    this.device.queue.submit([enc.finish()]);
  }
}
