import {PROFILES,semanticInstances,semanticGeometry,median} from './segmentation.mjs';
import {openLite} from './lite.mjs';
import {letterbox,decode,rasterize,onnxInputShape,resolveInputSize,maskBounds,chooseWasmThreads} from './yolo.mjs';
const $=id=>document.getElementById(id),view=$('view'),ctx=view.getContext('2d'),src=document.createElement('canvas'),sctx=src.getContext('2d',{willReadFrequently:true}),input=document.createElement('canvas'),ictx=input.getContext('2d',{willReadFrequently:true});let ort,session,stream,active=false,busy=false,hasImage=false,geo,hits=[],last=null,epoch=0,inputShape=null,backend='wasm',threadCount=1,modelBuffer=null,inputData=null,maskCache=new WeakMap(),lite=null,profile='yolo',loadedName='',bench=new Map(),sampleIsPhoto=false,modelSerial=0;
const status=t=>$('status').textContent=t;const error=e=>status('خطا: '+(e.message||e));
function buttons(){$('profile').disabled=busy||active;$('model').disabled=busy||active;$('conf').disabled=!!lite;$('benchmark').disabled=busy||active||!session||!sampleIsPhoto;$('camera').disabled=busy;$('save').disabled=!hasImage||busy;$('engine').disabled=busy||active||PROFILES[$('profile').value].format==='tflite';$('run').disabled=!session||!hasImage||busy;$('load').disabled=busy;$('loadHosted').disabled=busy;$('photo').disabled=busy;}
const runtimes=new Map();
function engineLabel(){return backend==='tflite'?'TFLite WASM · '+threadCount+' requested thread(s)':backend==='webgpu'?'WebGPU (WASM fallback operators)':'WASM · '+threadCount+' thread(s)';}
async function loadRuntime(gpu){
 const key=gpu?'gpu':'cpu';
 if(runtimes.has(key))return runtimes.get(key);
 const local=new URL('./vendor/ort/',import.meta.url).href,cdn='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
 const file=gpu?'ort.webgpu.min.mjs':'ort.min.mjs';
 let runtime,base=local;
 try{runtime=await import(local+file);}catch{base=cdn;runtime=await import(cdn+file);}
 runtime.env.wasm.wasmPaths=base;
 const threads=chooseWasmThreads(globalThis.crossOriginIsolated,navigator.hardwareConcurrency);
 runtime.env.wasm.numThreads=threads;
 const result={runtime,threads};runtimes.set(key,result);return result;
}
async function openSession(buffer,requested){
 let warning='';
 if(requested!=='cpu'&&navigator.gpu){
  try{
   if(!await navigator.gpu.requestAdapter())throw Error('GPU adapter unavailable');
   const {runtime,threads}=await loadRuntime(true);
   const session=await runtime.InferenceSession.create(buffer,{executionProviders:['webgpu','wasm'],graphOptimizationLevel:'all'});
   return {session,runtime,threads,backend:'webgpu',warning};
  }catch(e){warning='WebGPU unavailable; CPU fallback';console.warn('WebGPU initialization failed',e);}
 }else if(requested!=='cpu')warning='WebGPU unavailable; CPU fallback';
 const {runtime,threads}=await loadRuntime(false);
 const session=await runtime.InferenceSession.create(buffer,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
 return {session,runtime,threads,backend:'wasm',warning};
}
async function runInference(data,size){
 const invoke=()=>session.run({[session.inputNames[0]]:new ort.Tensor('float32',data,[1,3,size,size])});
 try{return await invoke();}catch(e){
  if(backend!=='webgpu'||!modelBuffer)throw e;
  console.warn('WebGPU inference failed; switching to CPU',e);
  const old=session,opened=await openSession(modelBuffer,'cpu');
  session=opened.session;ort=opened.runtime;backend=opened.backend;threadCount=opened.threads;modelBuffer=null;
  try{await old.release();}catch(e){console.warn(e);}
  return await invoke();
 }
}

async function loadModel(useHosted=false){
  if(busy)return;
  const f=$('model').files[0];
  const selected=$('profile').value,info=PROFILES[selected];
  if(!useHosted&&!f)return status('فایل '+info.format+' را انتخاب کنید.');
  if(!useHosted&&!f.name.toLowerCase().endsWith('.'+info.format))return status('فرمت فایل با مدل انتخاب‌شده مطابقت ندارد.');
  stop();busy=true;buttons();
  try{
    status('در حال بارگذاری runtime و مدل…');
    let buffer;
    if(useHosted){
      const response=await fetch('./models/'+info.file);
      if(!response.ok)throw Error('مدل روی سرور موجود نیست. فایل مدل را دستی انتخاب کنید.');
      buffer=await response.arrayBuffer();
    }else buffer=await f.arrayBuffer();
    const requested=$('engine').value,select=$('size');
    let next,opened,shape,config,nextLite;
    if(info.format==='tflite'){
      nextLite=await openLite(buffer);next=nextLite.model;
      config={size:nextLite.width,fixed:true};shape=null;
      opened={backend:'tflite',threads:nextLite.threads,runtime:null,warning:''};
    }else{
      opened=await openSession(buffer,requested);next=opened.session;
      try{shape=onnxInputShape(buffer,next.inputNames[0]);config=resolveInputSize(shape,+select.value);}
      catch(e){await next.release();throw e;}
    }
    if(lite)lite.release();else if(session)await session.release();
    session=next;lite=nextLite||null;profile=selected;loadedName=info.label+(useHosted?' / server':' / '+f.name);modelSerial++;ort=opened.runtime;backend=opened.backend;threadCount=opened.threads;modelBuffer=backend==='webgpu'?buffer:null;inputShape=shape;hits=[];last=null;geo=null;maskCache=new WeakMap();
    if(!Array.from(select.options).some(o=>+o.value===config.size))select.add(new Option(String(config.size),String(config.size)));
    select.value=String(config.size);select.disabled=config.fixed;
    $('loaded').textContent=loadedName;
    status('مدل آماده: '+config.size+' × '+(lite?lite.height:config.size)+' | '+engineLabel()+(opened.warning?' | '+opened.warning:''));render();
  }catch(e){error(e);}finally{busy=false;buttons();}
}
$('load').onclick=()=>loadModel(false);
$('loadHosted').onclick=()=>loadModel(true);
$('profile').onchange=()=>{const info=PROFILES[$('profile').value];$('model').value='';$('model').accept='.'+info.format;$('modelHint').textContent=info.file;$('engine').disabled=info.format==='tflite'||busy||active;};
function capture(im,w,h){const scale=Math.min(1,720/Math.max(w,h));src.width=Math.max(1,Math.round(w*scale));src.height=Math.max(1,Math.round(h*scale));sctx.drawImage(im,0,0,src.width,src.height);hasImage=true;}
$('photo').onchange=async()=>{const f=$('photo').files[0];if(!f)return;stop();try{const im=await createImageBitmap(f);capture(im,im.width,im.height);im.close();sampleIsPhoto=true;bench.clear();renderBench();hits=[];last=null;render();buttons();if(session)await run();}catch(e){error(e);}};
function stop(){active=false;epoch++;if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('video').srcObject=null;buttons();}
$('stop').onclick=stop;$('camera').onclick=async()=>{if(busy)return;if(!session)return status('ابتدا مدل را بارگذاری کنید.');stop();const token=epoch;try{const next=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:640},height:{ideal:480}},audio:false});if(token!==epoch){next.getTracks().forEach(t=>t.stop());return;}stream=next;sampleIsPhoto=false;bench.clear();renderBench();$('video').srcObject=stream;await $('video').play();if(token!==epoch)return;active=true;buttons();loop(token);}catch(e){error(e);}};
async function loop(token){if(!active||token!==epoch)return;const v=$('video');if(!busy&&v.videoWidth){capture(v,v.videoWidth,v.videoHeight);hits=[];last=null;ctx.canvas.width=src.width;ctx.canvas.height=src.height;ctx.drawImage(src,0,0);await run(token);}if(active&&token===epoch)setTimeout(()=>loop(token),0);}
function renderBench(){
 const tbody=$('results');tbody.replaceChildren();
 for(const entry of bench.values()){
  const tr=document.createElement('tr');for(const value of [entry.name,entry.engine,entry.samples.length,Math.round(median(entry.samples.map(s=>s.inference)))+' ms',Math.round(median(entry.samples.map(s=>s.total)))+' ms',entry.samples.at(-1).count]){
   const td=document.createElement('td');td.textContent=value;tr.append(td);
  }tbody.append(tr);
 }
 $('benchEmpty').hidden=bench.size>0;
}
function decodeLast(){
 if(!last)return;
 hits=last.semantic?semanticInstances(last.semantic.data,last.semantic.shape,+$('mask').value):decode(last.pred,last.proto,geo,+$('conf').value);
 maskCache=new WeakMap();
}
async function run(token=epoch,record=false){
 if(busy||!session||!hasImage)return false;
 busy=true;buttons();const t=performance.now();
 try{
  const size=lite?lite.width:resolveInputSize(inputShape,+$('size').value).size,h=lite?lite.height:size;
  const nextGeo=lite?semanticGeometry(src.width,src.height):letterbox(src.width,src.height,size);
  if(input.width!==size||input.height!==h){input.width=size;input.height=h;}
  if(lite)ictx.drawImage(src,0,0,size,h);else{
   ictx.fillStyle='rgb(114,114,114)';ictx.fillRect(0,0,size,size);ictx.drawImage(src,nextGeo.x,nextGeo.y,nextGeo.rw,nextGeo.rh);
  }
  const rgba=ictx.getImageData(0,0,size,h).data,n=size*h,data=inputData?.length===n*3?inputData:(inputData=new Float32Array(n*3));
  for(let i=0;i<n;i++){if(lite){data[i*3]=rgba[4*i]/255;data[i*3+1]=rgba[4*i+1]/255;data[i*3+2]=rgba[4*i+2]/255;}else{data[i]=rgba[4*i]/255;data[n+i]=rgba[4*i+1]/255;data[2*n+i]=rgba[4*i+2]/255;}}
  const p=performance.now(),outputs=lite?await lite.infer(data):await runInference(data,size),q=performance.now();
  if(token!==epoch)return false;
  geo=nextGeo;
  if(lite)last={semantic:outputs};else{
   const list=Object.values(outputs),pred=list.find(x=>x.dims.length===3),proto=list.find(x=>x.dims.length===4);
   if(!pred||!proto)throw Error('مدل باید دو خروجی خام prediction و prototype داشته باشد.');last={pred,proto};
  }
  decodeLast();const d=performance.now();render();const e=performance.now();
  const total=e-t, inference=q-p;
  $('stats').textContent=hits.length+' ناخن | '+engineLabel()+' | '+Math.round(total)+' ms / frame';
  $('latency').textContent=Math.round(inference)+' ms';$('fps').textContent=(1000/Math.max(1,total)).toFixed(1);$('count').textContent=hits.length;
  $('timing').textContent='Prep '+Math.round(p-t)+' ms · Decode '+Math.round(d-q)+' ms · Render '+Math.round(e-d)+' ms';
  if(record&&sampleIsPhoto){const key=modelSerial+'|'+engineLabel()+'|'+size+'x'+h+'|'+$('conf').value+'|'+$('mask').value;const entry=bench.get(key)||{name:loadedName+' · '+size+'×'+h,engine:engineLabel(),samples:[]};entry.samples.push({inference,total,count:hits.length});bench.set(key,entry);renderBench();}
  status('تشخیص انجام شد.');return true;
 }catch(e){error(e);if(active)stop();return false;}finally{busy=false;buttons();}
}
$('benchmark').onclick=async()=>{if(busy||active||!sampleIsPhoto)return;const token=epoch;for(let i=0;i<3;i++){if(token!==epoch||!await run(token,true))break;}};
$('clearBench').onclick=()=>{bench.clear();renderBench();};

$('run').onclick=()=>run();function render(){if(!hasImage)return;view.width=src.width;view.height=src.height;ctx.drawImage(src,0,0);if(!geo||!hits.length||$('mode').value==='raw')return;const w=src.width,h=src.height,im=ctx.getImageData(0,0,w,h),mode=$('mode').value,hex=$('color').value,base=[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)),used=new Uint8Array(w*h);for(const [k,hit] of hits.entries()){const threshold=+$('mask').value;let cached=maskCache.get(hit);if(!cached||cached.threshold!==threshold||cached.w!==w||cached.h!==h){cached={threshold,w,h,mask:rasterize(hit,geo,w,h,threshold),bounds:maskBounds(hit,geo,w,h)};maskCache.set(hit,cached);}const {mask,bounds}=cached;const c=mode==='debug'?[[65,220,165],[250,180,60],[100,150,255],[240,90,170]][k%4]:base;for(let y=bounds.y0;y<bounds.y1;y++)for(let x=bounds.x0;x<bounds.x1;x++){const i=y*w+x;if(!mask[i]||used[i])continue;used[i]=1;const j=i*4,lum=.2126*im.data[j]+.7152*im.data[j+1]+.0722*im.data[j+2],f=mode==='debug'?1:.45+lum/255,alpha=mode==='debug'?.48:.78;for(let q=0;q<3;q++)im.data[j+q]=im.data[j+q]*(1-alpha)+Math.min(255,c[q]*f)*alpha;}}ctx.putImageData(im,0,0);if(mode==='debug'){ctx.strokeStyle='#56e2b2';ctx.fillStyle='#56e2b2';ctx.lineWidth=2;ctx.font='12px sans-serif';for(const hit of hits){const x=(hit.x1-geo.x)/geo.sx,y=(hit.y1-geo.y)/geo.sy,bw=(hit.x2-hit.x1)/geo.sx,bh=(hit.y2-hit.y1)/geo.sy;ctx.strokeRect(x,y,bw,bh);ctx.fillText(Math.round(hit.score*100)+'%',x,Math.max(12,y-3));}}}
for(const id of ['color','mode','mask'])$(id).oninput=()=>{$('mv').value=(+$('mask').value).toFixed(2);if(!busy){if(id==='mask'&&last?.semantic)decodeLast();render();}};$('conf').oninput=()=>{$('cv').value=(+$('conf').value).toFixed(2);if(last&&!busy){decodeLast();render();}};$('save').onclick=()=>{if(!hasImage)return;view.toBlob(b=>{if(!b)return;const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='shinera-yolo.png';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});};window.addEventListener('pagehide',stop);$('profile').onchange();buttons();for(const swatch of document.querySelectorAll('[data-color]'))swatch.onclick=()=>{$('color').value=swatch.dataset.color;$('color').oninput();};
