import {letterbox,decode,rasterize,onnxInputShape,resolveInputSize,maskBounds,chooseWasmThreads} from './yolo.mjs';
const $=id=>document.getElementById(id),view=$('view'),ctx=view.getContext('2d'),src=document.createElement('canvas'),sctx=src.getContext('2d',{willReadFrequently:true}),input=document.createElement('canvas'),ictx=input.getContext('2d',{willReadFrequently:true});let ort,session,stream,active=false,busy=false,hasImage=false,geo,hits=[],last=null,epoch=0,inputShape=null,backend='wasm',threadCount=1,modelBuffer=null,inputData=null,maskCache=new WeakMap();
const status=t=>$('status').textContent=t;const error=e=>status('خطا: '+(e.message||e));
function buttons(){$('engine').disabled=busy||active;$('run').disabled=!session||!hasImage||busy;$('load').disabled=busy;$('loadHosted').disabled=busy;$('photo').disabled=busy;}
const runtimes=new Map();
function engineLabel(){return backend==='webgpu'?'WebGPU (WASM fallback operators)':'WASM · '+threadCount+' thread(s)';}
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
  if(!useHosted&&!f)return status('فایل ONNX را انتخاب کنید.');
  stop();busy=true;buttons();
  try{
    status('در حال بارگذاری runtime و مدل…');
    let buffer;
    if(useHosted){
      const response=await fetch('./models/nail-seg.onnx');
      if(!response.ok)throw Error('مدل روی سرور موجود نیست. فایل ONNX را دستی انتخاب کنید.');
      buffer=await response.arrayBuffer();
    }else buffer=await f.arrayBuffer();
    const requested=$('engine').value;
    const opened=await openSession(buffer,requested);
    const next=opened.session;
    let shape,config;
    try{shape=onnxInputShape(buffer,next.inputNames[0]);config=resolveInputSize(shape,+$('size').value);}
    catch(e){await next.release();throw e;}
    if(session)await session.release();session=next;ort=opened.runtime;backend=opened.backend;threadCount=opened.threads;modelBuffer=backend==='webgpu'?buffer:null;inputShape=shape;hits=[];last=null;geo=null;maskCache=new WeakMap();
    const select=$('size');if(!Array.from(select.options).some(o=>+o.value===config.size)){select.add(new Option(String(config.size),String(config.size)));}select.value=String(config.size);select.disabled=config.fixed;
    status('مدل بارگذاری شد: '+config.size+' × '+config.size+(config.fixed?' (ابعاد ثابت مدل)':' (ابعاد قابل تنظیم)')+' | '+engineLabel()+(opened.warning?' | '+opened.warning:''));render();
  }catch(e){error(e);}finally{busy=false;buttons();}
}
$('load').onclick=()=>loadModel(false);
$('loadHosted').onclick=()=>loadModel(true);
function capture(im,w,h){const scale=Math.min(1,720/Math.max(w,h));src.width=Math.max(1,Math.round(w*scale));src.height=Math.max(1,Math.round(h*scale));sctx.drawImage(im,0,0,src.width,src.height);hasImage=true;}
$('photo').onchange=async()=>{const f=$('photo').files[0];if(!f)return;stop();try{const im=await createImageBitmap(f);capture(im,im.width,im.height);im.close();hits=[];last=null;render();buttons();if(session)await run();}catch(e){error(e);}};
function stop(){active=false;epoch++;if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('video').srcObject=null;buttons();}
$('stop').onclick=stop;$('camera').onclick=async()=>{if(busy)return;if(!session)return status('ابتدا مدل را بارگذاری کنید.');stop();const token=epoch;try{const next=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:640},height:{ideal:480}},audio:false});if(token!==epoch){next.getTracks().forEach(t=>t.stop());return;}stream=next;$('video').srcObject=stream;await $('video').play();if(token!==epoch)return;active=true;buttons();loop(token);}catch(e){error(e);}};
async function loop(token){if(!active||token!==epoch)return;const v=$('video');if(!busy&&v.videoWidth){capture(v,v.videoWidth,v.videoHeight);hits=[];last=null;ctx.canvas.width=src.width;ctx.canvas.height=src.height;ctx.drawImage(src,0,0);await run(token);}if(active&&token===epoch)setTimeout(()=>loop(token),0);}
async function run(token=epoch){if(busy||!session||!hasImage)return;busy=true;buttons();const t=performance.now();try{const size=resolveInputSize(inputShape,+$('size').value).size;const nextGeo=letterbox(src.width,src.height,size);if(input.width!==size||input.height!==size){input.width=size;input.height=size;}ictx.fillStyle='rgb(114,114,114)';ictx.fillRect(0,0,size,size);ictx.drawImage(src,nextGeo.x,nextGeo.y,nextGeo.rw,nextGeo.rh);const rgba=ictx.getImageData(0,0,size,size).data,n=size*size,data=inputData?.length===n*3?inputData:(inputData=new Float32Array(n*3));for(let i=0;i<n;i++){data[i]=rgba[4*i]/255;data[n+i]=rgba[4*i+1]/255;data[2*n+i]=rgba[4*i+2]/255;}const p=performance.now();const outputs=await runInference(data,size);const q=performance.now();if(token!==epoch)return;const list=Object.values(outputs),pred=list.find(x=>x.dims.length===3),proto=list.find(x=>x.dims.length===4);if(!pred||!proto)throw Error('مدل باید دو خروجی خام prediction و prototype داشته باشد.');geo=nextGeo;last={pred,proto};hits=decode(pred,proto,geo,+$('conf').value);const d=performance.now();render();const e=performance.now();$('stats').textContent=hits.length+' ناخن | '+engineLabel()+' | '+Math.round(e-t)+' ms / frame ('+(1000/Math.max(1,e-t)).toFixed(1)+' max FPS)\nPrep: '+Math.round(p-t)+' ms | Inference: '+Math.round(q-p)+' ms | Decode: '+Math.round(d-q)+' ms | Render: '+Math.round(e-d)+' ms';status('تشخیص انجام شد.');}catch(e){error(e);if(active)stop();}finally{busy=false;buttons();}}
$('run').onclick=()=>run();function render(){if(!hasImage)return;view.width=src.width;view.height=src.height;ctx.drawImage(src,0,0);if(!geo||!hits.length||$('mode').value==='raw')return;const w=src.width,h=src.height,im=ctx.getImageData(0,0,w,h),mode=$('mode').value,hex=$('color').value,base=[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)),used=new Uint8Array(w*h);for(const [k,hit] of hits.entries()){const threshold=+$('mask').value;let cached=maskCache.get(hit);if(!cached||cached.threshold!==threshold||cached.w!==w||cached.h!==h){cached={threshold,w,h,mask:rasterize(hit,geo,w,h,threshold),bounds:maskBounds(hit,geo,w,h)};maskCache.set(hit,cached);}const {mask,bounds}=cached;const c=mode==='debug'?[[65,220,165],[250,180,60],[100,150,255],[240,90,170]][k%4]:base;for(let y=bounds.y0;y<bounds.y1;y++)for(let x=bounds.x0;x<bounds.x1;x++){const i=y*w+x;if(!mask[i]||used[i])continue;used[i]=1;const j=i*4,lum=.2126*im.data[j]+.7152*im.data[j+1]+.0722*im.data[j+2],f=mode==='debug'?1:.45+lum/255,alpha=mode==='debug'?.48:.78;for(let q=0;q<3;q++)im.data[j+q]=im.data[j+q]*(1-alpha)+Math.min(255,c[q]*f)*alpha;}}ctx.putImageData(im,0,0);if(mode==='debug'){ctx.strokeStyle='#56e2b2';ctx.fillStyle='#56e2b2';ctx.lineWidth=2;ctx.font='12px sans-serif';for(const hit of hits){const x=(hit.x1-geo.x)/geo.sx,y=(hit.y1-geo.y)/geo.sy,bw=(hit.x2-hit.x1)/geo.sx,bh=(hit.y2-hit.y1)/geo.sy;ctx.strokeRect(x,y,bw,bh);ctx.fillText(Math.round(hit.score*100)+'%',x,Math.max(12,y-3));}}}
for(const id of ['color','mode','mask'])$(id).oninput=()=>{$('mv').value=(+$('mask').value).toFixed(2);if(!busy)render();};$('conf').oninput=()=>{$('cv').value=(+$('conf').value).toFixed(2);if(last&&!busy){hits=decode(last.pred,last.proto,geo,+$('conf').value);render();}};$('save').onclick=()=>{if(!hasImage)return;view.toBlob(b=>{if(!b)return;const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='shinera-yolo.png';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});};window.addEventListener('pagehide',stop);
