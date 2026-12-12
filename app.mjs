import {letterbox,decode,rasterize,onnxInputShape,resolveInputSize} from './yolo.mjs';
const $=id=>document.getElementById(id),view=$('view'),ctx=view.getContext('2d'),src=document.createElement('canvas'),sctx=src.getContext('2d',{willReadFrequently:true}),input=document.createElement('canvas'),ictx=input.getContext('2d',{willReadFrequently:true});let ort,session,stream,active=false,busy=false,hasImage=false,geo,hits=[],last=null,epoch=0,inputShape=null;
const status=t=>$('status').textContent=t;const error=e=>status('خطا: '+(e.message||e));
function buttons(){$('run').disabled=!session||!hasImage||busy;$('load').disabled=busy;$('loadHosted').disabled=busy;$('photo').disabled=busy;}
async function loadModel(useHosted=false){
  if(busy)return;
  const f=$('model').files[0];
  if(!useHosted&&!f)return status('فایل ONNX را انتخاب کنید.');
  stop();busy=true;buttons();
  try{
    status('در حال بارگذاری runtime و مدل…');
    if(!ort){
      const local=new URL('./vendor/ort/',import.meta.url).href;
      const cdn='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
      try{ort=await import(local+'ort.min.mjs');ort.env.wasm.wasmPaths=local;}
      catch{ort=await import(cdn+'ort.min.mjs');ort.env.wasm.wasmPaths=cdn;}
      ort.env.wasm.numThreads=1;
    }
    let buffer;
    if(useHosted){
      const response=await fetch('./models/nail-seg.onnx');
      if(!response.ok)throw Error('مدل روی سرور موجود نیست. فایل ONNX را دستی انتخاب کنید.');
      buffer=await response.arrayBuffer();
    }else buffer=await f.arrayBuffer();
    const next=await ort.InferenceSession.create(buffer,{executionProviders:['wasm']});
    let shape,config;
    try{shape=onnxInputShape(buffer,next.inputNames[0]);config=resolveInputSize(shape,+$('size').value);}
    catch(e){await next.release();throw e;}
    if(session)await session.release();session=next;inputShape=shape;hits=[];last=null;geo=null;
    const select=$('size');if(!Array.from(select.options).some(o=>+o.value===config.size)){select.add(new Option(String(config.size),String(config.size)));}select.value=String(config.size);select.disabled=config.fixed;
    status('مدل بارگذاری شد: '+config.size+' × '+config.size+(config.fixed?' (ابعاد ثابت مدل)':' (ابعاد قابل تنظیم)'));render();
  }catch(e){error(e);}finally{busy=false;buttons();}
}
$('load').onclick=()=>loadModel(false);
$('loadHosted').onclick=()=>loadModel(true);
function capture(im,w,h){const scale=Math.min(1,720/Math.max(w,h));src.width=Math.max(1,Math.round(w*scale));src.height=Math.max(1,Math.round(h*scale));sctx.drawImage(im,0,0,src.width,src.height);hasImage=true;}
$('photo').onchange=async()=>{const f=$('photo').files[0];if(!f)return;stop();try{const im=await createImageBitmap(f);capture(im,im.width,im.height);im.close();hits=[];last=null;render();buttons();if(session)await run();}catch(e){error(e);}};
function stop(){active=false;epoch++;if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('video').srcObject=null;}
$('stop').onclick=stop;$('camera').onclick=async()=>{if(busy)return;if(!session)return status('ابتدا مدل را بارگذاری کنید.');stop();const token=epoch;try{const next=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:640},height:{ideal:480}},audio:false});if(token!==epoch){next.getTracks().forEach(t=>t.stop());return;}stream=next;$('video').srcObject=stream;await $('video').play();if(token!==epoch)return;active=true;loop(token);}catch(e){error(e);}};
async function loop(token){if(!active||token!==epoch)return;const v=$('video');if(!busy&&v.videoWidth){capture(v,v.videoWidth,v.videoHeight);hits=[];last=null;ctx.canvas.width=src.width;ctx.canvas.height=src.height;ctx.drawImage(src,0,0);await run(token);}if(active&&token===epoch)setTimeout(()=>loop(token),30);}
async function run(token=epoch){if(busy||!session||!hasImage)return;busy=true;buttons();const t=performance.now();try{const size=resolveInputSize(inputShape,+$('size').value).size;const nextGeo=letterbox(src.width,src.height,size);input.width=input.height=size;ictx.fillStyle='rgb(114,114,114)';ictx.fillRect(0,0,size,size);ictx.drawImage(src,nextGeo.x,nextGeo.y,nextGeo.rw,nextGeo.rh);const rgba=ictx.getImageData(0,0,size,size).data,n=size*size,data=new Float32Array(n*3);for(let i=0;i<n;i++){data[i]=rgba[4*i]/255;data[n+i]=rgba[4*i+1]/255;data[2*n+i]=rgba[4*i+2]/255;}const outputs=await session.run({[session.inputNames[0]]:new ort.Tensor('float32',data,[1,3,size,size])});if(token!==epoch)return;const list=Object.values(outputs),pred=list.find(x=>x.dims.length===3),proto=list.find(x=>x.dims.length===4);if(!pred||!proto)throw Error('مدل باید دو خروجی خام prediction و prototype داشته باشد.');geo=nextGeo;last={pred,proto};hits=decode(pred,proto,geo,+$('conf').value);render();$('stats').textContent=hits.length+' ناخن | '+Math.round(performance.now()-t)+' ms / frame | WASM';status('تشخیص انجام شد.');}catch(e){error(e);if(active)stop();}finally{busy=false;buttons();}}
$('run').onclick=()=>run();function render(){if(!hasImage)return;view.width=src.width;view.height=src.height;ctx.drawImage(src,0,0);if(!geo||!hits.length||$('mode').value==='raw')return;const w=src.width,h=src.height,im=ctx.getImageData(0,0,w,h),mode=$('mode').value,hex=$('color').value,base=[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)),used=new Uint8Array(w*h);for(const [k,hit] of hits.entries()){const mask=rasterize(hit,geo,w,h,+$('mask').value);const c=mode==='debug'?[[65,220,165],[250,180,60],[100,150,255],[240,90,170]][k%4]:base;for(let i=0;i<mask.length;i++){if(!mask[i]||used[i])continue;used[i]=1;const j=i*4,lum=.2126*im.data[j]+.7152*im.data[j+1]+.0722*im.data[j+2],f=mode==='debug'?1:.45+lum/255,alpha=mode==='debug'?.48:.78;for(let q=0;q<3;q++)im.data[j+q]=im.data[j+q]*(1-alpha)+Math.min(255,c[q]*f)*alpha;}}ctx.putImageData(im,0,0);if(mode==='debug'){ctx.strokeStyle='#56e2b2';ctx.fillStyle='#56e2b2';ctx.lineWidth=2;ctx.font='12px sans-serif';for(const hit of hits){const x=(hit.x1-geo.x)/geo.sx,y=(hit.y1-geo.y)/geo.sy,bw=(hit.x2-hit.x1)/geo.sx,bh=(hit.y2-hit.y1)/geo.sy;ctx.strokeRect(x,y,bw,bh);ctx.fillText(Math.round(hit.score*100)+'%',x,Math.max(12,y-3));}}}
for(const id of ['color','mode','mask'])$(id).oninput=()=>{$('mv').value=(+$('mask').value).toFixed(2);if(!busy)render();};$('conf').oninput=()=>{$('cv').value=(+$('conf').value).toFixed(2);if(last&&!busy){hits=decode(last.pred,last.proto,geo,+$('conf').value);render();}};$('save').onclick=()=>{if(!hasImage)return;view.toBlob(b=>{if(!b)return;const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='shinera-yolo.png';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);});};window.addEventListener('pagehide',stop);
