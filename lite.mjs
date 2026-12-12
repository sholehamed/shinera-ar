import {validateLiteInput,chooseThreads} from './lite-config.mjs';
let loading;
function script(url){return new Promise((resolve,reject)=>{const s=document.createElement('script');s.src=url;s.crossOrigin='anonymous';s.onload=resolve;s.onerror=()=>{s.remove();reject(Error('Runtime unavailable: '+url));};document.head.append(s);});}
async function initialize(){
 const local=new URL('./vendor/lite/',import.meta.url).href;
 const tfCdn='https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
 const liteCdn='https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/';
 if(!globalThis.tf){try{await script(local+'tf.min.js');}catch{await script(tfCdn);}}
 let base=local+'wasm/';
 if(!globalThis.tflite){try{await script(local+'tf-tflite.min.js');}catch{await script(liteCdn+'dist/tf-tflite.min.js');base=liteCdn+'wasm/';}}
 else base=globalThis.__shineraLiteWasmPath||base;
 globalThis.__shineraLiteWasmPath=base;
 globalThis.tflite.setWasmPath(base);
 await globalThis.tf.setBackend('cpu');await globalThis.tf.ready();
}
export async function openLite(buffer){
 if(!loading)loading=initialize().catch(e=>{loading=null;throw e;});
 await loading;
 const threads=chooseThreads(globalThis.crossOriginIsolated,navigator.hardwareConcurrency);
 const model=await globalThis.tflite.loadTFLiteModel(buffer,{numThreads:threads});
 let input;try{input=validateLiteInput(model.inputs);}catch(e){model.dispose?.();throw e;}
 return {model,...input,threads,async infer(data){
  const tensor=globalThis.tf.tensor4d(data,[1,input.height,input.width,3],'float32');
  let result;try{
   result=model.predict(tensor);const out=typeof result.data==='function'?result:Object.values(result)[0];
   if(!out||!out.shape)throw Error('Missing semantic output');
   return {data:Float32Array.from(await out.data()),shape:[...out.shape]};
  }finally{tensor.dispose();if(result)globalThis.tf.dispose(result);}
 },release(){model.dispose?.();}};
}
