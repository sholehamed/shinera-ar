export function letterbox(w,h,size){const scale=Math.min(size/w,size/h),rw=Math.round(w*scale),rh=Math.round(h*scale);return {w,h,size,rw,rh,x:Math.floor((size-rw)/2),y:Math.floor((size-rh)/2),sx:rw/w,sy:rh/h};}
export function iou(a,b){const x=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1)),y=Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1));const i=x*y;return i/((a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-i||1);}
export function decode(pred,proto,geo,conf=.35,nms=.45){
 const [batch,m,ph,pw]=proto.dims;if(batch!==1||m<1||ph<1||pw<1||pred.dims.length!==3||pred.dims[0]!==1)throw Error('Unsupported output dimensions');
 const [,a,b]=pred.dims;let channels,n,at;
 if(a<b){channels=a;n=b;at=(c,i)=>pred.data[c*n+i];}else{channels=b;n=a;at=(c,i)=>pred.data[i*channels+c];}
 const nc=channels-4-m;if(nc<1||nc>1000)throw Error('Expected raw YOLOv8 segmentation outputs (no embedded NMS)');
 const hits=[];for(let i=0;i<n;i++){let score=-Infinity,cls=0;for(let c=0;c<nc;c++){const s=at(c+4,i);if(s>score){score=s;cls=c;}}if(!Number.isFinite(score)||score<conf)continue;
 const x=at(0,i),y=at(1,i),w=at(2,i),h=at(3,i);if(![x,y,w,h].every(Number.isFinite)||w<=0||h<=0)continue;const x1=Math.max(geo.x,x-w/2),y1=Math.max(geo.y,y-h/2),x2=Math.min(geo.x+geo.rw,x+w/2),y2=Math.min(geo.y+geo.rh,y+h/2);if(x2<=x1||y2<=y1)continue;
 hits.push({x1,y1,x2,y2,score,cls,coeff:Array.from({length:m},(_,k)=>at(4+nc+k,i))});}
 hits.sort((a,b)=>b.score-a.score);const keep=[];for(const h of hits.slice(0,300)){if(keep.every(k=>k.cls!==h.cls||iou(h,k)<=nms))keep.push(h);if(keep.length>=30)break;}
 return keep.map(h=>{const mask=new Float32Array(ph*pw);for(let k=0;k<m;k++){const v=h.coeff[k],offset=k*ph*pw;for(let j=0;j<mask.length;j++)mask[j]+=v*proto.data[offset+j];}return {...h,mask,ph,pw};});
}
export function rasterize(hit,geo,w,h,threshold=.5){const out=new Uint8ClampedArray(w*h),{mask,ph,pw}=hit,logit=Math.log(threshold/(1-threshold)),bounds=maskBounds(hit,geo,w,h);for(let y=bounds.y0;y<bounds.y1;y++){const iy=geo.y+(y+.5)*geo.rh/h;if(iy<hit.y1||iy>=hit.y2)continue;const py=Math.max(0,Math.min(ph-1,iy/geo.size*ph-.5)),y0=Math.floor(py),y1=Math.min(ph-1,y0+1),dy=py-y0;for(let x=bounds.x0;x<bounds.x1;x++){const ix=geo.x+(x+.5)*geo.rw/w;if(ix<hit.x1||ix>=hit.x2)continue;const px=Math.max(0,Math.min(pw-1,ix/geo.size*pw-.5)),x0=Math.floor(px),x1=Math.min(pw-1,x0+1),dx=px-x0;const v=(1-dy)*((1-dx)*mask[y0*pw+x0]+dx*mask[y0*pw+x1])+dy*((1-dx)*mask[y1*pw+x0]+dx*mask[y1*pw+x1]);if(v>logit)out[y*w+x]=255;}}return out;}


/** Read ONNX ModelProto.graph.input type/shape without decoding weight tensors. */
export function onnxInputShape(buffer,name){
 const bytes=new Uint8Array(buffer);
 function* fields(start,end){
  let p=start;
  function varint(){let v=0,m=1;for(let i=0;i<10&&p<end;i++){const b=bytes[p++];v+=(b&127)*m;if(!(b&128))return v;m*=128;}throw Error('Invalid ONNX varint');}
  while(p<end){const tag=varint(),id=Math.floor(tag/8),wire=tag%8;if(!id)throw Error('Invalid ONNX field');if(wire===0){yield {id,value:varint()};continue;}let len;if(wire===2)len=varint();else if(wire===1)len=8;else if(wire===5)len=4;else throw Error('Unsupported ONNX wire type');const a=p,b=p+len;if(!Number.isSafeInteger(b)||b>end)throw Error('Truncated ONNX field');p=b;if(wire===2)yield {id,a,b};}
 }
 const sub=(f,id)=>f&&[...fields(f.a,f.b)].find(x=>x.id===id&&x.a!==undefined);
 const graph=sub({a:0,b:bytes.length},7);if(!graph)throw Error('ONNX graph missing');
 const decoder=new TextDecoder();
 for(const f of fields(graph.a,graph.b)){
  if(f.id!==11||f.a===undefined)continue;const n=sub(f,1);if(!n||decoder.decode(bytes.subarray(n.a,n.b))!==name)continue;
  const tensor=sub(sub(f,2),1),shape=sub(tensor,2);if(!shape)throw Error('ONNX input tensor shape missing');
  return [...fields(shape.a,shape.b)].filter(x=>x.id===1&&x.a!==undefined).map(d=>{const val=[...fields(d.a,d.b)].find(x=>x.id===1);return val&&Number.isSafeInteger(val.value)&&val.value>0?val.value:null;});
 }
 throw Error('ONNX input not found: '+name);
}
export function resolveInputSize(shape,selected){
 if(shape.length!==4||(shape[0]!==null&&shape[0]!==1)||(shape[1]!==null&&shape[1]!==3))throw Error('Expected NCHW input [1,3,H,W]');
 const h=shape[2],w=shape[3];if(h!==null&&w!==null&&h!==w)throw Error('Non-square model input not supported');
 const fixed=h??w;const size=fixed??selected;if(!Number.isInteger(size)||size<32||size>2048)throw Error('Unsupported input size');
 return {size,fixed:fixed!==null};
}

/** Bounds in source-pixel coordinates, matching the rasterizer's pixel-center clipping. */
export function maskBounds(hit,geo,w,h){
 const clip=(v,max)=>Math.max(0,Math.min(max,Math.ceil(v-.5)));
 return {x0:clip((hit.x1-geo.x)*w/geo.rw,w),x1:clip((hit.x2-geo.x)*w/geo.rw,w),y0:clip((hit.y1-geo.y)*h/geo.rh,h),y1:clip((hit.y2-geo.y)*h/geo.rh,h)};
}
export function chooseWasmThreads(isolated,cores){
 return isolated?Math.max(1,Math.min(4,Math.ceil((Number.isFinite(cores)&&cores>0?cores:1)/2))):1;
}
