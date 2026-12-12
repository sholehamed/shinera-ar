// Unified source-frame mask adapter for binary semantic models.
// Each connected foreground component becomes an independent render instance.
export const PROFILES=Object.freeze({
 yolo:{label:'YOLOv8s • reference',file:'nail-seg.onnx',format:'onnx'},
 deep:{label:'Deep MobileNet',file:'deep_mobilenet.tflite',format:'tflite'},
 mobile:{label:'MobileNetV2 256',file:'256_Nail_Segmentation_MobileNetV2.tflite',format:'tflite'}
});
export function semanticShape(shape){
 if(shape.length===4&&shape[0]===1&&shape[3]===1)return [shape[1],shape[2]];
 if(shape.length===3&&shape[0]===1)return [shape[1],shape[2]];
 if(shape.length===2)return shape;
 throw Error('Expected single-channel semantic output [1,H,W,1], [1,H,W] or [H,W]');
}
export function semanticInstances(data,shape,threshold=.5,minArea=8){
 const [h,w]=semanticShape(shape);if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||data.length!==w*h)throw Error('Invalid semantic output');
 const seen=new Uint8Array(w*h),queue=new Int32Array(w*h),regions=[];
 for(let i=0;i<data.length;i++){
  if(seen[i]||!(data[i]>threshold))continue;
  let head=0,tail=1,x0=w,x1=0,y0=h,y1=0,score=0;queue[0]=i;seen[i]=1;
  while(head<tail){
   const j=queue[head++],x=j%w,y=Math.floor(j/w);x0=Math.min(x0,x);x1=Math.max(x1,x+1);y0=Math.min(y0,y);y1=Math.max(y1,y+1);score+=data[j];
   for(const k of [x>0?j-1:-1,x+1<w?j+1:-1,y>0?j-w:-1,y+1<h?j+w:-1]){
    if(k>=0&&!seen[k]&&data[k]>threshold){seen[k]=1;queue[tail++]=k;}
   }
  }
  if(tail>=minArea)regions.push({x0,x1,y0,y1,score:score/tail,area:tail,indices:queue.slice(0,tail)});
 }
 return regions.sort((a,b)=>b.area-a.area).slice(0,30).map(r=>{
  const mask=new Float32Array(w*h).fill(-20);for(const j of r.indices)mask[j]=20;
  // Coordinate space normalized to a square of side 1, for existing renderer.
  return {x1:r.x0/w,x2:r.x1/w,y1:r.y0/h,y2:r.y1/h,mask,pw:w,ph:h,score:r.score,cls:0};
 });
}
export function semanticGeometry(w,h){return {size:1,x:0,y:0,rw:1,rh:1,sx:1/w,sy:1/h};}
export function validateLiteInput(inputs){
 const v=inputs?.[0],s=v?.shape;
 if(inputs?.length!==1||!s||s.length!==4||s[0]!==1||s[3]!==3||!s.slice(1,3).every(n=>Number.isInteger(n)&&n>0&&n<=1024)||v.dtype!=='float32')throw Error('Expected one float32 NHWC RGB input [1,H,W,3]');
 return {height:s[1],width:s[2]};
}
export function median(values){if(!values.length)return null;const a=[...values].sort((a,b)=>a-b),i=Math.floor(a.length/2);return a.length%2?a[i]:(a[i-1]+a[i])/2;}
