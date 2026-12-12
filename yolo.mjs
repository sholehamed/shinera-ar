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
export function rasterize(hit,geo,w,h,threshold=.5){const out=new Uint8ClampedArray(w*h),{mask,ph,pw}=hit,logit=Math.log(threshold/(1-threshold));for(let y=0;y<h;y++){const iy=geo.y+(y+.5)*geo.rh/h;if(iy<hit.y1||iy>=hit.y2)continue;const py=Math.max(0,Math.min(ph-1,iy/geo.size*ph-.5)),y0=Math.floor(py),y1=Math.min(ph-1,y0+1),dy=py-y0;for(let x=0;x<w;x++){const ix=geo.x+(x+.5)*geo.rw/w;if(ix<hit.x1||ix>=hit.x2)continue;const px=Math.max(0,Math.min(pw-1,ix/geo.size*pw-.5)),x0=Math.floor(px),x1=Math.min(pw-1,x0+1),dx=px-x0;const v=(1-dy)*((1-dx)*mask[y0*pw+x0]+dx*mask[y0*pw+x1])+dy*((1-dx)*mask[y1*pw+x0]+dx*mask[y1*pw+x1]);if(v>logit)out[y*w+x]=255;}}return out;}
