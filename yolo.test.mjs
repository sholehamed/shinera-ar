import {test} from 'node:test';import assert from 'node:assert/strict';import {letterbox,iou,decode,rasterize,onnxInputShape,resolveInputSize,maskBounds,chooseWasmThreads} from './yolo.mjs';
const g=letterbox(80,40,80);
function fixture(transpose=false){const rows=Array.from({length:10},()=>[0,0,0,0,0,0]);rows[0]=[40,40,40,30,.9,1];rows[1]=[40,40,40,30,.8,1];rows[2]=[12,40,8,8,.7,1];const data=transpose?rows.flat():Array.from({length:6},(_,c)=>rows.map(r=>r[c])).flat();return [{dims:transpose?[1,10,6]:[1,6,10],data:Float32Array.from(data)},{dims:[1,1,8,8],data:new Float32Array(64).fill(4)}];}
test('letterbox rectangular source',()=>assert.deepEqual([g.rw,g.rh,g.x,g.y],[80,40,0,20]));
test('IoU identical and disjoint',()=>{const a={x1:0,y1:0,x2:5,y2:5};assert.equal(iou(a,a),1);assert.equal(iou(a,{x1:6,y1:6,x2:8,y2:8}),0);});
test('decode raw output plus NMS',()=>{const out=decode(...fixture(),g);assert.equal(out.length,2);assert.equal(out[0].x1,20);assert.equal(out[0].y1,25);});
test('transposed predictions',()=>assert.equal(decode(...fixture(true),g).length,2));
test('confidence threshold',()=>assert.equal(decode(...fixture(),g,.85).length,1));
test('mask unpads and clips bbox',()=>{const [hit]=decode(...fixture(),g);const mask=rasterize(hit,g,80,40);assert.equal(mask[20*80+40],255);assert.equal(mask[0],0);assert.equal(mask.filter(v=>v).length,1200);});
test('negative mask logits rejected',()=>{const [pred,proto]=fixture();proto.data.fill(-4);const [hit]=decode(pred,proto,g);assert.equal(rasterize(hit,g,80,40).some(v=>v),false);});

const vi=n=>{const a=[];while(n>127){a.push((n%128)|128);n=Math.floor(n/128);}a.push(n);return a;};
const field=(id,data)=>[...vi(id*8+2),...vi(data.length),...data];
const int=(id,n)=>[...vi(id*8),...vi(n)];
function modelFixture(dims){const shape=dims.flatMap(d=>field(1,d===null?field(2,[104]):int(1,d)));const type=field(1,[...int(1,1),...field(2,shape)]);const input=[...field(1,[...new TextEncoder().encode('images')]),...field(2,type)];return Uint8Array.from(field(7,field(11,input))).buffer;}
test('read fixed 768 input from ONNX protobuf',()=>{const shape=onnxInputShape(modelFixture([1,3,768,768]),'images');assert.deepEqual(shape,[1,3,768,768]);assert.deepEqual(resolveInputSize(shape,640),{size:768,fixed:true});});
test('dynamic input permits selected size',()=>{const shape=onnxInputShape(modelFixture([1,3,null,null]),'images');assert.deepEqual(resolveInputSize(shape,416),{size:416,fixed:false});});
test('reject incompatible shape and malformed model',()=>{assert.throws(()=>resolveInputSize([1,3,768,640],640));assert.throws(()=>resolveInputSize([1,1,640,640],640));assert.throws(()=>onnxInputShape(new Uint8Array([58,8,1]).buffer,'images'));});

test('mask bounds match projected box and clamp',()=>{assert.deepEqual(maskBounds({x1:20,y1:25,x2:60,y2:55},g,80,40),{x0:20,x1:60,y0:5,y1:35});assert.deepEqual(maskBounds({x1:-4,y1:0,x2:100,y2:100},g,80,40),{x0:0,x1:80,y0:0,y1:40});});
test('WASM threads require cross-origin isolation and are capped',()=>{assert.equal(chooseWasmThreads(false,8),1);assert.equal(chooseWasmThreads(true,8),4);assert.equal(chooseWasmThreads(true,2),1);assert.equal(chooseWasmThreads(true,undefined),1);});
