import {test} from 'node:test';import assert from 'node:assert/strict';import {letterbox,iou,decode,rasterize} from './yolo.mjs';
const g=letterbox(80,40,80);
function fixture(transpose=false){const rows=Array.from({length:10},()=>[0,0,0,0,0,0]);rows[0]=[40,40,40,30,.9,1];rows[1]=[40,40,40,30,.8,1];rows[2]=[12,40,8,8,.7,1];const data=transpose?rows.flat():Array.from({length:6},(_,c)=>rows.map(r=>r[c])).flat();return [{dims:transpose?[1,10,6]:[1,6,10],data:Float32Array.from(data)},{dims:[1,1,8,8],data:new Float32Array(64).fill(4)}];}
test('letterbox rectangular source',()=>assert.deepEqual([g.rw,g.rh,g.x,g.y],[80,40,0,20]));
test('IoU identical and disjoint',()=>{const a={x1:0,y1:0,x2:5,y2:5};assert.equal(iou(a,a),1);assert.equal(iou(a,{x1:6,y1:6,x2:8,y2:8}),0);});
test('decode raw output plus NMS',()=>{const out=decode(...fixture(),g);assert.equal(out.length,2);assert.equal(out[0].x1,20);assert.equal(out[0].y1,25);});
test('transposed predictions',()=>assert.equal(decode(...fixture(true),g).length,2));
test('confidence threshold',()=>assert.equal(decode(...fixture(),g,.85).length,1));
test('mask unpads and clips bbox',()=>{const [hit]=decode(...fixture(),g);const mask=rasterize(hit,g,80,40);assert.equal(mask[20*80+40],255);assert.equal(mask[0],0);assert.equal(mask.filter(v=>v).length,1200);});
test('negative mask logits rejected',()=>{const [pred,proto]=fixture();proto.data.fill(-4);const [hit]=decode(pred,proto,g);assert.equal(rasterize(hit,g,80,40).some(v=>v),false);});
