/* Add the numeric fields across photos before computing mask F1
   (2*hit/(ref+pred)), mask PQ (2*iou/(ref+pred)) or tinyHit/tiny.
   Run node seven/parents/geometry.cjs --self-test from the repository root. */
'use strict';
const assert=require('node:assert/strict');
const {score}=require('../evaluate.cjs');

function fieldCount(file,raw,field,w,h){
  assert.equal(raw.length,5*w*h,'Expected interleaved RGB, class and instance ID');
  // Use the canonical one-to-one, same-class mask matches, including exact
  // 0.50 IoU ties. Reference ID 255 excludes pixels from both instance maps.
  const {row,parents}=score(file,raw,field,w,h);
  const left=new Int32Array(256).fill(w),right=new Int32Array(256);
  const top=new Int32Array(256).fill(h),bottom=new Int32Array(256);
  for(let i=0;i<w*h;i++){
    const id=raw[5*i+4];
    if(id===0||id===255||raw[5*i+3]!==2)continue;
    const x=i%w,y=Math.floor(i/w);
    left[id]=Math.min(left[id],x);
    right[id]=Math.max(right[id],x+1);
    top[id]=Math.min(top[id],y);
    bottom[id]=y+1;
  }
  // Measure the full visible reference box, even for disconnected blades.
  let tiny=0,tinyHit=0;
  for(let id=1;id<255;id++){
    if(right[id]===0||Math.max(right[id]-left[id],bottom[id]-top[id])>=30)continue;
    tiny++;
    if(parents.has(id))tinyHit++;
  }
  const total=a=>a[0]+a[1];
  return {file,ref:total(row.gt),pred:total(row.pred),hit:total(row.mask_tp),
    iou:total(row.mask_sum_iou),tiny,tinyHit};
}

function selfTest(){
  function check(w,h,pixels,expected){
    const raw=new Uint8Array(5*w*h);
    const field={ids:new Uint16Array(w*h),semantic:new Uint8Array(w*h)};
    for(const [x,y,g,c,p,q] of pixels){
      const i=y*w+x;
      raw[5*i+4]=g;raw[5*i+3]=c;
      field.ids[i]=p;field.semantic[i]=q;
    }
    const [ref,pred,hit,iou,tiny,tinyHit]=expected,file='synthetic';
    assert.deepEqual(fieldCount(file,raw,field,w,h),{file,ref,pred,hit,iou,tiny,tinyHit});
  }
  check(5,2,[],[0,0,0,0,0,0]);
  // A prediction entirely on ambiguous pixels vanishes. The other mask
  // exactly covers a tiny weed after its ignored extension is removed.
  check(3,1,[[0,0,255,2,17,1],[1,0,255,2,18,2],[2,0,254,2,18,2]],
    [1,1,1,1,1,1]);
  // One split weed and one merged pair of weeds at the match threshold.
  check(4,1,[[0,0,1,2,1,2],[1,0,1,2,2,2],[2,0,2,2,3,2],[3,0,3,2,3,2]],
    [3,3,2,1,3,2]);
  // A class mismatch, a missed weed, a maize hit and an extra detection.
  check(2,2,[[0,0,4,2,1,1],[1,0,5,2,0,0],[0,1,6,1,2,1],[1,1,0,0,3,2]],
    [3,3,1,1,2,0]);
  for(const vertical of [false,true]){
    const pixel=(x,y,id)=>vertical?[y,x,id,2,id,2]:[x,y,id,2,id,2];
    check(vertical?2:30,vertical?30:2,
      [pixel(0,0,1),pixel(28,0,1),pixel(0,1,2),pixel(29,1,2)],
      [2,2,2,2,1,1]);
  }
  console.log('Verified mask matching, ignored IDs and the 29/30-pixel weed boundary.');
}

module.exports={fieldCount};
if(require.main===module){
  assert.equal(process.argv[2],'--self-test');
  selfTest();
}
