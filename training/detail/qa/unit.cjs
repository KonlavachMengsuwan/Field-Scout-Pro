/* Synthetic boundary and mask-assignment checks. These are software tests only. */
'use strict';
const assert=require('node:assert/strict');
global.Overlap=require('../../overlap/overlap.js');
global.ScoutMix=require('../../cropcount/mix.js');
// The test uses synthetic labels. Only the beet and potato IDs matter here.
const labels=Array.from({length:8},(_,i)=>({id:i===4?18:i===1?7:100+i}));
const Detail=require('../detail.js');
const config={
  potato:{seed:.55,group:.4,single:.7,raw:.2,geo:.5},
  tiny:{floor:.40,cut:.4,blend:.8,limit:30,minArea:84}
};
const w=120,h=96;
const idx=(x,y)=>x+w*y;
function old(entries=[]){
  const masks=new Uint16Array(w*h),items=[];
  for(const [weed,box,score=.9,id=7]of entries){
    const c={id:items.length+1,weed,box,score,extraCrop:false,leaves:[],px:0};
    if(!weed)c.cropID={top:[{id}]};
    for(let y=box[1];y<box[3];y++)for(let x=box[0];x<box[2];x++){
      const i=idx(x,y);if(masks[i])continue;
      masks[i]=c.id;c.px++;
    }
    assert(c.px);
    items.push(c);
  }
  return {masks,items};
}
function suggestion(box,weed=false,score=.89,visible=true){
  const [x1,y1,x2,y2]=box;
  const values=new Int8Array((x2-x1)*(y2-y1)).fill(visible?60:-60);
  return {x1,y1,x2,y2,box,weed,rawScore:score,score,confirm:0,values,
    vector:Array.from({length:8},(_,k)=>k===4?score:.001),potatoID:weed?0:.8,cropProbability:weed?.02:.94};
}
function test(field,potatoes=[],tiny=[],pc=.4,wc=.32){
  const x=Detail.apply(field,{w,h,detail:{potatoes,tiny},labels,detailConfig:config},pc,wc);
  const hits=new Uint32Array(x.items.length+1);
  for(const k of x.masks){assert(k<=x.items.length);hits[k]++}
  for(const [i,p]of x.items.entries()){
    assert.equal(p.id,i+1);assert.equal(p.px,hits[p.id]);assert(p.px>0);
  }
  return x;
}
const isTiny=p=>p.weed&&Detail.edge(p.box)<30;
const once=test(old([[true,[0,0,29,12]],[true,[32,0,62,18]],[true,[75,0,85,31]]]));
assert.deepEqual(once.items.map(isTiny),[true,false,false]);
const provided=old([[true,[1,1,25,24]],[false,[40,0,70,30]]]);
const seen=test(provided,[],[suggestion([2,0,24,24],true),suggestion([42,0,69,29],true)]);
assert.deepEqual(seen.items.map(p=>p.weed),[true,false]);
const candidates=[suggestion([0,5,20,20],true),suggestion([2,6,22,22],true),suggestion([30,5,63,20],true),suggestion([80,6,92,18],true,.42)];
const both=test(old(),[],candidates);
assert.equal(both.items.length,2);
assert(both.items.every(p=>isTiny(p)&&p.species.uncertain&&!p.species.top.length));
assert.equal(test(old(),[],candidates,.4,.85).items.length,1);
const revised=test(old([[true,[1,1,43,43]],[true,[90,60,104,75]]]),[suggestion([1,1,43,43])]);
assert.deepEqual(revised.items.map(p=>p.weed),[true,false]);
assert.equal(revised.items[1].cropID.top[0].id,18);
assert.equal(revised.items[1].potatoReview,true);
assert.equal(revised.masks[idx(20,18)],2);assert.equal(revised.masks[idx(92,62)],1);
const matched=test(old([[false,[2,6,44,55],.91,18]]),[suggestion([3,5,44,55])]);
assert.equal(matched.items.length,1);assert(matched.items[0].potatoReview);
const crowd=test(old(),[suggestion([0,15,54,55]),suggestion([45,14,100,54]),suggestion([1,16,53,55])]);
assert.equal(crowd.items.length,2);assert(crowd.items.every(p=>p.potatoReview&&!p.weed));
const empty=test(old([[true,[1,1,43,43]]]),[suggestion([1,1,43,43],false,.95,false)]);
assert.equal(empty.items.length,1,'A rejected plant must not erase the existing weed');
assert(empty.items[0].weed);
console.log('Passed threshold, duplicate, uncertainty, neighboring crops, ID-remap and rejected-mask checks.');
