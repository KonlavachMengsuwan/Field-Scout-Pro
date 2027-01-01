/* Run the released worker locally, supplying only RGBA and a profile to inference. */
const fs=require('fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const path=require('node:path');
const root=path.join(__dirname,'..')+path.sep;
const [split,field,panels,profile]=process.argv.slice(2);
const keyName={parents:'selected',blend:'blend',context:'context',overlap:'baseline'}[profile];
assert(split==='test'&&field&&panels&&keyName,
  'node seven/parents/replay.cjs test run/field run/crowd parents|context|blend|overlap');
const {fieldCount}=require('./geometry.cjs');
const counts=[],target=require('./results.json');
const net=require(root+'net.js'),parent=require(root+'association/infer.js'),decode=require(root+'decode.js'),predict=require(root+'stem/predict.js'),connect=require(root+'stem/connect.js');
const {array,score}=require(root+'evaluate.cjs');
const state={crypto:require('node:crypto').webcrypto,SevenNet:net,SevenParent:parent,SevenDecode:decode,StemPredict:predict,StemConnect:connect,SevenPlants:require(root+'parents/infer.js'),SevenOverlap:require(root+'overlap/infer.js'),SevenCrowd:require(root+'crowd/infer.js'),SevenDetail:require(root+'detail/infer.js'),
  onmessage:null,importScripts:()=>{},fetch:async f=>({ok:true,json:async()=>require(root+'models.json'),arrayBuffer:async()=>Uint8Array.from(fs.readFileSync(root+f)).buffer}),
  postMessage:msg=>{if(msg.result)state.out=msg;if(msg.error)throw Error('worker threw')}};
vm.runInNewContext(fs.readFileSync(root+'worker.js','utf8'),state);
const rows=[];
const tests=JSON.parse(fs.readFileSync(path.join(field,'keys.json'))).test;
const {width:w,height:h,data}=array(fs.readFileSync(path.join(field,'test.npy')));
const {panel,match}=require(root+'detail/bench.cjs');
const normalize=v=>JSON.parse(JSON.stringify(v,(k,x)=>typeof x==='number'?Number(x.toFixed(7)):x));
(async()=>{
let photos=0,plants=0,leavesN=0;
for(const [j,key] of tests.entries()){
  const refs=panel.filter(p=>p.file===key);
  const raw=data.subarray(j*5*w*h,(j+1)*5*w*h),pixels=new Uint8ClampedArray(4*w*h);
  for(let i=0;i<w*h;i++){for(let c=0;c<3;c++)pixels[4*i+c]=raw[5*i+c];pixels[4*i+3]=255;}

  state.out=null;
  await state.onmessage({data:{kind:'field',w,h,pixels,profile}});
  const {result,leaves}=state.out;
  counts.push(normalize(fieldCount(key,raw,result,w,h)));
  if(profile==='parents'||profile==='blend')assert(result.list.every(p=>p.sourceMasks>=1));
  if(!refs.length)continue;
  const ids=score(key,raw,result,w,h).parents;
  for(const ref of refs){
    const actual=normalize({...match(ref,ids.get(ref.id),result,leaves),panel:ref.panel});
    rows.push(actual);
    plants++;leavesN+=ref.leaves.length;
  }
  photos++;
}
assert.deepEqual([photos,plants,leavesN],[19,112,476]);
assert.deepEqual(rows,target.rows[keyName]);
assert.deepEqual(counts,target.fieldCounts[keyName]);
console.log(profile,counts.length,'field images,',photos,'marked images,',plants,'plants,',leavesN,'leaves verified');
})().catch(err=>{console.error(err);process.exitCode=1;});
