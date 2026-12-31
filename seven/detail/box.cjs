/* Evaluate a single rough box per plant, separately from automatic predictions.
   Run val, test and finally test with the optional hold argument. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {match,metrics,panel,keys,data,maps}=require('./bench.cjs');
const {score}=require('../evaluate.cjs'),{create}=require('../net.js'),{group}=require('../association/infer.js');
const {link}=require('../decode.js'),{trace}=require('../stem/connect.js'),detail=require('./infer.js');
const [split,,out,mode]=process.argv.slice(2);
const read=(...p)=>fs.readFileSync(path.join(...p));
const load=p=>JSON.parse(read(out,p+'.json'));
const write=(k,p)=>fs.writeFileSync(path.join(out,k+'.json'),JSON.stringify(p,(key,x)=>
  typeof x==='number'?Number(x.toFixed(7)):x,2)+'\n');
const cfg=load('selection').winner;
const hold=mode==='hold';
if(hold)assert.equal(split,'test');
const records=hold?load('hold-panel'):panel;
// Simulate a user box by moving each side independently by at most
// 10% of its axis length. The seed depends only on the source plant key.
function prompt(raw,p,w,h){
  let x=w,y=h,r=0,b=0,area=0;
  for(let i=0;i<w*h;i++)if(raw[i*5+4]===p.id){
    area++;const a=i%w,d=i/w|0;
    x=Math.min(x,a);y=Math.min(y,d);r=Math.max(r,a+1);b=Math.max(b,d+1);
  }
  assert(area>0);
  let seed=8127;
  for(const c of p.file+'/'+p.id)seed=(Math.imul(seed,31)+c.charCodeAt(0))>>>0;
  function jitter(span){
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    return Math.round((seed/4294967296-.5)*.2*span);
  }
  for(let i=0;i<4;i++)jitter(1);
  return {area,box:[Math.max(0,x+jitter(r-x)),Math.max(0,y+jitter(b-y)),Math.min(w,r+jitter(r-x)),Math.min(h,b+jitter(b-y))]};
}
async function run(){
  const wasm=read(__dirname,'../engine.wasm');
  const boxNet=await create(wasm,read(out,'box','box.f16'),7);
  const blade=await create(wasm,read(out,cfg.model,'leaf.f16'),7);
  const validation=split==='val';
  const options=[];
  if(validation){
    for(const passes of [1,2,4])for(const cut of [.35,.5,.65])options.push({passes,cut});
  }else options.push(load('box-selection'));
  const trials=options.map(config=>({config,measures:[]}));
  const olds=[],automatic=[];
  const w=600,h=600,n=w*h;
  for(const [j,file] of keys.entries()){
    const refs=records.filter(p=>p.file===file);
    if(!refs.length)continue;
    const raw=data.subarray(j*5*n,(j+1)*5*n);
    const rgb=new Uint8Array(3*n);
    for(let i=0;i<n;i++)for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
    const stem=maps(j,'B',4);
    if(hold){
      const field=group(maps(j,'plants',4),w,h,'broadJoin'),parents=score(file,raw,field,w,h).parents;
      const only=new Set(refs.map(p=>parents.get(p.id)).filter(Boolean));
      const a=link(field,maps(j,'leaves',1),w,h);
      const b=detail.decode(field,detail.predict(blade,rgb,w,h,field,cfg.passes,only),w,h,cfg);
      for(const p of refs){
        olds.push(match(p,parents.get(p.id),field,a));
        automatic.push(match(p,parents.get(p.id),field,b));
      }
    }
    for(const p of refs){
      const {area,box}=prompt(raw,p,w,h);
      for(const t of trials){
        const field=detail.isolate(boxNet,rgb,w,h,box,t.config);
        const plant=field.list[0];
        let intersection=0;
        if(plant&&plant.cls===p.cls)for(let i=0;i<n;i++)if(field.ids[i]&&raw[5*i+4]===p.id)intersection++;
        const iou=intersection/(area+(plant?.area||0)-intersection);
        const leaves=detail.decode(field,detail.predict(blade,rgb,w,h,field,cfg.passes),w,h,cfg);
        trace(field,leaves,w,stem,'peak');
        t.measures.push({...match(p,iou>=.5?1:null,field,leaves),box,plantIoU:iou});
      }
    }
  }
  const scores=trials.map(({config,measures})=>({config,
    meanPlantIoU:measures.reduce((s,p)=>s+p.plantIoU,0)/measures.length,
    matchedPlants:measures.filter(r=>r.parent).length,leaves:metrics(measures)}));
  if(validation){
    scores.sort((a,b)=>b.meanPlantIoU-a.meanPlantIoU||a.config.passes-b.config.passes);
    write('box-selection',scores[0].config);
    write('box-validation',scores);
  }else{
    const extra=hold?{previous:metrics(olds),automatic:metrics(automatic),previousRows:olds,automaticRows:automatic}:{};
    write(hold?'challenge-results':'box-test',{assisted:scores[0],rows:trials[0].measures,...extra});
    if(hold)console.log('Additional automatic',metrics(olds).overlap,metrics(automatic).overlap);
  }
  const top=scores[0];
  console.log(split,mode||'',top.config,top.meanPlantIoU,top.matchedPlants,top.leaves.all,top.leaves.small,top.leaves.overlap);
}
run().catch(e=>{console.error(e);process.exitCode=1;});
