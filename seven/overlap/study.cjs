/* node seven/overlap/study.cjs val|test run/field run/crowd run/overlap
   Compare matched training runs. Freeze deployment settings before test. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {inputs}=require('../crowd/masks.cjs');
const {keys,maps,metrics,match}=require('../detail/bench.cjs');
const {score}=require('../evaluate.cjs'),{create}=require('../net.js');
const {inspect,summary}=require('../association/compare.cjs');
const detail=require('../detail/infer.js'),crowd=require('../crowd/infer.js');
const {trace}=require('../stem/connect.js'),{separate}=require('./infer.js');
const [split,,,out]=process.argv.slice(2);
const test=split==='test',w=600,h=600;
assert(['val','test'].includes(split)&&out);
const read=f=>fs.readFileSync(path.join(out,f));
const write=(k,p)=>fs.writeFileSync(path.join(out,k+'.json'),JSON.stringify(p,(key,x)=>
  typeof x==='number'?Number(x.toFixed(7)):x,2)+'\n');
const old=require('../crowd/selection.json').selected;
const names=['mixed','control','transfer','boundary','layered'];
const defaults=name=>({...old.leaf,name,shift:.94,radius:8,smooth:false,span:76});
const grid={};
for(const name of names)for(const cut of [.20,.32,.44])for(const refine of [false,true])for(const smooth of [false,true]){
  const cfg={...defaults(name),cut,refine,shift:refine?.94:.82,smooth};
  grid[[name,cut,+refine,+smooth].join('/')]=cfg;
}
// Follow-up to the original 48 configurations. Only vary the crop scale
// on large plants. Keep the standard decoder and one lower peak threshold.
for(const name of names)for(const span of [60,88])for(const cut of [.20,.32])
  grid[[name,cut,1,0,span].join('/') ]={...defaults(name),cut,span};
const rate=m=>m.hits/m.n;
function report(rows){
  const m=metrics(rows);
  for(const [cls,name] of [[1,'maizeCrossings'],[2,'weedCrossings']]){
    const a=rows.filter(r=>r.cls===cls).flatMap(r=>r.leaves).filter(l=>l.overlap);
    m[name]={n:a.length,hits:a.filter(l=>l.match).length};
  }
  m.eligible=rows.filter(r=>r.parent).flatMap(r=>r.leaves).filter(l=>l.overlap).length;
  return m;
}
function choose(scores){
  const base='mixed/0.32/1/0',a=scores[base];
  assert.deepEqual([a.overlap.hits,a.all.hits,a.small.hits],[12,186,97]);
  const rank=Object.keys(grid).sort((p,q)=>scores[q].objective-scores[p].objective||
    Number(grid[p].smooth)-Number(grid[q].smooth)||Math.abs(grid[p].cut-.32)-Math.abs(grid[q].cut-.32));
  const eligible=rank.filter(k=>{
    const b=scores[k];
    return rate(b.all)>=rate(a.all)-.01&&rate(b.small)>=rate(a.small)-.02&&
      b.complete.pq>=a.complete.pq-.02&&b.complete.f1>=a.complete.f1-.02;
  });
  const external=k=>['boundary','transfer','layered'].includes(grid[k].name);
  const best=eligible.find(external)||rank.find(external);
  const pass=eligible.includes(best)&&scores[best].overlap.hits>a.overlap.hits&&scores[best].objective>a.objective;
  const system=name=>grid[eligible.find(k=>grid[k].name===name)||rank.find(k=>grid[k].name===name)];
  const configs={baseline:grid[base],control:defaults('control'),transfer:defaults('transfer'),boundary:defaults('boundary'),layered:defaults('layered'),
    scaledMixed:{...grid[best],name:"mixed"},scaledControl:{...grid[best],name:"control"},
    tunedMixed:system('mixed'),tunedControl:system('control'),selected:grid[best]};
  return {id:best,passed:pass,mask:old.mask,configs,eligible};
}
async function run(){
  const fixed=test?JSON.parse(read('selection.json')):null;
  const cfgs=test?fixed.configs:grid;
  if(test)assert.deepEqual(fixed.mask,old.mask);
  const nets={},runs=Object.fromEntries(Object.keys(cfgs).map(k=>[k,{rows:[],checks:[]}]));
  const wasm=fs.readFileSync(path.join(__dirname,'../engine.wasm'));
  for(const name of names)nets[name]=await create(wasm,name==='mixed'?
    fs.readFileSync(path.join(__dirname,'../crowd/mixed/leaf.f16')):read(name+'/leaf.f16'),7);
  for(let j=0;j<keys.length;j++){
    const {file,raw,base,offers,rgb,refs,marks}=inputs(j);
    if(!test&&!refs.length)continue;
    const field=crowd.repair(base,offers,w,h,old.mask);
    const parents=score(file,raw,field,w,h).parents;
    const only=test?null:new Set(refs.map(p=>parents.get(p.id)).filter(Boolean));
    const stem=maps(j,'B',4);
    for(const name of names){
      const bySpan=new Map();
      for(const [id,cfg] of Object.entries(cfgs)){
        if(cfg.name!==name)continue;
        if(!bySpan.has(cfg.span)){
          if(bySpan.has(76)){
            // Span changes only for the larger plants. Reuse identical small crops.
            const large=new Set(field.list.filter(p=>p.area>=400&&(!only||only.has(p.id))).map(p=>p.id));
            const fresh=detail.predict(nets[name],rgb,w,h,field,2,large,cfg.span);
            const others=bySpan.get(76).filter(p=>!large.has(p.id));
            bySpan.set(cfg.span,others.concat(fresh).sort((a,b)=>a.id-b.id));
          }else bySpan.set(cfg.span,detail.predict(nets[name],rgb,w,h,field,2,only,cfg.span));
        }
        const features=bySpan.get(cfg.span);
        const leaves=separate(field,features,w,h,cfg);
        trace(field,leaves,w,stem,'peak');
        for(const p of refs)runs[id].rows.push({...match(p,parents.get(p.id),field,leaves),panel:p.panel});
        if(test)runs[id].checks.push(inspect(file,raw,w,h,marks,field,leaves));
      }
    }
    if(j%5===0)console.log(split,j+1,'of',keys.length);
  }
  const scores={};
  for(const [k,{rows,checks}] of Object.entries(runs)){
    const a=report(rows);
    if(!test)scores[k]={...a,objective:.50*rate(a.overlap)+.20*rate(a.all)+.10*rate(a.small)+.15*a.complete.pq+.05*a.complete.f1};
    else{
      const get=filter=>report(rows.filter(filter));
      scores[k]={all:a,previous:get(r=>r.panel!=='fresh'),fresh:get(r=>r.panel==='fresh'),
        main:get(r=>r.panel==='main'),challenge:get(r=>r.panel==='challenge'),ownership:summary(checks,split)};
    }
  }
  if(test){
    const baseline=runs.baseline.rows;
    const prev=require('../crowd/results.json').rows.selected;
    const norm=x=>JSON.parse(JSON.stringify(x,(key,v)=>typeof v==='number'?Number(v.toFixed(7)):v));
    assert.deepEqual(norm(baseline),prev);
    write('results',{selection:fixed,configs:cfgs,scores,rows:{baseline,selected:runs.selected.rows}});
  }else{
    const selection=choose(scores);
    console.log('Selected',selection.id,'passed',selection.passed);
    write('validation',{selection,grid,scores});
    write('selection',selection);
  }
  for(const id of test?Object.keys(cfgs):Object.keys(scores).sort((a,b)=>scores[b].objective-scores[a].objective).slice(0,10)){
    const s=test?scores[id].all:scores[id];
    console.log(id,s.overlap.hits,s.all.hits,s.small.hits,s.complete.pq.toFixed(4),s.complete.f1.toFixed(4),test?s.both:s.objective.toFixed(4));
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
