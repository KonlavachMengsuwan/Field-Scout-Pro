/* Choose all operating points on validation only. Test runs reuse frozen settings. */
'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {inputs,write,read}=require('./masks.cjs');
const {keys,maps,metrics,match}=require('../detail/bench.cjs');
const {score}=require('../evaluate.cjs'),{create}=require('../net.js');
const {inspect,summary}=require('../association/compare.cjs');
const detail=require('../detail/infer.js'),crowd=require('./infer.js'),{trace}=require('../stem/connect.js');
const [split]=process.argv.slice(2);
const test=split==='test',w=600,h=600;
const load=f=>JSON.parse(read(f+'.json'));
const mask=load('masks').chosen;
const baseline={mask:{min:0},leaf:{name:'focus',passes:1,cut:.32,refine:false,trim:0}};
const repaired={...baseline,mask};
const names=['focus','clean','mixed'];
const configs={baseline,repaired};
const fixed=test?load('selection'):null;
if(test){
  for(const name of names)configs[name]=fixed.best[name];
  configs.selected=fixed.selected;
}else{
  for(const name of names)for(const m of [{min:0},mask])for(const passes of [1,2])
    for(const cut of [.32,.48])for(const refine of [false,true])for(const trim of name==='mixed'?[0,.40]:[0]){
      const leaf={name,passes,cut,refine,trim};
      configs[[name,m.min,passes,cut,+refine,trim].join('/') ]={mask:m,leaf};
    }
}
const rate=m=>m.hits/m.n;
const merit=m=>.50*rate(m.overlap)+.25*rate(m.all)+.15*rate(m.small)+.10*m.complete.pq;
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
  const a=scores.baseline;
  const rank=Object.keys(configs).filter(k=>k.includes('/')).sort((p,q)=>
    scores[q].objective-scores[p].objective||configs[p].leaf.passes-configs[q].leaf.passes);
  const robust=rank.filter(k=>rate(scores[k].small)>=rate(a.small)-.02&&rate(scores[k].all)>=rate(a.all)-.01);
  const best={};
  for(const name of names){
    const id=[...robust,...rank].find(k=>configs[k].leaf.name===name);
    best[name]=configs[id];
  }
  const eligible=robust.filter(k=>scores[k].overlap.hits>a.overlap.hits&&scores[k].objective>a.objective);
  const id=eligible[0]||robust[0]||rank[0];
  return {best,id,selected:configs[id],passed:!!eligible.length};
}
async function run(){
  const nets={},runs=Object.fromEntries(Object.keys(configs).map(k=>[k,{rows:[],checks:[]}]));
  const wasm=fs.readFileSync(path.join(__dirname,'../engine.wasm'));
  for(const k of names)nets[k]=await create(wasm,k==='focus'?
    fs.readFileSync(path.join(__dirname,'../detail/focus/leaf.f16')):read(k+'/leaf.f16'),7);
  for(let j=0;j<keys.length;j++){
    const {file,raw,base,offers,rgb,refs,marks}=inputs(j);
    if(!test&&!refs.length)continue;
    const stem=maps(j,'B',4);
    for(const m of [{min:0},mask]){
      if(!m.min&&m===mask)continue;
      const field=crowd.repair(base,offers,w,h,m);
      const parents=score(file,raw,field,w,h).parents;
      const only=test?null:new Set(refs.map(p=>parents.get(p.id)).filter(Boolean));
      for(const name of names)for(const passes of [1,2]){
        const todo=Object.entries(configs).filter(([,c])=>c.mask.min===m.min&&c.leaf.name===name&&c.leaf.passes===passes);
        if(!todo.length)continue;
        const features=detail.predict(nets[name],rgb,w,h,field,passes,only);
        for(const [id,cfg] of todo){
          const leaves=crowd.separate(field,features,w,h,cfg.leaf);
          trace(field,leaves,w,stem,'peak');
          for(const p of refs)runs[id].rows.push({...match(p,parents.get(p.id),field,leaves),panel:p.panel});
          if(test)runs[id].checks.push(inspect(file,raw,w,h,marks,field,leaves));
        }
      }
    }
    if(j%5===0)console.log(split,j+1,'of',keys.length);
  }
  const scores={};
  for(const [k,{rows,checks}] of Object.entries(runs)){
    const a=report(rows);
    if(!test)scores[k]={...a,objective:merit(a)};
    else{
      const get=filter=>report(rows.filter(filter));
      scores[k]={all:a,previous:get(r=>r.panel!=='fresh'),fresh:get(r=>r.panel==='fresh'),
        main:get(r=>r.panel==='main'),challenge:get(r=>r.panel==='challenge'),ownership:summary(checks,split)};
    }
  }
  function show(k){
    const s=test?scores[k].all:scores[k];
    console.log(k,'cross',s.overlap.hits,s.overlap.n,'all',s.all.hits,s.all.n,'small',s.small.hits,s.small.n,
      'pq',s.complete.pq.toFixed(4),'prior',s.both,test?'':s.objective.toFixed(4));
  }
  if(test){
    assert.deepEqual(configs.selected,fixed.selected);
    for(const k of Object.keys(configs))show(k);
    write('results',{selection:fixed,configs,scores,rows:{baseline:runs.baseline.rows,selected:runs.selected.rows}});
  }else{
    const selection=choose(scores);
    for(const k of ['baseline','repaired',...Object.keys(scores).sort((a,b)=>scores[b].objective-scores[a].objective).slice(0,8)])show(k);
    console.log(selection);
    write('validation',{selection,scores});write('selection',selection);
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
