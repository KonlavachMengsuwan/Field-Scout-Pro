/* node seven/parents/evaluate.cjs val|test run/field run/crowd run/parents source fix */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {inputs}=require('../crowd/masks.cjs');
const {keys,maps,metrics,match}=require('../detail/bench.cjs');
const {score}=require('../evaluate.cjs'),{create}=require('../net.js');
const {inspect,summary}=require('../association/compare.cjs');
const {trace}=require('../stem/connect.js'),detail=require('../detail/infer.js');
const {separate}=require('../overlap/infer.js'),{fieldCount}=require('./geometry.cjs');
const parent=require('./infer.js');
const leaf=require('../overlap/selection.json').configs.selected;
const [split,,,root,source,fix]=process.argv.slice(2);
const test=split==='test',w=600,h=600,n=w*h;
assert((test||split==='val')&&root);
assert(['B','context','contact','B-context','B-contact'].includes(source));
assert(['repair','recovery'].includes(fix));
const read=(...parts)=>fs.readFileSync(path.join(root,...parts));
const released=f=>fs.readFileSync(path.join(__dirname,'..',f));
const key=source+'_'+fix;
const opts=[null,[2.25,1],[2.25,1.5],[2.7,1]];
const cfg=test?JSON.parse(read('selection.json')).configs:
  Object.fromEntries(opts.map((post,i)=>[key+'_'+i,{source,fix,post}]));
const subset=Object.entries(cfg).filter(([,c])=>c.source===source&&c.fix===fix);
assert(subset.length);
function load(name,j){
  if(name==='B')return maps(j,'plants',4);
  const bytes=read('maps',split,name+'-'+j+'.f32');
  assert.equal(bytes.length,7*n*4);
  return Array.from({length:7},(_,i)=>new Float32Array(bytes.buffer,bytes.byteOffset+4*n*i,n));
}
function report(rows){
  const m=metrics(rows),crossings=rows.filter(r=>r.leaves.some(l=>l.overlap));
  for(const [cls,name] of [[1,'maizeCrossings'],[2,'weedCrossings']]){
    const a=rows.filter(r=>r.cls===cls).flatMap(r=>r.leaves).filter(l=>l.overlap);
    m[name]={n:a.length,hits:a.filter(l=>l.match).length};
  }
  m.eligible=crossings.filter(r=>r.parent).flatMap(r=>r.leaves).filter(l=>l.overlap).length;
  m.crossingParents={n:crossings.length,hits:crossings.filter(r=>r.parent).length};
  m.anyParents={n:rows.length,hits:rows.filter(r=>r.parent).length};
  return m;
}
async function run(){
  const wasm=released('engine.wasm');
  const net=await create(wasm,released('overlap/'+leaf.name+'/leaf.f16'),7);
  const adjust=await create(wasm,fix==='repair'?released('crowd/repair/mask.f16'):read(fix,'mask.f16'),7);
  const runs=Object.fromEntries(subset.map(([id,c])=>[id,{config:c,rows:[],checks:[],counts:[],coverage:[]}]));
  for(let j=0;j<keys.length;j++){
    const {file,raw,rgb,refs,marks}=inputs(j);
    const m=parent.combine(...source.split('-').map(name=>load(name,j)));
    const base=parent.proposals(m,w,h);
    const repaired=parent.correct(adjust,rgb,w,h,base,fix);
    const stem=maps(j,'B',4);
    for(const [id,c] of subset){
      const run=runs[id],field=parent.finish(repaired,m,w,h,c.post);
      const parents=score(file,raw,field,w,h).parents;
      const only=test?null:new Set(refs.map(p=>parents.get(p.id)).filter(Boolean));
      const features=detail.predict(net,rgb,w,h,field,leaf.passes,only,leaf.span);
      const leaves=separate(field,features,w,h,leaf);
      trace(field,leaves,w,stem,'peak');
      for(const p of refs){
        const owner=parents.get(p.id);
        run.rows.push({...match(p,owner,field,leaves),panel:p.panel});
        for(const l of p.leaves)if(l.overlap){
          const hit=owner?l.pixels.reduce((a,i)=>a+(field.ids[i]===owner),0):0;
          run.coverage.push(hit/l.area);
        }
      }
      run.counts.push(fieldCount(file,raw,field,w,h));
      if(test)run.checks.push(inspect(file,raw,w,h,marks,field,leaves));
    }
  }
  const scores={};
  for(const [id,{config,rows,checks,counts,coverage}] of Object.entries(runs)){
    const sum=k=>counts.reduce((s,c)=>s+c[k],0);
    const den=sum('ref')+sum('pred');
    const field={ref:sum('ref'),pred:sum('pred'),hit:sum('hit'),iou:sum('iou'),tiny:sum('tiny'),tinyHit:sum('tinyHit'),
      maskF1:2*sum('hit')/den,maskPQ:2*sum('iou')/den,tinyRecall:sum('tinyHit')/sum('tiny')};
    const all=report(rows);
    const covered=coverage.filter(v=>v>=.5).length;
    const cover=coverage.reduce((a,x)=>a+x,0)/coverage.length;
    scores[id]={config,all,field,covered,cover};
    if(test){
      for(const panel of ['main','challenge','fresh'])scores[id][panel]=report(rows.filter(r=>r.panel===panel));
      scores[id].ownership=summary(checks,split);
      assert(Math.abs(scores[id].ownership.mask-field.maskF1)<1e-6);
      Object.assign(scores[id],{rows,counts});
    }
    console.log(id,all.eligible,covered,all.overlap.hits,all.all.hits,all.small.hits,field.maskF1.toFixed(4),field.tinyRecall.toFixed(4));
  }
  const folder=path.join(root,split);
  fs.mkdirSync(folder,{recursive:true});
  fs.writeFileSync(path.join(folder,key+'.json'),JSON.stringify(scores)+'\n');
}
run().catch(e=>{console.error(e);process.exitCode=1;});
