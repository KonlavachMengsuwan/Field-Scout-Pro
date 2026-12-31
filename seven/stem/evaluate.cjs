/* Evaluate projected bases and junctions with the released browser decoder.
   node seven/stem/evaluate.cjs val|test run/field run/stem */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {array,score}=require('../evaluate.cjs');
const {inspect,summary}=require('../association/compare.cjs');
const {group}=require('../association/infer.js');
const {link}=require('../decode.js');
const {trace,reunite}=require('./connect.js');
const [split,field,out]=process.argv.slice(2);
assert(['val','test'].includes(split));
const load=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
const write=(k,p)=>fs.writeFileSync(path.join(out,k+'.json'),JSON.stringify(p,(key,x)=>
  typeof x==='number'?Number(x.toFixed(7)):x,2)+'\n');
const keys=load(path.join(field,'keys.json'))[split];
const {data,width:w,height:h}=array(fs.readFileSync(path.join(field,split+'.npy')));
const n=w*h;
const targets=load(path.join(__dirname,split+'.json')).plants;
const masks=load(path.join(out,split+'-masks.json'));
const oldMarks=(split==='val'?['validation']:['early','late']).flatMap(set=>
  load(path.join(__dirname,'../association',set+'.json')).plants.map(p=>({...p,set})));
const shapes=new Map();
for(const [j,p] of targets.entries()){
  assert(keys.includes(p.file));
  const mask=masks[j];
  assert.equal(p.file,mask.file);assert.equal(p.id,mask.id);
  assert.equal(p.leaves.length,mask.masks.length);
  shapes.set(p,mask.masks);
}
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const round=x=>Number(x.toFixed(5));
function maps(j,name,pass){
  const raw=fs.readFileSync(path.join(out,'maps',split,[name,j,pass].join('-')+'.f32'));
  assert.equal(raw.length,28*n);
  return Array.from({length:7},(_,i)=>new Float32Array(raw.buffer,raw.byteOffset+4*n*i,n));
}
function reference(file,raw){
  const extents=new Map();
  for(let i=0;i<n;i++){
    const g=raw[i*5+4];
    if(!g)continue;
    const x=i%w,y=i/w|0;
    if(!extents.has(g))extents.set(g,[x,y,x,y]);
    const b=extents.get(g);
    if(x<b[0])b[0]=x;if(x>b[2])b[2]=x;b[3]=y;
  }
  return targets.filter(p=>p.file===file).map(p=>{
    const [x,y,r,d]=extents.get(p.id);
    return {p,tol:Math.max(3,.10*Math.max(r-x+1,d-y+1))};
  });
}
function match(ref,plants,leaves,parents){
  return ref.map(({p,tol})=>{
    const pred=parents.get(p.id);
    const pairs=[];
    for(const [k,indices] of shapes.get(p).entries()){
      const counts=new Map();
      for(const i of indices){
        const id=leaves.ids[i];
        if(!id||leaves.list[id-1].parent!==pred)continue;
        counts.set(id,(counts.get(id)||0)+1);
      }
      for(const [id,overlap] of counts){
        const iou=overlap/(indices.length+leaves.list[id-1].area-overlap);
        if(iou>=.5)pairs.push({k,id,iou});
      }
    }
    const used=new Set(),assigned=new Map();
    for(const row of pairs.sort((a,b)=>b.iou-a.iou||a.k-b.k||a.id-b.id)){
      if(used.has(row.id)||assigned.has(row.k))continue;
      used.add(row.id);assigned.set(row.k,row);
    }
    return {p,tol,assigned,pred};
  });
}
function measure(rows,plants,leaves){
  return rows.map(({p,tol,pred,assigned})=>{
    const hub=pred?plants.list[pred-1].junction:null;
    const delta=hub?dist(hub,p.hub):null;
    const reports=p.leaves.map((l,i)=>{
      if(!assigned.has(i))return null;
      const {id,iou}=assigned.get(i);
      const leaf=leaves.list[id-1];
      const error=dist(leaf.base,l.base);
      const close=error<=tol;
      return {id,iou:round(iou),base:leaf.base,px:round(error),close,both:close&&delta<=tol};
    });
    return {file:p.file,id:p.id,cls:p.class,quality:p.quality,tol:round(tol),hub,
      error:hub?round(delta):null,close:!!hub&&delta<=tol,leaves:reports};
  });
}
const avg=vals=>vals.length?vals.reduce((s,x)=>s+x,0)/vals.length:null;
function metrics(rows){
  const matched=rows.filter(r=>r.hub);
  const links=rows.flatMap(r=>r.leaves),seen=links.filter(Boolean);
  return {plants:rows.length,matchedPlants:matched.length,closeHubs:matched.filter(r=>r.close).length,
    leaves:links.length,matchedLeaves:seen.length,closeBases:seen.filter(r=>r.close).length,both:seen.filter(r=>r.both).length,
    hubMAE:avg(matched.map(r=>r.error)),baseMAE:avg(seen.map(r=>r.px)),
    normHub:avg(matched.map(r=>Math.min(3,r.error/r.tol))),
    normBase:avg(rows.flatMap(r=>r.leaves.filter(Boolean).map(l=>Math.min(3,l.px/r.tol))))};
}
// Compare localizers on the exact same predictions. Use normalized capped
// distances to avoid a single large maize leaf deciding the ranking.
const loss=m=>.5*(m.normHub+m.normBase);
const settings=['geometry'];
for(const init of ['B','D'])for(const passes of [1,4])for(const method of ['vectors','peak','blend'])
  settings.push([init,passes,method].join('/'));
function run(configs,full){
  const details=Object.fromEntries(configs.map(([k])=>[k,[]]));
  const checks=Object.fromEntries(configs.map(([k])=>[k,[]]));
  for(const [j,file] of keys.entries()){
    if(!full&&!targets.some(p=>p.file===file))continue;
    const raw=data.subarray(j*5*n,(j+1)*5*n);
    const ref=reference(file,raw);
    const current=group(maps(j,'plants',4),w,h,'broadJoin'),blade=maps(j,'leaves',1);
    const plain=link(current,blade,w,h);
    const assoc=oldMarks.filter(p=>p.file===file);
    const cache={};
    const normal=match(ref,current,plain,score(file,raw,current,w,h).parents);
    for(const [key,deployment,strength] of configs){
      const [init,passes,mode]=deployment.split('/');
      const f=init==='geometry'?null:(cache[init+passes]??=maps(j,init,Number(passes)));
      const plants=strength?reunite(current,f,w,strength):current;
      const leaves=strength?link(plants,blade,w,h):plain;
      const pairs=strength?match(ref,plants,leaves,score(file,raw,plants,w,h).parents):normal;
      trace(plants,leaves,w,f,mode||'geometry');
      details[key].push(...measure(pairs,plants,leaves));
      if(full)checks[key].push(inspect(file,raw,w,h,assoc,plants,leaves));
    }
  }
  const scores={};
  for(const [k,rows] of Object.entries(details)){
    scores[k]={all:metrics(rows),maize:metrics(rows.filter(r=>r.cls===1)),weed:metrics(rows.filter(r=>r.cls===2)),
      clear:metrics(rows.filter(r=>r.quality==='clear')),inferred:metrics(rows.filter(r=>r.quality!=='clear'))};
    if(full)scores[k].ownership=summary(checks[k],split);
  }
  return {details,scores};
}
if(split==='val'){
  const first=run(settings.map(k=>[k,k,0]),false).scores;
  const order=settings.slice(1).sort((a,b)=>loss(first[a].all)-loss(first[b].all));
  const best=order[0];
  const strengths=[0,.8,1.3,1.8];
  const trials=run(strengths.map(s=>['merge'+s,best,s]),true).scores;
  const base=trials.merge0;
  let strength=0;
  for(const s of strengths.slice(1)){
    const r=trials['merge'+s],o=r.ownership;
    if(o.mask>=base.ownership.mask&&o.tinyRecall>=base.ownership.tinyRecall-.01&&
       o.pointRate>=base.ownership.pointRate&&o.pairRate>=base.ownership.pairRate&&
       r.all.both>trials['merge'+strength].all.both)strength=s;
  }
  const selection={localizer:best,strength};
  write('validation',{selection,first,trials});write('selection',selection);
  console.log(selection);
  for(const k of settings){
    const m=first[k].all;
    console.log(k,m.matchedPlants,m.matchedLeaves,m.both,m.hubMAE.toFixed(2),m.baseMAE.toFixed(2),loss(m).toFixed(3));
  }
}else{
  const selection=load(path.join(out,'selection.json'));
  const {localizer,strength}=selection;
  const variants=[['geometry','geometry',0],['stem',localizer,strength]];
  if(strength)variants.push(['stemOnly',localizer,0]);
  const {scores,details}=run(variants,true);
  write('results',{selection,scores,details});
  for(const k of Object.keys(scores))console.log(k,scores[k].all,scores[k].ownership.all);
}
