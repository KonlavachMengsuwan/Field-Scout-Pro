/* Paired masked leaf study. Use val to choose and save settings before test. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {array,score}=require('../evaluate.cjs');
const {inspect,summary}=require('../association/compare.cjs');
const {group}=require('../association/infer.js');
const {link}=require('../decode.js');
const {trace}=require('../stem/connect.js');
const {create}=require('../net.js'),detail=require('./infer.js');
const [split,field,root]=process.argv.slice(2);
assert(['val','test'].includes(split)&&root);
const testing=split==='test',read=(...p)=>fs.readFileSync(path.join(...p));
const load=(...p)=>JSON.parse(read(...p).toString('utf8').replace(/^\uFEFF/,''));
const write=(k,p)=>fs.writeFileSync(path.join(root,k+'.json'),JSON.stringify(p,(key,x)=>
  typeof x==='number'?Number(x.toFixed(7)):x,2)+'\n');
const settings=testing?load(root,'selection.json'):null;
const panel=load(root,split+'-panel.json'),keys=load(field,'keys.json')[split];
const old=(testing?['early','late']:['validation']).flatMap(set=>
  load(__dirname,'../association',set+'.json').plants.map(p=>({...p,set})));
const {width:w,height:h,data}=array(read(field,split+'.npy')),n=w*h;
const networks=['focus','cross'];
function maps(j,k,t){
  const a=read(root,'maps',split,[k,j,t].join('-')+'.f32');
  assert.equal(a.length,28*n);
  return Array.from({length:7},(_,i)=>new Float32Array(a.buffer,a.byteOffset+4*n*i,n));
}
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
function match(ref,parent,plants,leaves){
  const candidates=[],pred=leaves.list.filter(o=>o.parent===parent);
  for(const [k,l] of ref.leaves.entries()){
    const counts=new Map();
    for(const i of l.pixels){
      const id=leaves.ids[i];
      if(!id||leaves.list[id-1].parent!==parent)continue;
      counts.set(id,(counts.get(id)||0)+1);
    }
    for(const [id,hit] of counts){
      const iou=hit/(l.area+leaves.list[id-1].area-hit);
      if(iou>=.5)candidates.push({id,k,iou});
    }
  }
  const picked=new Map(),used=new Set();
  for(const c of candidates.sort((a,b)=>b.iou-a.iou||a.k-b.k||a.id-b.id)){
    if(used.has(c.id)||picked.has(c.k))continue;
    picked.set(c.k,c);used.add(c.id);
  }
  const list=ref.leaves.map((l,k)=>{
    const entry=picked.get(k),o=entry&&leaves.list[entry.id-1];
    const both=!ref.extra&&!!o&&dist(o.base,l.base)<=ref.tol&&dist(o.junction,ref.hub)<=ref.tol;
    return {area:l.area,overlap:l.overlap,match:entry?.id||0,iou:entry?.iou||0,...(!ref.extra?{both}:{})};
  });
  return {file:ref.file,id:ref.id,cls:ref.cls,extra:ref.extra,complete:ref.complete,
    parent:parent||0,predicted:pred.length,leaves:list};
}
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0);
function metrics(rows){
  const all=rows.flatMap(r=>r.leaves),weeds=rows.filter(r=>r.cls===2).flatMap(r=>r.leaves);
  const old=rows.filter(r=>!r.extra).flatMap(r=>r.leaves);
  const done=rows.filter(r=>r.complete),marked=done.flatMap(r=>r.leaves),count=sum(done,r=>r.predicted);
  const group=g=>({n:g.length,hits:g.filter(l=>l.match).length,sumIoU:sum(g,l=>l.iou)});
  const complete={...group(marked),predicted:count,plants:done.length};
  complete.f1=2*complete.hits/(complete.n+count);
  complete.pq=2*complete.sumIoU/(complete.n+count);
  return {all:group(all),prior:group(old),both:old.filter(l=>l.both).length,
    small:group(weeds.filter(l=>l.area<150)),overlap:group(all.filter(l=>l.overlap===true)),
    maize:group(rows.filter(r=>r.cls===1).flatMap(r=>r.leaves)),weed:group(weeds),complete};
}
const rate=m=>m.hits/m.n;
function merit(m){
  assert(m.small.n>0&&m.overlap.n>0&&m.complete.n>0);
  return .35*rate(m.all)+.25*rate(m.small)+.20*rate(m.overlap)+.20*m.complete.pq;
}
const configs=[];
for(const model of networks)for(const passes of [1,2])for(const cut of [.32,.48,.62])
  for(const radius of [8,12])for(const refine of [false,true])
    configs.push({model,passes,cut,radius,shift:refine?.94:.82,refine});
const key=c=>[c.model,c.passes,c.cut,c.radius,+c.refine].join('/');
async function main(){
  const todo=testing?networks.map(k=>settings.best[k]):configs;
  const labels=['previous',...todo.map(key)];
  const rows=Object.fromEntries(labels.map(k=>[k,[]])),checks=Object.fromEntries(labels.map(k=>[k,[]]));
  const nets={};
  for(const k of networks)nets[k]=await create(read(__dirname,'../engine.wasm'),read(root,k,'leaf.f16'),7);
  for(const [j,file] of keys.entries()){
    const refs=panel.filter(r=>r.file===file);
    if(!testing&&!refs.length)continue;
    const raw=data.subarray(j*5*n,(j+1)*5*n);
    const rgb=new Uint8Array(3*n);
    for(let i=0;i<n;i++)for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
    const plants=group(maps(j,'plants',4),w,h,'broadJoin'),stem=maps(j,'B',4);
    const {parents}=score(file,raw,plants,w,h);
    const only=testing?null:new Set(refs.map(r=>parents.get(r.id)).filter(Boolean));
    const prior=link(plants,maps(j,'leaves',1),w,h);
    const marks=old.filter(m=>m.file===file);
    function record(label,leaves){
      trace(plants,leaves,w,stem,'peak');
      for(const r of refs)rows[label].push(match(r,parents.get(r.id),plants,leaves));
      if(testing)checks[label].push(inspect(file,raw,w,h,marks,plants,leaves));
    }
    record('previous',prior);
    for(const model of networks)for(const passes of [1,2]){
      const group=todo.filter(c=>c.model===model&&c.passes===passes);
      if(!group.length)continue;
      const features=detail.predict(nets[model],rgb,w,h,plants,passes,only);
      for(const cfg of group)record(key(cfg),detail.decode(plants,features,w,h,cfg));
    }
    if(j%5===0)console.log(split,j+1,'of',keys.length);
  }
  const scores={};
  for(const k of labels){
    const m=metrics(rows[k]);
    scores[k]={...m,...(!testing?{objective:merit(m)}:{ownership:summary(checks[k],split)})};
  }
  function show(k){
    const s=scores[k];
    console.log(k,'total',s.all.hits,s.all.n,'small',s.small.hits,s.small.n,'crossing',s.overlap.hits,s.overlap.n,
      'complete',s.complete.f1.toFixed(4),s.complete.pq.toFixed(4),'prior',s.prior.hits,s.both,
      testing?s.ownership.all:s.objective.toFixed(5));
  }
  show('previous');
  if(testing){
    for(const c of todo)show(key(c));
    write('results',{settings,scores,rows});
  }else{
    const rank=todo.slice().sort((a,b)=>scores[key(b)].objective-scores[key(a)].objective||a.passes-b.passes);
    const best=Object.fromEntries(networks.map(k=>[k,rank.find(c=>c.model===k)]));
    for(const c of Object.values(best))show(key(c));
    const winner=rank[0];
    const selection={best,winner};
    write('validation',{selection,scores});write('selection',selection);
    console.log('Locked choice',winner);
  }
}
module.exports={match,metrics,panel,keys,data,maps};
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1;});
