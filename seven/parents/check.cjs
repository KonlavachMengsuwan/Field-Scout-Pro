/* Offline checks from the repository root:
   node seven/parents/check.cjs --self-test    (synthetic only)
   node seven/parents/check.cjs                (include released artifacts)
   No data archives, network access or packages required. */
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const {combine,finish}=require('./infer.js');
const read=f=>fs.readFileSync(path.resolve(__dirname,f));
const json=f=>JSON.parse(read(f).toString('utf8').replace(/^\uFEFF/,''));
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0);
const rate=x=>x.hits/x.n;
const ratio=(x,n)=>n?x/n:null;
const systems=['baseline','selected'];
const panels={pooled:['main','challenge','fresh'],previous:['main','challenge'],fresh:['fresh']};
function near(a,b,tol=2e-7){
  if(a===null||b===null)assert.equal(a,b);
  else assert(Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<tol,a+' != '+b);
}

function mergeTest(){
  const w=12,h=4;
  const maps=Array.from({length:7},()=>new Float32Array(w*h));
  const other=maps.map((m,i)=>m.map(()=>2*(i-3)));
  const mean=combine(maps,other);
  for(const [k,m] of mean.entries()){
    assert(m.every(x=>x===k-3));assert(maps[k].every(x=>x===0));
    assert(other[k].every(x=>x===2*(k-3)));
  }
  assert.deepEqual(combine(maps,null),maps);
  const field={ids:new Uint16Array(w*h),semantic:new Uint8Array(w*h),list:[]};
  // Each pair has a six-pixel center separation. Only the class with the
  // larger joining factor may merge. The other class is also close by.
  for(const [cls,y] of [[1,0],[2,3]])for(const [l,r,score] of [[0,4,.9],[7,9,.3]]){
    const id=field.list.length+1;
    field.list.push({id,cls,area:r-l,box:[l,y,r,y+1],score});
    for(let x=l;x<r;x++){field.ids[y*w+x]=id;field.semantic[y*w+x]=cls;}
  }
  const original=structuredClone(field);
  const run=post=>{
    const f=finish(field,maps,w,h,post);
    assert.deepEqual(field,original,'Finishing one configuration changed the shared input');
    assert.deepEqual(f.semantic,original.semantic);
    if(post)assert.notEqual(f.ids.buffer,field.ids.buffer);
    for(const [i,id] of f.ids.entries()){
      if(id)assert.equal(f.list[id-1].cls,original.semantic[i]);
      else assert.equal(original.ids[i],0);
    }
    for(const [j,p] of f.list.entries()){
      assert.equal(p.id,j+1);assert.equal(p.area,f.ids.filter(id=>id===p.id).length);
    }
    return f;
  };
  assert.deepEqual(run(null),original);
  const first=run([2.25,1]);
  assert.deepEqual(first.list.map(p=>p.area),[6,4,2]);
  assert.deepEqual(first.list[0].box,[0,0,9,1]);near(first.list[0].score,.7);
  assert.deepEqual(run([1,2.25]).list.map(p=>p.area),[4,2,6]);
  assert.deepEqual(run([2.25,2.25]).list.map(p=>p.area),[6,6]);
  assert.deepEqual(first.list.map(p=>p.sourceMasks),[2,1,1]);
  assert.deepEqual(run([1,1]),{...original,list:original.list.map(p=>({...p,sourceMasks:1}))});
  assert.deepEqual(run([2.25,1]),first);
  const empty={ids:new Uint16Array(w*h),semantic:new Uint8Array(w*h),list:[]};
  assert.deepEqual(finish(empty,maps,w,h,[2.25,1]),empty);
}

function fitting(){
  const hashes=json('SHA256SUMS.json'),distinct=new Set();
  for(const name of ['context','contact','recovery']){
    const recovery=name==='recovery',file=name+(recovery?'/mask.f16':'/parent.f16');
    const data=read(file);
    assert.equal(data.length,2*(387568+9*7));
    const hash=createHash('sha256').update(data).digest('hex');
    assert.equal(hash,hashes[file],file);distinct.add(hash);
    const lines=read(name+'/loss.csv').toString('utf8').trim().split(/\r?\n/);
    const header=recovery?'epoch,steps,loss,class,dice,neighbors,edge':
      'epoch,steps,loss,ce,dice,center,flow,edge,vote,pair,contact';
    assert.equal(lines.shift(),header);
    assert.equal(lines.length,recovery?10:96);
    const steps=Number(lines[0].split(',')[1]);
    assert(Number.isInteger(steps)&&steps>0);
    if(!recovery)assert.equal(steps,7);
    for(const [i,line] of lines.entries()){
      const [epoch,batches,loss,...terms]=line.split(',').map(Number);
      assert.equal(epoch,i+1);assert.equal(batches,steps);
      assert.equal(terms.length,recovery?4:8);
      assert(terms.every(x=>Number.isFinite(x)&&x>=0));
      near(loss,sum(terms,x=>x),1e-6);
      if(name==='context')assert.equal(terms[7],0);
      if(name==='contact')assert(terms[7]>0);
    }
  }
  assert.equal(distinct.size,3);
}

function validation(){
  const {scores,selection}=json('validation.json');
  assert.deepEqual(json('selection.json'),selection);
  const baseline='B_repair_0',ref=scores[baseline],a=ref.all;
  assert.deepEqual([a.eligible,a.overlap.hits,a.all.hits,a.small.hits],[32,13,187,98]);
  const rank=[],options=[null,[2.25,1],[2.25,1.5],[2.7,1]];
  for(const source of ['B','context','contact','B-context','B-contact'])
    for(const fix of ['repair','recovery'])for(const [i,post] of options.entries()){
      const key=[source,fix,i].join('_');
      const s=scores[key],m=s.all,f=s.field;
      assert.deepEqual(s.config,{source,fix,post});
      near(f.maskF1,2*f.hit/(f.ref+f.pred));
      near(f.maskPQ,2*f.iou/(f.ref+f.pred));
      near(f.tinyRecall,f.tinyHit/f.tiny);
      near(s.objective,.30*m.eligible/m.overlap.n+.20*rate(m.overlap)+.15*s.cover+
        .15*f.maskPQ+.10*f.tinyRecall+.10*rate(m.all));
      assert.equal(s.eligible,f.maskF1>=ref.field.maskF1-.005&&f.maskPQ>=ref.field.maskPQ-.005&&
        f.tinyRecall>=ref.field.tinyRecall-.01&&rate(m.all)>=rate(a.all)-.015&&
        rate(m.small)>=rate(a.small)-.02&&m.overlap.hits>=a.overlap.hits&&m.eligible>=a.eligible);
      rank.push(key);
    }
  assert.equal(Object.keys(scores).length,rank.length);
  rank.sort((x,y)=>scores[y].objective-scores[x].objective||x.localeCompare(y));
  const allowed=rank.filter(k=>scores[k].eligible);
  const preferred=allowed.filter(k=>scores[k].all.eligible>a.eligible&&scores[k].objective>ref.objective);
  const best=preferred[0]||allowed[0];
  const comparison=(source,fix,join=false)=>[...allowed,...rank].find(k=>{
    const c=scores[k].config;
    return c.source===source&&c.fix===fix&&(!join||c.post);
  });
  const ids={baseline,grouping:comparison('B','repair',true),context:comparison('context','repair'),
    contact:comparison('contact','repair'),recovery:comparison('B','recovery'),selected:best};
  ids.blend=[...allowed,...rank].find(k=>scores[k].config.source.includes('-'));
  if(ids.grouping===ids.selected)delete ids.grouping;
  if(scores[best].config.post&&best.slice(0,-1)+'0'!==baseline)ids.beforeJoin=best.slice(0,-1)+'0';
  if(!best.startsWith('B_repair_'))ids.groupOnly='B_repair_'+best.slice(-1);
  assert.deepEqual(selection.ids,ids);assert.equal(selection.id,best);
  assert.equal(selection.passed,!!preferred.length);
  const configs=Object.fromEntries(Object.entries(ids).map(([k,id])=>[k,scores[id].config]));
  assert.deepEqual(selection.configs,configs);
  return selection;
}
function verifyRows(rows,s){
  const done=rows.filter(p=>p.complete),leaves=r=>r.flatMap(p=>p.leaves),all=leaves(rows);
  const weed=leaves(rows.filter(p=>p.cls===2)),prior=leaves(rows.filter(p=>!p.extra));
  const cross=rows.filter(p=>p.leaves.some(l=>l.overlap));
  const matched=g=>g.filter(p=>p.parent).length;
  assert.deepEqual(s.anyParents,{n:rows.length,hits:matched(rows)});
  assert.deepEqual(s.crossingParents,{n:cross.length,hits:matched(cross)});
  assert.equal(s.eligible,leaves(cross.filter(p=>p.parent)).filter(l=>l.overlap).length);
  for(const p of rows){
    assert(Number.isInteger(p.parent)&&p.parent>=0);
    const hits=p.leaves.filter(l=>l.match);
    assert.equal(new Set(hits.map(l=>l.match)).size,hits.length);
    assert(hits.length<=p.predicted);
    for(const l of p.leaves)assert(l.match?p.parent&&l.iou>=.5&&l.iou<=1:l.iou===0);
  }
  for(const [k,g] of Object.entries({all,weed,prior,maize:leaves(rows.filter(p=>p.cls===1)),
      small:weed.filter(l=>l.area<150),overlap:all.filter(l=>l.overlap===true),complete:leaves(done)})){
    assert.equal(s[k].n,g.length);
    assert.equal(s[k].hits,g.filter(l=>l.match).length);
    near(s[k].sumIoU,sum(g,l=>l.iou),1e-7*(g.length+1));
    if(k==='maize'||k==='weed'){
      const marked=g.filter(l=>l.overlap);
      assert.deepEqual(s[k+'Crossings'],{n:marked.length,hits:marked.filter(l=>l.match).length});
    }
  }
  assert.equal(s.both,prior.filter(l=>l.both).length);
  assert.equal(s.complete.predicted,sum(done,p=>p.predicted));
  assert.equal(s.complete.plants,done.length);
  const c=s.complete;
  near(c.f1,ratio(2*c.hits,c.predicted+c.n));
  near(c.pq,ratio(2*c.sumIoU,c.predicted+c.n));
}
function fieldTotals(counts){
  const all={ref:0,pred:0,hit:0,iou:0,tiny:0,tinyHit:0};
  for(const r of counts){
    for(const k of Object.keys(all)){
      assert(Number.isFinite(r[k])&&r[k]>=0&&(k==='iou'||Number.isInteger(r[k])));
      all[k]+=r[k];
    }
    assert(r.hit<=Math.min(r.ref,r.pred)&&r.tiny<=r.ref&&r.tinyHit<=Math.min(r.tiny,r.hit));
    assert(r.hit-r.tinyHit<=r.ref-r.tiny&&r.hit*.5<=r.iou&&r.iou<=r.hit);
  }
  return all;
}
// Check both systems and the signed contrast, independently of resampling.
function estimates(record,refs,a,b){
  assert.equal(record.references,refs);
  assert.deepEqual(record.denominator,[a[1],b[1]]);
  near(record.numerator[0],a[0]);near(record.numerator[1],b[0]);
  const x=ratio(...a),y=ratio(...b);
  near(record.baseline,x);near(record.selected,y);
  near(record.difference,x===null||y===null?null:y-x);
  const z=record.bootstrapSigns;
  assert.equal(z.positive+z.negative+z.zero,record.valid);
  assert.equal(record.valid+z.missing,10000);
  if(record.valid)assert(Number.isFinite(record.low)&&Number.isFinite(record.high)&&record.low<=record.high);
  else assert(record.low===null&&record.high===null);
}
function aligned(rows){
  const make=a=>new Map(a.map(r=>[JSON.stringify([r.file,r.id]),r]));
  const a=make(rows.baseline),b=make(rows.selected);
  assert(a.size===rows.baseline.length&&a.size===b.size&&b.size===rows.selected.length);
  const ref=p=>[p.cls,p.panel,p.complete,p.extra,p.leaves.map(l=>[l.area,l.overlap])];
  return Array.from(a,([key,p])=>{
    const q=b.get(key);
    assert(q&&panels.pooled.includes(p.panel));
    assert.deepEqual(ref(p),ref(q));
    return [p,q];
  });
}
function intervals(rows,counts,ci){
  assert.equal(ci.seed,8881);assert.equal(ci.repetitions,10000);
  assert.equal(ci.primary,'pooled');
  const pairs=aligned(rows);
  const [a,b]=systems.map(k=>fieldTotals(counts[k]));
  assert.equal(ci.field.photos,26);
  for(const [name,fn] of Object.entries({
      maskF1:r=>[2*r.hit,r.ref+r.pred],maskPQ:r=>[2*r.iou,r.ref+r.pred],tinyRecall:r=>[r.tinyHit,r.tiny]})){
    estimates(ci.field.metrics[name],name==='tinyRecall'?a.tiny:a.ref,fn(a),fn(b));
  }
  const filters={
    all:()=>true,small:(p,l)=>p.cls===2&&l.area<150,overlap:(p,l)=>l.overlap,
    maizeOverlap:(p,l)=>p.cls===1&&l.overlap,weedOverlap:(p,l)=>p.cls===2&&l.overlap,
    priorBoth:p=>!p.extra,completeF1:p=>p.complete,completePQ:p=>p.complete,
    parentEligibility:(p,l)=>l.overlap,maizeParentEligibility:(p,l)=>p.cls===1&&l.overlap,
    weedParentEligibility:(p,l)=>p.cls===2&&l.overlap
  };
  for(const [group,list] of Object.entries(panels)){
    const report=ci[group],part=pairs.filter(([p])=>list.includes(p.panel));
    assert.deepEqual(report.panels,list);
    assert.equal(report.plants,part.length);
    assert.equal(report.photos,new Set(part.map(([p])=>p.file)).size);
    for(const [name,include] of Object.entries(filters)){
      const r=report.metrics[name],complete=name.startsWith('complete');
      const numer=[0,0],denom=[0,0],joint=[0,0,0,0],files=new Set();
      let plants=0;
      for(const row of part){
        const p=row[0];
        let count=0;
        for(const [i,l] of p.leaves.entries()){
          if(!include(p,l))continue;
          count++;
          const ok=row.map((q,j)=>{
            const item=q.leaves[i];
            const hit=Number(Boolean(name.endsWith('Eligibility')?q.parent:name==='priorBoth'?item.both:item.match));
            numer[j]+=name==='completePQ'?2*item.iou:(complete?2:1)*hit;
            denom[j]++;
            return hit;
          });
          joint[2*ok[0]+ok[1]]++;
        }
        if(!count)continue;
        plants++;files.add(p.file);
        if(complete)row.forEach((q,j)=>denom[j]+=q.predicted);
      }
      assert.equal(r.plants,plants);assert.equal(r.photos,files.size);
      assert.deepEqual([r.neither,r.gained,r.lost,r.both],joint);
      estimates(r,sum(joint,x=>x),[numer[0],denom[0]],[numer[1],denom[1]]);
    }
  }
}
function results(selection){
  const data=json('results.json'),{rows,fieldCounts,scores}=data;
  assert.deepEqual(data.selection,selection);
  for(const [name,cfg] of Object.entries(selection.configs))assert.deepEqual(scores[name].config,cfg);
  const previous=json('../overlap/results.json');
  assert.deepEqual(rows.baseline,previous.rows.selected);
  const keys=[];
  for(const name of Object.keys(selection.configs)){
    const s=scores[name],plants=rows[name],counts=fieldCounts[name];
    const byPhoto=new Map(counts.map(r=>[r.file,r]));
    assert.equal(byPhoto.size,26);assert.equal(counts.length,26);
    assert(plants.every(p=>byPhoto.has(p.file)));
    keys.push(counts.map(r=>[r.file,r.ref,r.tiny]).sort());
    const f=fieldTotals(counts);
    for(const [k,v] of Object.entries(f))near(s.field[k],v,k==='iou'?2e-6:1e-9);
    const den=f.ref+f.pred;
    for(const [k,v] of Object.entries({maskF1:2*f.hit/den,maskPQ:2*f.iou/den,tinyRecall:f.tinyHit/f.tiny})){
      near(s.field[k],v);near(s.ownership[k==='maskF1'?'mask':k],v);
    }
    assert.equal(f.tinyHit,s.ownership.dense.tinyMatched);assert.equal(f.tiny,s.ownership.dense.tinyWeeds);
    verifyRows(plants,s.all);
    for(const panel of panels.pooled)verifyRows(plants.filter(p=>p.panel===panel),s[panel]);
    assert(s.covered<=s.all.eligible&&s.cover>=0&&s.cover<=1);
  }
  for(const key of keys)assert.deepEqual(key,keys[0]);
  const report=json('intervals.json');
  intervals(rows,fieldCounts,report);
  for(const k of ['context','blend']){
    const pair=rec=>({baseline:rec.baseline,selected:rec[k]});
    intervals(pair(rows),pair(fieldCounts),report.comparisons[k]);
  }
}

assert(process.argv.length===2||process.argv.length===3&&process.argv[2]==='--self-test');
mergeTest();
assert.deepEqual(fieldTotals([{ref:3,pred:2,hit:2,iou:1.75,tiny:1,tinyHit:1},
  {ref:2,pred:1,hit:1,iou:.5,tiny:1,tinyHit:0}]),{ref:5,pred:3,hit:3,iou:2.25,tiny:2,tinyHit:1});
assert.throws(()=>fieldTotals([{ref:2,pred:1,hit:1,iou:.49,tiny:0,tinyHit:0}]));
console.log('Verified class-specific merging, unchanged original IDs and synthetic field counts.');
if(process.argv.length===2){
  fitting();results(validation());
  console.log('Verified training logs, model hashes, validation choices, baseline continuity and paired point estimates.');
}
