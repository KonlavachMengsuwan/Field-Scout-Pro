/* Offline release checks. From the repository root run node seven/crowd/check.cjs.
   Uses only Node built-ins, released records, weights and the bundled RGB example. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{inflateSync}=require('node:zlib');
const crowd=require('./infer.js'),detail=require('../detail/infer.js'),{create}=require('../net.js'),rot=require('../association/infer.js');
const {trace}=require('../stem/connect.js'),stem=require('../stem/predict.js');
const read=f=>fs.readFileSync(path.resolve(__dirname,f));
const json=f=>JSON.parse(read(f));
const near=(x,y,e=2e-7)=>assert(Math.abs(x-y)<e,x+' != '+y);
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0);
function verifyRows(rows,s){
  const done=rows.filter(p=>p.complete),leaves=r=>r.flatMap(p=>p.leaves),all=leaves(rows);
  const weed=leaves(rows.filter(p=>p.cls===2)),prior=leaves(rows.filter(p=>!p.extra));
  for(const p of rows){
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
  }
  assert.equal(s.both,prior.filter(l=>l.both).length);
  assert.equal(s.complete.predicted,sum(done,p=>p.predicted));
  assert.equal(s.complete.plants,done.length);
  const c=s.complete;
  if(c.n+c.predicted===0){assert.equal(c.f1,null);assert.equal(c.pq,null);return;}
  near(c.f1,2*c.hits/(c.predicted+c.n));
  near(c.pq,2*c.sumIoU/(c.predicted+c.n));
}
// Decode the bundled 8-bit RGB, non-interlaced row.png using Node zlib.
function example(){
  const buf=read('../row.png'),w=buf.readUInt32BE(16),h=buf.readUInt32BE(20);
  assert.deepEqual([...buf.subarray(24,29)],[8,2,0,0,0]);
  const chunks=[];
  for(let i=8;i<buf.length;){
    const n=buf.readUInt32BE(i);
    if(buf.toString('ascii',i+4,i+8)==='IDAT')chunks.push(buf.subarray(i+8,i+8+n));
    i+=12+n;
  }
  const bytes=inflateSync(Buffer.concat(chunks)),out=new Uint8Array(3*w*h);
  let p=0,j=0;
  for(let y=0;y<h;y++){
    const f=bytes[p++];assert(f<=4);
    for(let x=0;x<w*3;x++,j++){
      const a=x<3?0:out[j-3],b=y?out[j-w*3]:0,c=x<3||!y?0:out[j-w*3-3];
      const A=Math.abs(b-c),B=Math.abs(a-c),C=Math.abs(a+b-2*c);
      const paeth=A<=B&&A<=C?a:B<=C?b:c;
      out[j]=bytes[p++]+[0,a,b,(a+b)>>1,paeth][f];
    }
  }
  assert.equal(p,bytes.length);
  return {rgb:out,w,h};
}
function hierarchy(field,leaves,w,h){
  assert(leaves.list.length>0);
  const counts=leaves.list.map(()=>0);
  assert.equal(leaves.ids.length,w*h);
  for(let i=0;i<w*h;i++)if(leaves.ids[i]){
    const j=leaves.ids[i]-1,o=leaves.list[j],p=field.list[field.ids[i]-1];
    assert(p&&o&&o.id===j+1&&o.parent===p.id&&o.cls===p.cls);
    const [l,t,r,b]=o.box;
    assert(i%w>=l&&i%w<r&&(i/w|0)>=t&&(i/w|0)<b);
    counts[j]++;
  }
  assert.deepEqual(counts,leaves.list.map(o=>o.area));
}

const selection=json('selection.json'),{mask,leaf}=selection.selected;
function validate(){
  const m=json('masks.json'),control=m.scores[0];
  const grid=[{min:0}];
  for(const min of [90,240])for(const cut of [.38,.55,.72])for(const keep of [.06,.26])grid.push({min,cut,keep});
  assert.deepEqual(m.scores.map(s=>s.config),grid);
  for(const s of m.scores)near(s.objective,.45*s.overlap+.25*s.all+.2*s.maskPQ+.1*s.tinyRecall);
  const choices=m.scores.slice(1).filter(s=>s.tinyRecall>=control.tinyRecall-.01&&s.mask>=control.mask-.01);
  choices.sort((a,b)=>b.objective-a.objective);
  assert.deepEqual(m.chosen,choices[0]?.config||control.config);
  const v=json('validation.json'),scores=v.scores,ref=scores.baseline;
  assert.deepEqual(v.selection,selection);
  const rate=s=>s.hits/s.n;
  for(const s of Object.values(scores)){
    const c=s.complete;
    near(c.pq,2*c.sumIoU/(c.predicted+c.n));
    near(s.objective,.5*rate(s.overlap)+.25*rate(s.all)+.15*rate(s.small)+.1*c.pq);
    assert.equal(s.overlap.hits,s.maizeCrossings.hits+s.weedCrossings.hits);
  }
  const configs={},names=['focus','clean','mixed'];
  for(const name of names)for(const mask of [{min:0},m.chosen])for(const passes of [1,2])
    for(const cut of [.32,.48])for(const refine of [false,true])for(const trim of name==='mixed'?[0,.4]:[0]){
      const id=[name,mask.min,passes,cut,+refine,trim].join('/');
      assert(scores[id]);
      configs[id]={mask,leaf:{name,passes,cut,refine,trim}};
    }
  assert.equal(Object.keys(scores).length,66);
  const rank=Object.keys(configs).sort((a,b)=>scores[b].objective-scores[a].objective||
    configs[a].leaf.passes-configs[b].leaf.passes);
  const robust=rank.filter(k=>rate(scores[k].small)>=rate(ref.small)-.02&&rate(scores[k].all)>=rate(ref.all)-.01);
  const passed=robust.filter(k=>scores[k].overlap.hits>ref.overlap.hits&&scores[k].objective>ref.objective);
  const id=passed[0]||robust[0]||rank[0];
  assert.equal(selection.id,id);
  assert.equal(selection.passed,!!passed.length);
  assert.deepEqual(selection.selected,configs[id]);
  for(const name of names){
    const first=[...robust,...rank].find(k=>configs[k].leaf.name===name);
    assert.deepEqual(selection.best[name],configs[first]);
  }
  assert.equal(id,'mixed/90/2/0.32/1/0.4');
}
function testScores(){
  if(!fs.existsSync(path.resolve(__dirname,'results.json'))){
    console.log('Test results absent. Skipping test summaries.');return;
  }
  const t=json('results.json');
  assert.deepEqual(t.selection,selection);
  assert.deepEqual(t.configs.selected,selection.selected);
  for(const name of ['focus','clean','mixed'])assert.deepEqual(t.configs[name],selection.best[name]);
  for(const k of ['baseline','selected']){
    const rows=t.rows[k],s=t.scores[k],o=s.ownership;
    for(const subset of ['all','previous','main','challenge','fresh']){
      const a=rows.filter(r=>subset==='all'||(subset==='previous'?r.panel!=='fresh':r.panel===subset));
      verifyRows(a,s[subset]);
      const crossed=a.flatMap(r=>r.leaves.filter(l=>l.overlap).map(l=>({...l,cls:r.cls,parent:r.parent})));
      assert.equal(s[subset].eligible,crossed.filter(l=>l.parent).length);
      for(const [cls,name] of [[1,'maizeCrossings'],[2,'weedCrossings']]){
        const g=crossed.filter(l=>l.cls===cls);
        assert.deepEqual(s[subset][name],{n:g.length,hits:g.filter(l=>l.match).length});
      }
    }
    near(o.pointRate,o.all.correct/o.all.points);
    near(o.pairRate,o.all.success/o.all.pairs);
    near(o.tinyRecall,o.dense.tinyMatched/o.dense.tinyWeeds);
  }
  assert.deepEqual(t.scores.selected,t.scores[leaf.name]);
  console.log('Verified baseline and selected test panels.');
}
function runs(){
  const manifest=json('../models.json');
  const files=['engine.wasm','association/B/parent.f16','detail/focus/leaf.f16','stem/B/stem.f16',
    'crowd/repair/mask.f16','crowd/mixed/leaf.f16'];
  for(const file of files)assert.equal(createHash('sha256').update(read('../'+file)).digest('hex'),manifest[file],file);
  assert.equal(createHash('sha256').update(read('clean/leaf.f16')).digest('hex'),
    '553351eb170dc2b31e04581bb7b903c2a7a0eca5d304233acfbfc639c928f24e');
  for(const [name,n,batches,final] of [['clean',100,12,.2393552],['mixed',100,12,.2837799],['repair',18,186,.5616475]]){
    const lines=read(name+'/loss.csv').toString().trim().split(/\r?\n/);
    assert.equal(lines.shift(),name==='repair'?'epoch,steps,loss,class,dice,neighbors,edge':
      'epoch,steps,loss,foreground,centers,displacement,seams');
    assert.equal(lines.length,n);
    lines.forEach((s,i)=>{
      const [epoch,steps,loss,...parts]=s.split(',').map(Number);
      assert.equal(epoch,i+1);assert.equal(steps,batches);assert.equal(parts.length,4);
      assert(parts.every(x=>Number.isFinite(x)&&x>=0));
      near(loss,sum(parts,x=>x),4e-7);
      if(i+1===n)near(loss,final);
    });
  }
}
validate();testScores();runs();
function rectangles(w,h,boxes){
  const ids=new Uint16Array(w*h),semantic=new Uint8Array(w*h);
  const list=boxes.map((box,j)=>{
    const [l,t,r,b]=box,id=j+1,cls=j%2+1;
    for(let y=t;y<b;y++)for(let x=l;x<r;x++){ids[y*w+x]=id;semantic[y*w+x]=cls;}
    return {box,id,cls,area:(r-l)*(b-t)};
  });
  return {list,ids,semantic};
}
function partition(field,before,w,h){
  assert.equal(field.list.length,before.list.length);
  const stats=field.list.map(()=>({box:[w,h,0,0],n:0}));
  for(let i=0;i<w*h;i++){
    const id=field.ids[i];
    if(!id){if(before.ids[i])assert.equal(field.semantic[i],0);continue;}
    const s=stats[id-1],p=field.list[id-1],x=i%w,y=i/w|0;
    assert.equal(p.cls,field.semantic[i]);s.n++;
    s.box=[Math.min(x,s.box[0]),Math.min(y,s.box[1]),Math.max(x+1,s.box[2]),Math.max(y+1,s.box[3])];
  }
  for(const [j,p] of field.list.entries()){
    const q=before.list[j];
    assert.equal(p.id,q.id);assert.equal(p.cls,q.cls);
    assert(p.area>=.32*q.area);
    assert.equal(stats[j].n,p.area);assert.deepEqual(stats[j].box,p.box);
  }
}
function geometry(){
  const none={run(){assert.fail('Unnecessary inference');}};
  // Decode the embedded prior independently as maize. The projection should
  // recover the same mask on all borders, despite replicated image context.
  const echo={run(bytes,w,h){
    assert.equal(w,128);assert.equal(h,128);
    const m=Array.from({length:7},()=>new Float32Array(w*h).fill(-10));
    m[0].fill(0);
    for(let i=0;i<w*h;i++)if(bytes[4*i+2]>=128)m[1][i]=10;
    return m;
  }};
  for(const [w,h] of [[43,27],[21,52]]){
    const rgb=Uint8Array.from({length:w*h*3},(_,i)=>(i*31+17)%256);
    const rgba=Uint8ClampedArray.from({length:w*h*4},(_,i)=>i%4===3?i%251:rgb[3*(i>>2)+i%4]);
    for(const box of [[0,0,w,h],[0,2,11,15],[w-13,h-8,w,h],[3,8,18,14]]){
      const f=rectangles(w,h,[box]),p=f.list[0];
      const patch=crowd.patch(rgb,w,h,f,p);
      assert.deepEqual(crowd.patch(rgba,w,h,f,p),patch);
      const [l,t,r,b]=box;
      near(patch.scale,80/Math.max(r-l,b-t));
      near(patch.cx,(r+l-1)/2);near(patch.cy,(b+t-1)/2);
      for(const img of [rgb,rgba]){
        const offers=crowd.candidates(echo,img,w,h,f,4);
        assert.equal(offers.length,1);
        assert.deepEqual(crowd.repair(f,offers,w,h,mask),f);
        f.list[0].cls=2;
        assert.deepEqual(crowd.candidates(echo,img,w,h,f),[]);
        f.list[0].cls=1;
      }
    }
    const empty=rectangles(w,h,[]);
    assert.deepEqual(crowd.candidates(none,rgb,w,h,empty),[]);
    assert.deepEqual(crowd.repair(empty,[],w,h,mask),empty);
    assert.deepEqual(crowd.separate(empty,[],w,h,leaf),{list:[],ids:new Uint16Array(w*h)});
    assert.deepEqual(crowd.candidates(none,rgb,w,h,rectangles(w,h,[[0,0,8,10]])),[]);
  }
}
function contest(){
  const w=34,h=10,f=rectangles(w,h,[[0,0,10,10],[10,0,20,10],[20,0,25,10]]);
  const snapshot=structuredClone(f);
  const offer=(id,fn)=>({id,left:0,top:0,right:w,bottom:h,
    prob:Float32Array.from({length:w*h},(_,i)=>fn(i%w))});
  const first=offer(1,x=>x<12?.78:0);
  const second=offer(2,x=>x>=12?.91:x>=8?.80:0);
  const repaired=crowd.repair(f,[first,second],w,h,mask);
  partition(repaired,f,w,h);
  assert.deepEqual(repaired,crowd.repair(f,[second,first],w,h,mask));
  assert.deepEqual(repaired.ids,Uint16Array.from(f.ids,(id,i)=>i%w>=25?2:id));
  const stolen=crowd.repair(f,[first,offer(2,x=>x>=8?.99:0)],w,h,mask);
  assert.equal(stolen.ids[8],2);assert.equal(stolen.ids[21],3);
  partition(stolen,f,w,h);
  // A loses all pixels. Restoring A also deprives B of its entire new
  // assignment, forcing a second protection pass.
  const cascade=[offer(1,()=>0),offer(2,x=>x<10?1:0)];
  assert.deepEqual(crowd.repair(f,cascade,w,h,mask),snapshot);
  assert.equal(crowd.repair(f,cascade,w,h,{min:0}),f);
  assert.deepEqual(f,snapshot);
}
async function live(){
  const {rgb,w,h}=example(),wasm=read('../engine.wasm');
  const net=file=>create(wasm,read(file),7);
  const base=rot.group(rot.predict(await net('../association/B/parent.f16'),rgb,w,h,4),w,h,'broadJoin');
  const snapshot=structuredClone(base);
  const offers=crowd.candidates(await net('repair/mask.f16'),rgb,w,h,base);
  assert(offers.length>0&&offers.length<=64);
  const revised=crowd.repair(base,offers,w,h,mask);
  assert.deepEqual(base,snapshot);
  assert(revised.ids.some((id,i)=>id!==base.ids[i]));
  partition(revised,base,w,h);
  const vectors=stem.predict(await net('../stem/B/stem.f16'),rgb,w,h,4);
  const xy=([x,y])=>y*w+x;
  function check(field,leaves){
    hierarchy(field,leaves,w,h);
    trace(field,leaves,w,vectors,'peak');
    for(const l of leaves.list){
      assert.equal(field.ids[xy(l.junction)],l.parent);
      assert.equal(leaves.ids[xy(l.base)],l.id);
      assert.equal(leaves.ids[xy(l.interior)],l.id);
    }
    return leaves.list.length;
  }
  const old=detail.predict(await net('../detail/focus/leaf.f16'),rgb,w,h,base);
  const prior=check(base,detail.decode(base,old,w,h,json('../detail/selection.json').winner));
  const features=detail.predict(await net('mixed/leaf.f16'),rgb,w,h,revised,leaf.passes);
  const next=crowd.separate(revised,features,w,h,leaf);
  for(const p of features)for(const v of p.points)if(v[5]<leaf.trim)assert.equal(next.ids[v[0]],0);
  const current=check(revised,next);
  console.log('Verified validation selection, model hashes, training logs, geometry, mask competition and ownership.');
  console.log('Example plants, accepted proposals, previous leaves, selected leaves:',base.list.length,offers.length,prior,current);
}
geometry();contest();
live().catch(e=>{console.error(e);process.exitCode=1;});
