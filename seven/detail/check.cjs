/* Offline release checks. From the repository root run node seven/detail/check.cjs.
   Uses only Node built-ins, released records, weights and the bundled RGB example. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{inflateSync}=require('node:zlib');
const detail=require('./infer.js'),{create}=require('../net.js'),rot=require('../association/infer.js');
const {link}=require('../decode.js');
const read=f=>fs.readFileSync(path.resolve(__dirname,f));
const json=f=>JSON.parse(read(f));
const near=(x,y,e=2e-7)=>assert(Math.abs(x-y)<e,x+' != '+y);
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0);
const names=['focus','cross'];
const key=c=>[c.model,c.passes,c.cut,c.radius,+c.refine].join('/');
const selected=json('selection.json'),box=json('box-selection.json');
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
  near(c.f1,2*c.hits/(c.predicted+c.n));
  near(c.pq,2*c.sumIoU/(c.predicted+c.n));
}
function scores(){
  const v=json('validation.json'),r=json('results.json');
  assert.deepEqual(v.selection,selected);
  assert.deepEqual(r.settings,selected);
  const rank=[],rate=x=>x.hits/x.n;
  for(const model of names)for(const passes of [1,2])for(const cut of [.32,.48,.62])
    for(const radius of [8,12])for(const refine of [false,true]){
      const cfg={model,passes,cut,radius,shift:refine?.94:.82,refine};
      const s=v.scores[key(cfg)],c=s.complete;
      near(c.pq,2*c.sumIoU/(c.n+c.predicted));
      const score=.35*rate(s.all)+.25*rate(s.small)+.2*rate(s.overlap)+.2*c.pq;
      near(score,s.objective);
      rank.push({cfg,score});
    }
  rank.sort((a,b)=>b.score-a.score||a.cfg.passes-b.cfg.passes);
  assert.equal(Object.keys(v.scores).length,49);
  assert.deepEqual(rank[0].cfg,selected.winner);
  for(const name of names)assert.deepEqual(rank.find(x=>x.cfg.model===name).cfg,selected.best[name]);
  for(const k of ['previous',...names.map(n=>key(selected.best[n]))]){
    verifyRows(r.rows[k],r.scores[k]);
    const o=r.scores[k].ownership;
    near(o.pointRate,o.all.correct/o.all.points);
    near(o.pairRate,o.all.success/o.all.pairs);
    near(o.tinyRecall,o.dense.tinyMatched/o.dense.tinyWeeds);
  }
  const opts=json('box-validation.json');
  assert.equal(opts.length,9);
  for(const passes of [1,2,4])for(const cut of [.35,.5,.65])
    assert(opts.some(o=>o.config.passes===passes&&o.config.cut===cut));
  opts.sort((a,b)=>b.meanPlantIoU-a.meanPlantIoU||a.config.passes-b.config.passes);
  assert.deepEqual(opts[0].config,box);
  for(const f of ['box-test.json','challenge-results.json']){
    if(f==='challenge-results.json'&&!fs.existsSync(path.join(__dirname,f)))continue;
    const t=json(f),s=t.assisted;
    assert.deepEqual(s.config,box);
    near(s.meanPlantIoU,sum(t.rows,p=>p.plantIoU)/t.rows.length);
    assert.equal(s.matchedPlants,t.rows.filter(p=>p.parent).length);
    verifyRows(t.rows,s.leaves);
    for(const k of ['previous','automatic'])if(t[k])verifyRows(t[k+'Rows'],t[k]);
  }
}
function runs(){
  for(const model of [...names,'box']){
    const lines=read(model+'/loss.csv').toString().trim().split(/\r?\n/);
    const isBox=model==='box';
    assert.equal(lines.shift(),isBox?'epoch,steps,loss,class,dice,neighbors,edge':
      'epoch,steps,loss,foreground,centers,displacement,seams');
    assert.equal(lines.length,isBox?24:144);
    lines.forEach((line,i)=>{
      const [epoch,steps,loss,...parts]=line.split(',').map(Number);
      assert.equal(epoch,i+1);assert.equal(steps,isBox?159:10);
      assert.equal(parts.length,4);assert(parts.every(x=>Number.isFinite(x)&&x>=0));
      near(loss,sum(parts,x=>x),4e-7);
    });
  }
  const manifest=json('../models.json');
  const files=['engine.wasm','association/B/parent.f16','association/D/leaves.f16',
    'detail/box/box.f16','detail/focus/leaf.f16','detail/cross/leaf.f16'];
  // The comparison model is not fetched by the browser.
  for(const f of files){
    const hash=f==='detail/cross/leaf.f16'?'4254155029470175f05769114a2bae6d650691a1d3cc07eb8c6e8856ad5a402a':manifest[f];
    assert.equal(createHash('sha256').update(read('../'+f)).digest('hex'),hash,f);
    if(manifest[f])assert.equal(hash,manifest[f]);
  }
}
scores();runs();
function geometry(){
  // Echo the prompt membership bit as weed foreground, independently of RGB.
  const echo={run(data,w,h){
    const m=Array.from({length:7},()=>new Float32Array(w*h).fill(-10));
    m[0].fill(0);
    for(let i=0;i<w*h;i++)if(data[i*4+2]>=128)m[2][i]=10;
    return m;
  }};
  const none={run(){assert.fail('Unexpected inference');}};
  for(const [w,h] of [[43,27],[21,52]])for(const c of [3,4]){
    const img=Uint8Array.from({length:w*h*c},(_,i)=>(i*31+41)%256);
    const cfg={passes:4,cut:.65};
    for(const bounds of [[0,0,w,h],[0,2,11,15],[w-13,h-8,w,h],[3,8,18,14]]){
      const field=detail.isolate(echo,img,w,h,bounds,cfg);
      const [l,t,r,b]=bounds;
      assert.deepEqual(field.list[0].box,bounds);
      assert.equal(field.list[0].area,(r-l)*(b-t));
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        const expected=+(x>=l&&x<r&&y>=t&&y<b);
        assert.equal(field.ids[y*w+x],expected);
        assert.equal(field.semantic[y*w+x],2*expected);
      }
      const features=detail.predict(echo,img,w,h,field);
      assert.equal(features.length,1);
      const scale=76/Math.max(r-l,b-t);
      for(const [i,x,y] of features[0].points){
        near(x,47.5+(i%w-(r+l-1)/2)*scale);
        near(y,47.5+((i/w|0)-(t+b-1)/2)*scale);
      }
      assert.equal(detail.decode(field,features,w,h,selected.winner).list.length,0);
      assert.deepEqual(detail.predict(none,img,w,h,field,1,new Set()),[]);
    }
    const empty=detail.isolate(echo,img,w,h,[0,0,2,2],cfg);
    assert.equal(empty.list.length,0);assert(!empty.ids.some(Boolean));
    const feat=detail.predict(none,img,w,h,empty);
    assert.deepEqual(feat,[]);
    assert(!detail.decode(empty,feat,w,h,selected.winner).ids.some(Boolean));
    for(const bad of [[0,0,0,h],[-1,0,2,2],[0,1.1,2,2],[0,0,w+1,h],[2,4,3,2]])
      assert.throws(()=>detail.isolate(none,img,w,h,bad,cfg),/Invalid box/);
  }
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
async function live(){
  const {rgb,w,h}=example(),wasm=read('../engine.wasm');
  const net=file=>create(wasm,read(file),7);
  const plants=rot.group(rot.predict(await net('../association/B/parent.f16'),rgb,w,h,4),w,h,'broadJoin');
  const ids=plants.ids.slice();
  const old=link(plants,(await net('../association/D/leaves.f16')).run(rgb,w,h),w,h);
  hierarchy(plants,old,w,h);
  const leaf=await net('focus/leaf.f16'),boxNet=await net('box/box.f16');
  function decode(model,img,field,cfg){
    const f=detail.predict(model,img,w,h,field,cfg.passes);
    const m=detail.decode(field,f,w,h,cfg);
    hierarchy(field,m,w,h);
    return m;
  }
  const focus=decode(leaf,rgb,plants,selected.winner);
  const cross=decode(await net('cross/leaf.f16'),rgb,plants,selected.best.cross);
  assert.deepEqual(plants.ids,ids);
  const target=plants.list.slice().sort((a,b)=>b.area-a.area)[0];
  const rgba=Uint8ClampedArray.from({length:4*w*h},(_,i)=>i%4===3?255:rgb[(i>>2)*3+i%4]);
  const isolated=detail.isolate(boxNet,rgb,w,h,target.box,box);
  assert.equal(isolated.list.length,1);
  assert.deepEqual(detail.isolate(boxNet,rgba,w,h,target.box,box),isolated);
  const prompted=decode(leaf,rgba,isolated,selected.winner);
  assert.deepEqual(prompted,decode(leaf,rgb,isolated,selected.winner));
  console.log('Verified selections, scores, training logs, hashes, RGB/RGBA geometry and leaf ownership.');
  console.log('Example leaves (previous, focus, cross, single box):',old.list.length,focus.list.length,cross.list.length,prompted.list.length);
}
geometry();
live().catch(e=>{console.error(e);process.exitCode=1;});
