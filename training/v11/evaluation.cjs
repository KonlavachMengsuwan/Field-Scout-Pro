// Compare the finished field output, including mask arbitration and potato review.
'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const S=require('./score/index.cjs'),B=require('./base/load.cjs');
global.Overlap=require('./app/overlap.js');global.ScoutMix=require('./app/mix.js');
const D=require('./app/detail.js');
const read=f=>JSON.parse(fs.readFileSync(f,'utf8').replace(/^\uFEFF/,''));
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const store=(file,value)=>{fs.mkdirSync(path.dirname(file),{recursive:true});fs.writeFileSync(file,JSON.stringify(value,null,1)+'\n')};
const old={cut:.32,matched:0,blend:1,minArea:225,floor:.72,limit:30,verify:0};
const candidates=['A','B','C','D','E'];
const grid=(key)=>{
 const all=[];
 for(const verify of key==='E'?[.25,.55,1]:[0])
 for(const blend of [1,.75])
 for(const minArea of [225,144,289])
 for(const cut of [.32,.2,.26,.38,.44,.5,.56,.62])
 for(const matched of [0,.15,.25,.35,.45])
     all.push({...old,cut,matched,minArea,blend,verify});
 return all;
};
const checks=new Map();
function source(name,key,raw){
 if(key==='old'||key==='control')return {results:raw.detail.tiny,ms:null};
 const cache=k=>{
   if(!checks.has(k))checks.set(k,createHash('sha256').update(require('./probe.cjs').pageSource(k)).digest('hex'));
   const record=JSON.parse(zlib.gunzipSync(fs.readFileSync('candidate/'+k+'/'+name+'.gz')));
   assert.equal(record.hash,checks.get(k),'Mismatched WASM source or weights '+k);
   if(k==='E')assert.equal(record.parent,hash('candidate/D/'+name+'.gz'),'D proposal order');
   return record;
 };
 const detector=cache(key==='E'?'D':key);assert.equal(name,detector.name);
 const {results}=detector;
 if(key==='E'){
   const v=cache('E');assert.equal(v.name,name);assert.equal(v.results.length,results.length);
   for(let i=0;i<results.length;i++)results[i].verify=v.results[i];
   detector.ms+=v.ms;
 }
 return detector;
}
// Fast, exact count-only version of final mask arbitration used during tuning. Never used for final results.
function fast(field,raw,review,tiny,config,memo){
 const {w,h}=raw;
 const chosen=D.weeds(review,tiny,config,.32);
 const k=chosen.map(p=>p.src?'p'+memo.index.get(p.src.values):p.id+':'+p.box.join(',')).join('|');
 if(memo.rows.has(k))return memo.rows.get(k);
 const kept=new Set(),items=[],used=new Set();
 for(const p of chosen)if(!p.src){kept.add(p.id);items.push(p)}
 const minimum=Math.max(2,Math.round(4*w*h/(704*704)));
 for(const p of chosen)if(p.src){
    const c=p.src;
    let active=memo.pixels.get(c.values);
    if(!active){
      active=[];let j=0;
      for(let y=c.y1;y<c.y2;y++)for(let x=c.x1;x<c.x2;x++,j++)if(c.values[j]>=-3)active.push(y*w+x);
      memo.pixels.set(c.values,active);
    }
    const free=active.filter(i=>!kept.has(field.masks[i])&&!used.has(i));
    if(free.length<minimum||free.length<active.length*(p.weed?.52:.29))continue;
    for(const i of free)used.add(i);
    items.push(p);
 }
 const boxes=items.map(p=>[p.weed,p.box]);
 const row=S.score(memo.name,items);
 const result={row,boxes};memo.rows.set(k,result);
 return result;
}
function exact(field,raw,tiny,config){
 const data={...raw,detail:{...raw.detail,tiny},detailConfig:{...raw.detailConfig,tiny:config}};
 return D.apply({...field,masks:field.masks.slice()},data,.4,.32).items;
}
function tune(key,partial=false){
 const configs=grid(key),trials=configs.map(config=>({config,rows:[]}));
 let frames=0,unique=0;
 for(const name of S.list('val')){
   if(partial&&(!fs.existsSync(B.file(name))||(!['control','old'].includes(key)&&!fs.existsSync('candidate/'+key+'/'+name+'.gz'))))continue;
   const {field,raw}=B.load(name),tiny=source(name,key,raw).results;
   const review=D.reviewField(field,raw,.4);
   const index=new Map(tiny.concat(raw.detail.potatoes).map((c,i)=>[c.values,i]));
   const memo={name,rows:new Map(),pixels:new Map(),index};
   for(const [j,t] of trials.entries()){
     const {row,boxes}=fast(field,raw,review,tiny,t.config,memo);t.rows.push(row);
     if(j===frames%trials.length||partial&&j===0){
        const full=exact(field,raw,tiny,t.config);
        assert.deepEqual(boxes,full.map(p=>[p.weed,p.box]),key+' '+name);
     }
   }
   frames++;unique+=memo.rows.size;
 }
 assert(frames>0);
 const summaries=trials.map(({config,rows})=>({config,metrics:S.aggregate(rows)}));
 if(!partial)store('evidence/val/grid-'+key+'.json',summaries);
 console.log('Validation sweep',key,frames,unique,'distinct predictions',trials.length,'settings');
 return summaries;
}
function summarize(key,split,config,partial=false,label=key){
 const rows=[],photos=[],timings=[];
 for(const name of S.list(split)){
   if(partial&&(!fs.existsSync(B.file(name))||(!['control','old'].includes(key)&&!fs.existsSync('candidate/'+key+'/'+name+'.gz'))))continue;
   const {field,raw}=B.load(name),{results,ms}=source(name,key,raw);
   const items=exact(field,raw,results,config);
   rows.push(S.score(name,items));
   photos.push({name,items:items.map(p=>({weed:p.weed,box:p.box,id:p.id,px:p.px,score:p.score}))});
   if(ms!==null)timings.push(ms);
 }
 const metrics=S.aggregate(rows);
 if(!partial){
   store('evidence/'+split+'/'+label+'-rows.json',rows);
   store('evidence/'+split+'/'+label+'-boxes.json',photos);
   if(timings.length)store('evidence/'+split+'/'+label+'-ms.json',timings);
 }
 return metrics;
}
// Select using validation only. A guarded score rewards recall and precision, with constraints on errors elsewhere.
const policy='Tier 3 needs more tiny hits and fewer tiny false positives. Tier 2 allows equal hits or equal false positives. Both require no more total weed false positives, overall weed F1 within 0.2 percentage points, eligible small-weed recall (30–159 px plus aspect ratio, width and border restrictions) within one point and unchanged crop totals/hits. Tier 1 keeps the safeguards. If none qualify use tier 0. Maximize tiny F1.25 in the highest tier. Break ties with fewer tiny false positives, then more tiny hits, then grid order.';
function rank(result,baseline){
 const m=result.metrics,b=baseline;
 const guard=m.weed_fp<=b.weed_fp&&m.weed_f1>=b.weed_f1-.002&&m.small_recall>=b.small_recall-.01&&m.crop_hit===b.crop_hit&&m.crop_pred===b.crop_pred;
 const tier=!guard?0:m.tiny_hit>b.tiny_hit&&m.tiny_fp<b.tiny_fp?3:m.tiny_hit>=b.tiny_hit&&m.tiny_fp<=b.tiny_fp?2:1;
 const beta2=1.25**2,p=m.tiny_precision,r=m.tiny_recall;
 const utility=(1+beta2)*p*r/(beta2*p+r)||0;
 return {...result,tier,utility};
}
function order(a,b){
 return b.tier-a.tier||b.utility-a.utility||a.metrics.tiny_fp-b.metrics.tiny_fp||b.metrics.tiny_hit-a.metrics.tiny_hit;
}
function brief(x){
 const {tiny_ref,tiny_hit,tiny_fp,tiny_f1,weed_fp,weed_f1}=x.metrics;
 console.log(x.key,x.tier,x.config,tiny_hit+'/'+tiny_ref,'tiny FP',tiny_fp,'tiny F1',tiny_f1.toFixed(4),'weed FP',weed_fp,'weed F1',weed_f1.toFixed(4));
}
function lock(){
 assert(!fs.existsSync('evidence/lock.json'),'Selection is already locked.');
 const baseline=summarize('old','val',old);
 const results={old:{key:'old',config:old,metrics:baseline}};brief(results.old);
 const files=['app/detail.js','app/browser.js','app/core.js','app/mix.js','app/overlap.js','probe.cjs','evaluation.cjs','score/index.cjs','verify/verifier.js','base/val.json'];
 for(const key of ['control',...candidates]){
    const gridfile='evidence/val/grid-'+key+'.json';
    const trials=read(gridfile);
    assert.deepEqual(trials.map(t=>t.config),grid(key));
    assert(trials.every(t=>t.metrics.frames===204));
    const selected=trials.map(t=>rank(t,baseline)).sort(order)[0];
    const full=summarize(key,'val',selected.config);assert.deepEqual(full,selected.metrics);
    results[key]={...selected,key};brief(results[key]);
    files.push(gridfile);
    if(key!=='control')files.push('trained/'+key+'.onnx','trained/'+key+'.pt');
 }
 const winner=candidates.map(k=>results[k]).sort(order)[0].key;
 // Optional review presets use the same winner and threshold grid. Never consult test scores.
 const defaults=results[winner],ref=defaults.metrics;
 const alternatives=read('evidence/val/grid-'+winner+'.json').filter(t=>t.metrics.small_recall>=baseline.small_recall-.01);
 const profiles={standard:defaults};
 const strict=alternatives.filter(t=>t.metrics.tiny_hit>=.90*ref.tiny_hit && t.metrics.tiny_fp<ref.tiny_fp &&
        t.metrics.tiny_precision>ref.tiny_precision && t.metrics.weed_fp<ref.weed_fp)
    .sort((a,b)=>b.metrics.tiny_precision-a.metrics.tiny_precision||b.metrics.tiny_hit-a.metrics.tiny_hit)[0];
 const wide=alternatives.filter(t=>t.metrics.tiny_hit>ref.tiny_hit&&t.metrics.tiny_fp<=1.15*Math.max(baseline.tiny_fp,ref.tiny_fp) &&
        t.metrics.weed_fp<=1.12*Math.max(baseline.weed_fp,ref.weed_fp))
    .sort((a,b)=>b.metrics.tiny_hit-a.metrics.tiny_hit||a.metrics.tiny_fp-b.metrics.tiny_fp)[0];
 for(const [name,option]of Object.entries({strict,wide})){
    if(!option)continue;
    const full=summarize(winner,'val',option.config,false,name);assert.deepEqual(full,option.metrics);
    profiles[name]=option;
 }
 const decision={policy,results,winner,profiles,createdUTC:new Date().toISOString(),hashes:Object.fromEntries(files.map(f=>[f,hash(f)]))};
 store('evidence/lock.json',decision);
 fs.writeFileSync('evidence/lock.sha256',hash('evidence/lock.json')+'\n');
 console.log('Validation choice',winner);
}
function test(){
 const file='evidence/lock.json';
 assert.equal(hash(file),fs.readFileSync('evidence/lock.sha256','utf8').trim());
 const decision=read(file);
 for(const [f,digest]of Object.entries(decision.hashes))assert.equal(hash(f),digest,f);
 const results={};
 for(const [key,locked]of Object.entries(decision.results)){
    const metrics=summarize(key,'test',locked.config);
    assert.equal(metrics.frames,224);
    results[key]={key,config:locked.config,metrics};brief(results[key]);
 }
 const archived=require('./score/archive.cjs').rows('test');
 const exactRows=read('evidence/test/old-rows.json');
 assert.deepEqual(S.aggregate(archived),results.old.metrics);
 const byName=new Map(archived.map(r=>[r.name,r]));
 for(const r of exactRows)assert.deepEqual(r,byName.get(r.name));
 const crops=read('evidence/test/old-boxes.json').map(f=>f.items.filter(c=>!c.weed).map(c=>c.box));
 for(const k of candidates)assert.deepEqual(read('evidence/test/'+k+'-boxes.json').map(f=>f.items.filter(c=>!c.weed).map(c=>c.box)),crops);
 const profiles={standard:results[decision.winner]};
 for(const [label,p]of Object.entries(decision.profiles)){
   if(label==='standard')continue;
   const metrics=summarize(decision.winner,'test',p.config,false,label);
   profiles[label]={key:decision.winner,config:p.config,metrics};
 }
 store('evidence/test/summary.json',{winner:decision.winner,lock:hash(file),results,profiles});
}
if(require.main===module){
 process.chdir(__dirname);
 const [mode,...keys]=process.argv.slice(2);
 if(mode==='tune')for(const key of keys)tune(key);
 else if(mode==='smoke')for(const key of keys){const a=tune(key,true);console.log(a[0].metrics.frames,a[0].metrics.tiny_hit)}
 else if(mode==='lock')lock();
 else if(mode==='test')test();
 else throw Error('Use tune control A B C D E, lock or test');
}
module.exports={summarize,source,tune,rank,grid,exact,old,order};
