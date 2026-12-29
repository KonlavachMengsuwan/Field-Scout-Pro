/* Evaluate candidates on the frozen validation sessions. The field tests are run separately. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const at=f=>path.join(__dirname,f);
const read=f=>JSON.parse(fs.readFileSync(at(f),'utf8').replace(/^\uFEFF/,''));
const labels=read('../cropid/classes.json'),ids=labels.map(r=>r.id);
global.Overlap=require('../overlap/overlap.js');
global.ScoutMix=require('../cropcount/mix.js');
const Rows=require('../multi/rows.js'),Detail=require('./detail.js');
const base=read('../multi/base.json'),rows=read('../multi/rows.json'),config=read('../multi/config.json'),more=read('base.json');
const val=new Set(),tiny=read('tiny.json'),runPotato=process.argv.includes('--potato'),potato=runPotato?read('potato.json'):{};
for(const f of ['../distance/frames.csv','../balanced/data/extra.csv','../overlap/supplement/val.csv','potatoes/newval.csv']){
 for(const line of fs.readFileSync(at(f),'utf8').trim().split(/\r?\n/).slice(1)){
  const [name,session,split]=line.split(',');
  if(split==='val')val.add(name);
 }
}
assert.equal(val.size,204);
assert.deepEqual(new Set(Object.keys(tiny)),val);
if(runPotato)assert.deepEqual(new Set(Object.keys(potato)),val);
const classes=new Set([31,48,62,65,68,69,74,75,81,84,86,32,29,33,37,49,30,44,66,87,89,91,61,79,34,41,52,35,36,78,38,39,71,72,88,42,45,70,47,51,54,58,60,80,83,96,22,63,85,56,57,64,77,50,59,67,76]);
const frames=[];
for(const s of read('../species/samples.json').samples){
 const name=path.basename(s.filepath);if(!val.has(name))continue;
 const old=base[name]||more[name];
 const w=s.metadata.width,h=s.metadata.height;
 assert.equal(old.width,w);assert.equal(old.height,h);
 const refs=[];
 for(const a of s.ground_truth.detections){
    const l=Number(a.label_id),id=l>=1&&l<=6?1:l>=7&&l<=12?7:l;
    if(!ids.includes(id)&&!classes.has(id))continue;
    const [x,y,b,d]=a.bounding_box.map((u,j)=>Math.round(u*(j%2?h:w)));
    const lo=Math.min(b,d),hi=Math.max(b,d);
    refs.push({id,weed:classes.has(id),box:[x,y,x+b,y+d],tiny:hi<30,small:lo>=20&&hi>=30&&hi<160&&hi<=lo*3&&Math.min(x,y,w-x-b,h-y-d)>=2});
 }
 const weeds=old.candidates.filter(c=>c.weed),crops=old.candidates.filter(c=>!c.weed);
 const current=rows[name]?weeds.concat(Rows.select(crops,rows[name].candidates,weeds,config,.4)):old.candidates;
 frames.push({name,weed:refs.filter(r=>r.weed),ref:refs.filter(r=>r.id===18),current,tiny:tiny[name].candidates.filter(c=>c.px>=17),potato:potato[name]?.candidates||[]});
}
function matches(ref,pred){
 const m=[],out=new Map(),used=new Set();
 for(const x of ref)for(const y of pred){
    const v=Overlap.iou(x.box,y.box);if(v>=.5)m.push({x,y,v});
 }
 for(const {x,y,v}of m.sort((a,b)=>b.v-a.v))if(!out.has(x)&&!used.has(y)){out.set(x,y);used.add(y)}
 return out;
}
function measure(cfg,pcfg){
 const t={wn:0,wh:0,wp:0,tn:0,th:0,tp:0,correctTiny:0,sn:0,sh:0,pn:0,ph:0,pp:0,miss:0,overlap:0,overlapHit:0};
 for(const f of frames){
    const plants=pcfg?Detail.potatoes(f.current,f.potato,pcfg,.4,labels):f.current;
    const pred=cfg?Detail.weeds(plants,f.tiny,cfg,.32):plants;
    const w=pred.filter(c=>c.weed),p=pred.filter(c=>!c.weed&&c.cropID?.top?.[0]?.id===18);
    const wm=matches(f.weed,w),pm=matches(f.ref,p);
    t.wn+=f.weed.length;t.wh+=wm.size;t.wp+=w.length;t.pn+=f.ref.length;t.ph+=pm.size;t.pp+=p.length;t.miss+=Math.abs(p.length-f.ref.length);
    t.tn+=f.weed.filter(u=>u.tiny).length;t.th+=[...wm.keys()].filter(u=>u.tiny).length;
    t.tp+=w.filter(u=>Detail.edge(u.box)<30).length;t.correctTiny+=[...wm.values()].filter(u=>Detail.edge(u.box)<30).length;
    t.sn+=f.weed.filter(u=>u.small).length;t.sh+=[...wm.keys()].filter(u=>u.small).length;
    const near=f.ref.filter(a=>f.ref.some(b=>a!==b&&Overlap.cover(a.box,b.box)>=.1));
    t.overlap+=near.length;t.overlapHit+=near.filter(a=>pm.has(a)).length;
 }
 return {...t,precision:t.wh/t.wp,tinyRecall:t.th/t.tn,tinyPrecision:t.correctTiny/t.tp,f1:2*t.wh/(t.wn+t.wp)};
}
const save=(name,data)=>fs.writeFileSync(at(name),JSON.stringify(data,null,2));
const table=(name,trials)=>{
 const keys=Object.keys(trials[0]);fs.writeFileSync(at(name),[keys,...trials.map(q=>keys.map(k=>q[k]))].map(r=>r.join(',')).join('\n')+'\n');
};
const before=measure();
console.log('Previous',before);
if(!runPotato){
 const trials=[];
 for(const cut of [.16,.2,.24,.28,.32,.36,.4,.45,.5,.55,.60,.65,.7,.75])for(const floor of [.32,.42,.52,.62,.72,.83])for(const blend of [0,.45,.8,1])for(const limit of [30,34,38])for(const minArea of [84,152,225]){
   const cfg={cut,floor,blend,limit,minArea};
   const m=measure(cfg);
   const score=.40*m.tinyRecall+.30*m.tinyPrecision+.30*m.f1
     -2.0*Math.max(0,before.precision-m.precision)
     -1.5*Math.max(0,before.tinyPrecision-m.tinyPrecision)
     -2*Math.max(0,before.sh-m.sh)/before.sn;
   trials.push({score,...cfg,...m});
 }
 trials.sort((a,b)=>b.score-a.score);
 const {cut,floor,blend,limit,minArea}=trials[0],cfg={cut,floor,blend,limit,minArea};
 console.log('Selected',trials[0]);
 save('tiny-config.json',cfg);save('weed-validation.json',{before,result:measure(cfg),chosen:cfg});
 table('weed-sweep.csv',trials);
}else{
 const cfg=read('tiny-config.json');
 for(const f of frames)if(f.ref.length||f.potato.some(q=>q.rawScore>.45)){
     console.log(f.name,f.ref.length,'potatoes',f.potato.map(q=>[q.box,q.rawScore.toFixed(2),q.confirm.toFixed(2),q.potatoID?.toFixed(2),q.cropProbability?.toFixed(2)]));
 }
 const trials=[];
 for(const group of [.19,.25,.31,.38,.45,.51])for(const single of [.50,.60,.70,.80,.89])for(const seed of [.25,.35,.45,.55])for(const raw of [.13,.20,.27])for(const geo of [0,.5,1]){
    const pcfg={group,single,seed,raw,geo};
    const m=measure(cfg,pcfg);
    const score=2*m.ph+1.5*m.overlapHit-2*(m.pp-m.ph)-.72*m.miss+.35*m.wh
       -.9*Math.abs(single-.70)-.6*Math.abs(group-.31)-.2*Math.abs(geo-.5)-.4*Math.abs(seed-.35)-.4*Math.abs(raw-.2);
    trials.push({score,...pcfg,...m});
 }
 trials.sort((a,b)=>b.score-a.score);
 const {group,single,seed,raw,geo}=trials[0],pcfg={group,single,seed,raw,geo};
 console.log('Selected',trials[0]);
 save('config.json',{tiny:cfg,potato:pcfg});save('validation.json',{before,result:measure(cfg,pcfg),chosen:{tiny:cfg,potato:pcfg}});
 table('potato-sweep.csv',trials);
}
