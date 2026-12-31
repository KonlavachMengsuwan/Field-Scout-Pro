/* Select a proposal correction rule using validation data only. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),v8=require('node:v8');
const {panel,keys,data,maps}=require('../detail/bench.cjs');
const {group}=require('../association/infer.js'),{inspect,summary}=require('../association/compare.cjs');
const {score}=require('../evaluate.cjs'),{repair}=require('./infer.js');
const [split,,out]=process.argv.slice(2);
const w=600,h=600,n=w*h;
const read=p=>fs.readFileSync(path.join(out,p));
const write=(k,p)=>fs.writeFileSync(path.join(out,k+'.json'),JSON.stringify(p,(key,x)=>
  typeof x==='number'?Number(x.toFixed(7)):x,2)+'\n');
const old=(split==='val'?['validation']:['early','late']).flatMap(set=>
  require('../association/'+set+'.json').plants.map(p=>({...p,set})));
function inputs(j,passes=1){
  const file=keys[j],raw=data.subarray(j*5*n,(j+1)*5*n);
  const rgb=new Uint8Array(3*n);
  for(let i=0;i<n;i++)for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
  const base=group(maps(j,'plants',4),w,h,'broadJoin');
  const offers=v8.deserialize(read('maps/'+split+'/repair-'+j+'-'+passes+'.v8'));
  const refs=panel.filter(p=>p.file===file);
  return {file,raw,base,offers,rgb,refs,marks:old.filter(p=>p.file===file)};
}
function evaluate(){
  if(split!=='val')throw Error('Use val for mask selection');
  const configs=[{min:0}];
  for(const min of [90,240])for(const cut of [.38,.55,.72])for(const keep of [.06,.26])configs.push({min,cut,keep});
  const runs=configs.map(config=>({config,measures:[],stats:[]}));
  for(let j=0;j<keys.length;j++){
    const {file,raw,base,offers,refs,marks}=inputs(j);
    const gtArea=new Uint32Array(256);
    for(let i=0;i<n;i++)gtArea[raw[5*i+4]]++;
    for(const run of runs){
      const field=repair(base,offers,w,h,run.config);
      const {parents}=score(file,raw,field,w,h);
      const hits=new Uint32Array(256),ids=new Uint16Array(256);
      for(const [a,b] of parents)ids[a]=b;
      for(let i=0;i<n;i++)if(field.ids[i]===ids[raw[5*i+4]])hits[raw[5*i+4]]++;
      for(const r of refs){
        const id=ids[r.id],hit=hits[r.id];
        const iou=id?hit/(field.list[id-1].area+gtArea[r.id]-hit):0;
        for(const leaf of r.leaves)run.measures.push({overlap:leaf.overlap,iou});
      }
      run.stats.push(inspect(file,raw,w,h,marks,field,{ids:new Uint16Array(n),list:[]}));
    }
  }
  const scores=runs.map(({config,measures,stats})=>{
    const avg=a=>a.reduce((s,p)=>s+p.iou,0)/a.length;
    const crossing=measures.filter(p=>p.overlap);
    const {tinyRecall,mask,maskPQ}=summary(stats,split);
    const all=avg(measures),overlap=avg(crossing);
    return {config,all,overlap,eligible:crossing.filter(p=>p.iou>0).length,
      mask,maskPQ,tinyRecall,objective:.45*overlap+.25*all+.2*maskPQ+.1*tinyRecall};
  });
  const a=scores[0];
  const rank=scores.slice(1).filter(s=>s.tinyRecall>=a.tinyRecall-.01&&s.mask>=a.mask-.01);
  rank.sort((x,y)=>y.objective-x.objective);
  const chosen=rank[0]?.config||a.config;
  write('masks',{chosen,scores});
  console.table(scores.map(s=>({cfg:JSON.stringify(s.config),overlap:s.overlap.toFixed(3),
    eligible:s.eligible,all:s.all.toFixed(3),mask:s.mask.toFixed(3),tiny:s.tinyRecall.toFixed(3),score:s.objective.toFixed(4)})));
  console.log('Candidate',chosen);
}
module.exports={inputs,write,read};
if(require.main===module)evaluate();
