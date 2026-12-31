/* Validation-only parent-mask comparison.
   node seven/overlap/parents.cjs val run/field run/crowd
   Supply the Crowded leaves panel, plant maps and one-pass repair cache. */
'use strict';
const assert=require('node:assert/strict');
// Check the split before importing modules that open arrays on initialization.
assert(process.argv.length===5&&process.argv[2]==='val','Use val FIELD_DIR CROWD_DIR');
const {inputs,write}=require('../crowd/masks.cjs');
const {repair}=require('../crowd/infer.js');
const {keys,panel}=require('../detail/bench.cjs');
const {score,summarize}=require('../evaluate.cjs');
const prior=require('../crowd/selection.json').selected.mask;
const baseline={min:prior.min,keep:prior.keep,cut:prior.cut};
const method={
  split:'val',tiles:keys.length,parents:'B/4/broadJoin',repairPasses:1,
  grid:{min:[90,240],keep:[.06,.18],cut:[.60,.66,.72,.80,.88]},
  matching:'Same-class one-to-one plant masks at IoU >= 0.50. Reference ID 255 is excluded.',
  eligibility:'Count blades whose parent matched. Covered additionally requires at least 60% of the marked blade pixels on that matched parent. Crossing counts use overlap=true.',
  guardrails:'Relative to baseline, at most 0.005 absolute loss each in plant mask F1 and tiny weed recall, at least 32 crossing blades eligible, at least 99% of baseline all eligible.',
  ranking:'Among admissible settings maximize covered crossings, then the equal-weight mean of all parent IoU and plant mask PQ. Retain the baseline on ties. Other ties follow grid order.',
  allParentIoU:'Mean matched parent IoU over all marked blades, counting an unmatched parent as zero. Each blade carries equal weight.',
  plantMetrics:'Mask F1, mask PQ and tiny weed recall use all validation tiles. Tiny means a reference weed bounding box with longer side below 30 pixels.'
};
const w=600,h=600,n=w*h;
assert.equal(keys.length,26);
const runs=[];
for(const min of method.grid.min)for(const keep of method.grid.keep)for(const cut of method.grid.cut)
  runs.push({config:{min,keep,cut},rows:[],tinyMatched:0,eligible:0,covered:0,allEligible:0,
    allCovered:0,sumIoU:0,crossingIoU:0});
let tiny=0,total=0,crossings=0;
const start=performance.now();
for(let j=0;j<keys.length;j++){
  const {file,raw,base,offers,refs}=inputs(j,1);
  const areas=new Uint32Array(256),cls=new Uint8Array(256);
  const left=new Int32Array(256).fill(w),top=new Int32Array(256).fill(h);
  const right=new Int32Array(256),bottom=new Int32Array(256);
  // Reference locations for annotated parents avoid a second full-image
  // intersection pass per candidate. Record ignored pixels separately.
  const positions=new Map(refs.map(p=>[p.id,[]]));
  const ignored=[];
  for(let i=0;i<n;i++){
    const g=raw[i*5+4];
    if(!g)continue;
    if(g===255){ignored.push(i);continue;}
    areas[g]++;cls[g]=raw[i*5+3];
    const x=i%w,y=i/w|0;
    left[g]=Math.min(left[g],x);top[g]=Math.min(top[g],y);
    right[g]=Math.max(right[g],x);bottom[g]=y;
    positions.get(g)?.push(i);
  }
  const small=[];
  for(let g=1;g<255;g++)if(cls[g]===2&&Math.max(right[g]-left[g],bottom[g]-top[g])+1<30)small.push(g);
  tiny+=small.length;
  for(const p of refs)for(const l of p.leaves){
    assert(l.area>0&&l.area===l.pixels.length&&l.pixels.every(i=>raw[5*i+4]===p.id));
    total++;
    if(l.overlap===true)crossings++;
  }
  for(const run of runs){
    const field=repair(base,offers,w,h,run.config);
    const {row,parents}=score(file,raw,field,w,h);
    run.rows.push(row);
    for(const g of small)if(parents.has(g))run.tinyMatched++;
    for(const p of refs){
      const id=parents.get(p.id);
      if(!id)continue;
      const hits=a=>a.reduce((s,i)=>s+(field.ids[i]===id),0);
      const intersect=hits(positions.get(p.id));
      const union=areas[p.id]+field.list[id-1].area-hits(ignored)-intersect;
      const iou=intersect/union;
      assert(iou>=.5&&iou<=1);
      for(const l of p.leaves){
        const covered=5*hits(l.pixels)>=3*l.area;
        run.allEligible++;run.sumIoU+=iou;
        if(covered)run.allCovered++;
        if(l.overlap===true){
          run.eligible++;run.crossingIoU+=iou;
          if(covered)run.covered++;
        }
      }
    }
  }
}
assert.equal(total,panel.reduce((s,p)=>s+p.leaves.length,0));
assert(total&&crossings&&tiny);
const scores=runs.map(r=>{
  const masks=summarize(r.rows,['background','maize','weed']).mask.all;
  const allParentIoU=r.sumIoU/total;
  return {config:r.config,covered:r.covered,eligible:r.eligible,allEligible:r.allEligible,
    allCovered:r.allCovered,allParentIoU,crossingParentIoU:r.crossingIoU/crossings,
    mask:masks.f1,maskPQ:masks.pq,tinyMatched:r.tinyMatched,tinyRecall:r.tinyMatched/tiny,
    secondary:(allParentIoU+masks.pq)/2};
});
const previous=scores.find(s=>Object.keys(baseline).every(k=>s.config[k]===baseline[k]));
assert(previous&&previous.eligible===32,'Unexpected baseline. Check the validation panel and model caches.');
let best=previous;
for(const s of scores){
  s.admissible=s.mask>=previous.mask-.005&&s.tinyRecall>=previous.tinyRecall-.005&&
    s.eligible>=32&&100*s.allEligible>=99*previous.allEligible;
  if(s.admissible&&(s.covered>best.covered||(s.covered===best.covered&&s.secondary>best.secondary)))best=s;
}
write('parents',{method,baseline,chosen:best.config,totals:{crossings,all:total,tiny},scores});
console.log({previous,best,candidates:scores.length,admissible:scores.filter(s=>s.admissible).length,
  crossings,total,tiny,seconds:(performance.now()-start)/1000});
