/* Offline verification from the repository root:
   node seven/overlap/check.cjs
   Use --self-test for synthetic geometry and bootstrap checks only. */
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const {smooth,separate}=require('./infer.js');
const read=f=>fs.readFileSync(path.resolve(__dirname,f));
const json=f=>JSON.parse(read(f).toString('utf8').replace(/^\uFEFF/,''));
function near(a,b,tol=1e-10){
  if(a===null||b===null)assert.equal(a,b);
  else assert(Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<tol,a+' != '+b);
}
function geometry(){
  const index=new Int32Array(10);
  const pts=[[0,0,0,0,0,1,0],[1,1,0,13,0,1,0]];
  const saved=structuredClone(pts);
  const run=a=>smooth(a,5,2,index);
  const shifted=run(pts);
  // Two votes 14 pixels apart. Each neighbor receives weight 1/2.
  near(shifted[0][3],14/3);near(shifted[1][3],13-14/3);
  assert.deepEqual(run(pts.slice().reverse()).reverse(),shifted);
  assert.deepEqual(pts,saved);assert(!index.some(Boolean));
  const vertical=[[1,1,0,0,0,1,0],[6,1,1,0,13,.5,0]];
  near(run(vertical)[0][4],14/5);
  vertical[1][6]=.5;near(run(vertical)[0][4],14/17);
  vertical[1][6]=1;assert.deepEqual(run(vertical),vertical);
  const border=[[4,4,0,2,1,1,0],[5,0,1,4,2,1,0]];
  assert.deepEqual(run(border),border); // no wrapping across rows
  assert.deepEqual(run([]),[]);assert(!index.some(Boolean));

  const w=12,h=4;
  const ids=Uint16Array.from({length:w*h},(_,i)=>i<24?1:2);
  const field={ids,list:[{id:1,cls:1,area:24},{id:2,cls:2,area:24}]};
  const features=field.list.map(({id})=>({
    id,peaks:[[10,10,.95],[40,10,.8]],
    points:Array.from({length:24},(_,j)=>{
      const x=5*(j%w),y=8+4*(j/w|0);
      return [(id-1)*24+j,x,y,(x<30?10:40)-x,10-y,j===0?.39:.4,x===25||x===30?1:0];
    })
  }));
  const original=structuredClone({field,features});
  const cfg={cut:.32,radius:8,shift:.94,refine:true,trim:.4,smooth:true};
  const result=separate(field,features,w,h,cfg);
  assert.deepEqual({field,features},original);
  assert.deepEqual(separate(field,features,w,h,{...cfg,smooth:false}),result);
  assert.deepEqual(result.list.map(l=>[l.parent,l.cls,l.area]),[[1,1,11],[1,1,12],[2,2,11],[2,2,12]]);
  for(let i=0;i<ids.length;i++){
    const expected=i%24===0?0:1+2*(ids[i]-1)+Number(i%w>=6);
    assert.equal(result.ids[i],expected);
  }
  const empty={ids:new Uint16Array(w*h),list:[]};
  assert.deepEqual(separate(empty,[],w,h,cfg),empty);
  assert.deepEqual(separate(field,features,w,h,{...cfg,trim:.9}),empty);
  assert.deepEqual(separate(field,features.map(p=>({...p,peaks:[]})),w,h,cfg),empty);
}

// Recreate the paired.py NumPy integer draw stream without Python.
// Initial state and increment: np.random.default_rng(8881).bit_generator.state['state'].
// PCG64 outputs two uint32 words, low first. Use bounded multiply-and-reject.
function draws(n,count){
  assert(Number.isInteger(n)&&n>0&&n<=256);
  const out=new Uint8Array(count*n);
  if(n===1)return out;
  let state=98196832055026705346965693094055438877n;
  const threshold=2**32%n;
  let i=0;
  while(i<out.length){
    state=BigInt.asUintN(128,state*47026247687942121848144207491837523525n+99079774038832714400245934003919757567n);
    const v=BigInt.asUintN(64,(state>>64n)^state),r=state>>122n;
    const word=BigInt.asUintN(64,(v>>r)|(v<<(64n-r)));
    for(const x of [Number(word&0xffffffffn),Number(word>>32n)]){
      const mult=x*n;
      if((mult>>>0)>=threshold)out[i++]=Math.floor(mult/2**32);
      if(i===out.length)break;
    }
  }
  return out;
}
function sources(){
  const data=json('source.json'),keys=new Set();
  assert.equal(data.source,'https://doi.org/10.7488/ds/2514');
  assert.equal(data.license,'CC BY 4.0');
  for(const [name,count,prefix] of [['november',143,'2017-11'],['june',78,'2017-06']]){
    const a=data.panels[name];
    assert.equal(a.frames,count);assert.equal(a.framesAndCounts.length,count);
    assert.match(a.sha256,/^[a-f0-9]{64}$/);
    let original=0,retained=0;
    for(const [k,x,y] of a.framesAndCounts){
      assert(!keys.has(k)&&k.startsWith(prefix));keys.add(k);
      assert(Number.isInteger(x)&&Number.isInteger(y)&&x>=2&&x<=20&&y>0&&y<=x);
      original+=x;retained+=y;
    }
    assert.equal(a.original,original);assert.equal(a.retained,retained);
  }
  assert.equal(keys.size,221);
}
function fits(){
  const hashes=json('SHA256SUMS.json'),distinct=new Set();
  for(const model of ['control','transfer','boundary','layered']){
    const file=model+'/leaf.f16',weights=read(file);
    assert.equal(weights.length,2*(387568+9*7));
    const hash=createHash('sha256').update(weights).digest('hex');
    assert.equal(hash,hashes[file],file);distinct.add(hash);
    const lines=read(model+'/loss.csv').toString('utf8').trim().split(/\r?\n/);
    assert.equal(lines.shift(),'epoch,steps,loss,foreground,centers,displacement,seams');
    assert.equal(lines.length,80);
    for(const [i,line] of lines.entries()){
      const [epoch,steps,loss,...parts]=line.split(',').map(Number);
      assert.equal(epoch,i+1);assert.equal(steps,15);assert.equal(parts.length,4);
      assert(parts.every(x=>Number.isFinite(x)&&x>=0));
      near(loss,parts.reduce((a,b)=>a+b,0),5e-7);
    }
  }
  assert.equal(distinct.size,4);
}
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
  near(c.f1,2*c.hits/(c.predicted+c.n),2e-7);
  near(c.pq,2*c.sumIoU/(c.predicted+c.n),2e-7);
}

const panels={pooled:['main','challenge','fresh'],previous:['main','challenge'],fresh:['fresh']};
const metrics={
  all:()=>true,
  small:(p,l)=>p.cls===2&&l.area<150,
  overlap:(_,l)=>l.overlap===true,
  maizeOverlap:(p,l)=>p.cls===1&&l.overlap===true,
  weedOverlap:(p,l)=>p.cls===2&&l.overlap===true,
  priorBoth:p=>!p.extra,
  completeF1:p=>p.complete,
  completePQ:p=>p.complete
};
function align(rows){
  const key=p=>JSON.stringify([p.file,p.id]);
  const index=a=>new Map(a.map(r=>[key(r),r]));
  const a=index(rows.baseline),b=index(rows.selected);
  assert(a.size>0&&a.size===rows.baseline.length&&a.size===b.size&&b.size===rows.selected.length);
  const pairs=[];
  const shape=p=>[p.panel,p.cls,p.extra,p.complete,p.parent,p.leaves.map(l=>[l.area,l.overlap])];
  for(const [k,p] of a){
    const q=b.get(k);
    assert(q&&panels.pooled.includes(p.panel));
    assert.deepEqual(shape(p),shape(q));
    pairs.push([p,q]);
  }
  return pairs;
}
function signs(values){
  const result={positive:0,negative:0,zero:0,missing:0};
  for(const v of values)result[!Number.isFinite(v)?'missing':v>1e-12?'positive':v< -1e-12?'negative':'zero']++;
  return result;
}
function percentile(sorted,q){
  if(!sorted.length)return null;
  const x=q*(sorted.length-1),k=Math.floor(x);
  return sorted[k]+(x-k)*(sorted[Math.ceil(x)]-sorted[k]);
}
const ratio=(x,n)=>n?x/n:null;
const change=([a,b,c,d])=>c&&d?b/d-a/c:NaN;
function interval(report,allPairs,names){
  const pairs=allPairs.filter(([p])=>names.includes(p.panel));
  if(!pairs.length){assert.equal(report,null);return;}
  const files=Array.from(new Set(pairs.map(([p])=>p.file))).sort(),n=files.length;
  assert.deepEqual(report.panels,names);
  assert.equal(report.photos,n);assert.equal(report.plants,pairs.length);
  const stream=draws(n,10000);
  for(const [metric,include] of Object.entries(metrics)){
    const expected=report.metrics[metric];
    const byPhoto=files.map(()=>[0,0,0,0]); // old and new numerator, then denominators
    let both=0,neither=0,gained=0,lost=0,references=0,plants=0;
    for(const [p,q] of pairs){
      const tally=byPhoto[files.indexOf(p.file)];
      const target=metric==='priorBoth'?'both':'match';
      const complete=metric.startsWith('complete');
      let included=false;
      for(const [i,l] of p.leaves.entries()){
        if(!include(p,l))continue;
        included=true;references++;
        const r=q.leaves[i],a=!!l[target],b=!!r[target];
        if(a&&b)both++;else if(a)lost++;else if(b)gained++;else neither++;
        tally[0]+=metric==='completePQ'?2*l.iou:(complete?2:1)*a;
        tally[1]+=metric==='completePQ'?2*r.iou:(complete?2:1)*b;
        tally[2]++;tally[3]++;
      }
      if(included){
        plants++;
        if(complete){tally[2]+=p.predicted;tally[3]+=q.predicted;}
      }
    }
    const deltas=byPhoto.map(change),photos=deltas.filter(Number.isFinite).length;
    for(const [k,v] of Object.entries({both,neither,gained,lost,references,plants,photos}))
      assert.equal(expected[k],v,metric+' '+k);
    const total=[0,1,2,3].map(k=>sum(byPhoto,r=>r[k]));
    assert.deepEqual(total.slice(2),expected.denominator);
    for(const k of [0,1]){
      near(total[k],expected.numerator[k]);
      near(ratio(total[k],total[k+2]),expected[k?'selected':'baseline']);
    }
    near(photos?change(total):null,expected.difference);
    assert.deepEqual(signs(deltas),expected.photoSigns);
    const boot=[];
    for(let i=0;i<stream.length;i+=n){
      const acc=[0,0,0,0];
      for(let j=0;j<n;j++){
        const tally=byPhoto[stream[i+j]];
        for(let k=0;k<4;k++)acc[k]+=tally[k];
      }
      boot.push(change(acc));
    }
    assert.deepEqual(signs(boot),expected.bootstrapSigns);
    const valid=boot.filter(Number.isFinite).sort((a,b)=>a-b);
    assert.equal(valid.length,expected.valid);
    near(percentile(valid,.025),expected.low);
    near(percentile(valid,.975),expected.high);
  }
}
function reports(){
  const {rows,scores}=json('results.json'),ci=json('intervals.json');
  const pairs=align(rows);
  for(const k of ['baseline','selected']){
    const s=scores[k];
    for(const name of ['all','previous','main','challenge','fresh']){
      const data=rows[k].filter(r=>name==='all'||(name==='previous'?r.panel!=='fresh':r.panel===name));
      verifyRows(data,s[name]);
      const crossed=data.flatMap(p=>p.leaves.filter(l=>l.overlap).map(l=>({...l,cls:p.cls,parent:p.parent})));
      assert.equal(s[name].eligible,crossed.filter(l=>l.parent).length);
      for(const [cls,field] of [[1,'maizeCrossings'],[2,'weedCrossings']]){
        const a=crossed.filter(l=>l.cls===cls);
        assert.deepEqual(s[name][field],{n:a.length,hits:a.filter(l=>l.match).length});
      }
    }
  }
  assert.equal(ci.seed,8881);assert.equal(ci.repetitions,10000);assert.equal(ci.primary,'pooled');
  for(const [name,sets] of Object.entries(panels))interval(ci[name],pairs,sets);
}
// One photo gives the same contrast in every replicate. Two different plants
// supply both maize and weed cases. Only the maize plant has a complete count.
function syntheticReport(){
  const plant=(id,hit)=>({
    id,file:'tile',panel:'main',cls:id,parent:id,extra:id===2,complete:id===1,predicted:hit?1:0,
    leaves:[{overlap:true,match:hit?id:0,area:90,iou:hit?.75:0,both:hit}]
  });
  const pairs=align({baseline:[plant(1,false),plant(2,true)],selected:[plant(2,false),plant(1,true)]});
  const tab={};
  for(const name of Object.keys(metrics)){
    const bothClasses=name==='all'||name==='overlap',weed=name==='small'||name==='weedOverlap';
    const complete=name.startsWith('complete'),gain=weed?0:1,loss=weed||bothClasses?1:0;
    const n=gain+loss,num=complete?(name==='completePQ'?1.5:2):gain,den=complete?2:n;
    const difference=num/den-loss/n;
    tab[name]={photos:1,plants:n,references:n,both:0,neither:0,gained:gain,lost:loss,
      numerator:[loss,num],denominator:[n,den],baseline:loss/n,selected:num/den,
      difference,low:difference,high:difference,valid:10000,photoSigns:signs([difference]),
      bootstrapSigns:signs(Array(10000).fill(difference))};
  }
  interval({panels:['main'],photos:1,plants:2,metrics:tab},pairs,['main']);
}
assert(process.argv.length===2||process.argv.length===3&&process.argv[2]==='--self-test');
geometry();
syntheticReport();
assert.deepEqual([...draws(17,1).slice(0,12)],[11,11,8,5,10,4,11,0,2,16,15,10]);
assert.deepEqual(signs([NaN,-.3,1e-14,.2]),{positive:1,negative:1,zero:1,missing:1});
near(percentile([0,2,3],.975),2.95);
console.log('Verified smoothing, protected seams, trim and ownership, and synthetic bootstrap checks.');
if(process.argv.length===2){
  sources();fits();reports();
  console.log('Verified frame counts, all four logs and weight hashes, leaf scores and paired photo intervals.');
}
