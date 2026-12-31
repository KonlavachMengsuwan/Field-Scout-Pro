/* Paired ownership study. Usage from repository root
  node seven/association/compare.cjs val|leaves|test run/field run/parents
  Run in that order. Testing reads both validation selections.
*/
'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {array,score,summarize}=require('../evaluate.cjs');
const {create}=require('../net.js'),{link}=require('../decode.js');
const {predict,group,settings}=require('./infer.js');
const read=f=>fs.readFileSync(f);
const load=f=>JSON.parse(read(f).toString('utf8').replace(/^\uFEFF/,''));
const round=x=>Math.round(x*1e7)/1e7;

function landmarks(file,raw,width,height,regions){
  const used=new Set();
  for(const p of regions){
    assert.equal(p.file,file);
    assert([1,2].includes(p.class)&&p.id>0&&p.id<255&&p.points.length>=2);
    assert(!used.has(p.id));used.add(p.id);
    for(const [x,y] of p.points){
      assert(Number.isInteger(x)&&Number.isInteger(y)&&x>=1&&y>=1&&x<width-1&&y<height-1);
      const mark=x+','+y;
      assert(!used.has(mark));used.add(mark);
      for(const u of [-1,0,1])for(const v of [-1,0,1]){
        const i=((y+u)*width+x+v)*5;
        assert.equal(raw[i+4],p.id);assert.equal(raw[i+3],p.class);
      }
    }
  }
}

function inspect(file,raw,w,h,regions,plants,leaves){
  const {row,parents}=score(file,raw,plants,w,h);
  const hits=new Uint16Array(256),gtCount=new Uint32Array(256);
  const max=new Int32Array(256),min=new Int32Array(256).fill(w),first=new Int32Array(256).fill(h),last=new Int32Array(256);
  const cl=new Uint8Array(256),area=new Uint32Array(leaves.list.length+1);
  for(const [g,p] of parents)hits[g]=p;
  const dense={vegetation:0,assigned:0,correct:0,tinyWeeds:0,tinyMatched:0};
  for(let i=0;i<w*h;i++){
    const g=raw[i*5+4],p=plants.ids[i],l=leaves.ids[i];
    if(l)area[l]++;
    if(g===255)continue;
    if(g){
      dense.vegetation++;
      gtCount[g]++;cl[g]=raw[i*5+3];
      const x=i%w,y=i/w|0;
      if(x<min[g])min[g]=x;if(x>max[g])max[g]=x;
      if(y<first[g])first[g]=y;last[g]=y;
    }
    if(l){
      if(!p||leaves.list[l-1].parent!==p||leaves.list[l-1].cls!==plants.list[p-1].cls)throw Error('Invalid hierarchy');
      dense.assigned++;
      if(g&&p===hits[g])dense.correct++;
    }
  }
  for(const leaf of leaves.list)assert.equal(leaf.area,area[leaf.id]);
  for(let i=1;i<255;i++)if(gtCount[i]&&cl[i]===2&&Math.max(max[i]-min[i],last[i]-first[i])+1<30){
    dense.tinyWeeds++;if(hits[i])dense.tinyMatched++;
  }
  const points=regions.map(r=>{
    const ids=r.points.map(([x,y])=>leaves.ids[y*w+x]);
    const good=ids.map(l=>Number(l>0&&leaves.list[l-1].parent===hits[r.id]));
    let pairs=0,distinct=0,success=0;
    for(let i=0;i<ids.length;i++)for(let j=0;j<i;j++){
      pairs++;
      if(ids[i]&&ids[j]&&ids[i]!==ids[j]){distinct++;if(good[i]&&good[j])success++;}
    }
    const covered=ids.filter(Boolean).length;
    return {set:r.set,cls:r.class,id:r.id,points:ids.length,covered,
      noMatch:hits[r.id]?0:covered,correct:good.reduce((a,b)=>a+b,0),pairs,distinct,success,good};
  });
  return {row,dense,points};
}
const sum=(list,k)=>list.reduce((v,r)=>v+r[k],0);
function totals(list,fields){
  return Object.fromEntries(fields.map(k=>[k,sum(list,k)]));
}
function points(list){
  return {plants:list.length,...totals(list,['points','covered','noMatch','correct','pairs','distinct','success'])};
}
const ratios=r=>[r.correct/r.points,r.success/r.pairs];
function summary(rows,split){
  const stats=summarize(rows.map(r=>r.row),['background','maize','weed']);
  const marks=rows.flatMap(r=>r.points);
  const main=marks.filter(p=>p.set!=='original');
  const dense=totals(rows.map(r=>r.dense),['vegetation','assigned','correct','tinyWeeds','tinyMatched']);
  const all=points(main),[pointRate,pairRate]=ratios(all);
  const overlap=2*dense.correct/(dense.vegetation+dense.assigned);
  const f1=stats.mask.all.f1;
  return {all,maize:points(main.filter(p=>p.cls===1)),weed:points(main.filter(p=>p.cls===2)),
    ...(split==='test'?{original:points(marks.filter(p=>p.set==='original'))}:{}),
    dense,overlap,pointRate,pairRate,mask:f1,box:stats.box.all.f1,maskPQ:stats.mask.all.pq,
    maizeMask:stats.mask.maize.f1,weedMask:stats.mask.weed.f1,
    tinyRecall:dense.tinyMatched/dense.tinyWeeds,mae:stats.mask.all.mae,iou:stats.semantic.iou,
    objective:.35*pointRate+.25*pairRate+.20*overlap+.20*f1};
}
const base='field/1/original';
const limit=(v,b)=>v.mask>=b.mask-.01&&v.tinyRecall>=b.tinyRecall-.02;
function select(scores){
  return Object.keys(scores).filter(k=>limit(scores[k],scores[base]))
   .sort((a,b)=>scores[b].objective-scores[a].objective||Number(a.split('/')[1])-Number(b.split('/')[1]))[0];
}

async function evaluate(split,dataDir,runDir,which=['field','A','B','C'],cache){
  assert(['val','test','leaves'].includes(split));
  const partition=split==='leaves'?'val':split;
  const readFile=f=>read(path.join(__dirname,'..',f));
  const {data,photos,width:w,height:h}=array(read(path.join(dataDir,partition+'.npy')));
  const keys=load(path.join(dataDir,'keys.json'))[partition];
  assert.equal(photos,keys.length);
  const chips=split==='test'?['early','late','original']:['validation'];
  const labels=chips.flatMap(set=>load(path.join(__dirname,set==='original'?'../landmarks.json':set+'.json')).plants.map(p=>({...p,set})));
  assert(labels.length&&labels.every(p=>keys.includes(p.file)));
  const variants={};
  const leafStage=split==='leaves';

  if(split==='val'){
    for(const name of which)for(const passes of [1,2,4])for(const key of Object.keys(settings)){
      variants[[name,passes,key].join('/')]=[];
    }
  }else{
    const chosen=load(path.join(runDir,'val.json')).selected;
    const [,passes,method]=chosen.split('/');
    if(leafStage)which=[...new Set(['field',chosen.split('/')[0]])];
    if(leafStage){
      for(const id of [base,chosen]){variants[id]=[];variants[id+'/D']=[];}
    }else{
    for(const name of which){
      variants[name+'/1/original']=[];
      variants[name+'/'+passes+'/'+method]=[];
    }
    const winner=chosen.split('/')[0];
    variants[winner+'/'+passes+'/original']=[];
    variants[winner+'/1/'+method]=[];
    variants[base+'/D']=[];
    variants[chosen+'/D']=[];
    }
  }
  const nets={};
  if(!cache){
    const wasm=readFile('engine.wasm');
    for(const name of ['blade',...which]){
      const packed=['field','blade'].includes(name)?readFile(name+'.f16'):read(path.join(runDir,name,'parent.f16'));
      nets[name]=await create(wasm,packed,7);
    }
    if(split!=='val')nets.D=await create(wasm,read(path.join(runDir,'D','leaves.f16')),7);
  }
  const n=w*h,rgb=new Uint8Array(n*3);
  for(let j=0;j<photos;j++){
    const file=keys[j],raw=data.subarray(j*5*n,(j+1)*5*n);
    const regions=labels.filter(p=>p.file===file);
    landmarks(file,raw,w,h,regions);
    for(let i=0;i<n;i++)for(let a=0;a<3;a++)rgb[3*i+a]=raw[5*i+a];
    const blade=cache?cache('blade',j,1):nets.blade.run(rgb,w,h);
    const adapted=split==='val'?null:cache?cache('D',j,1):nets.D.run(rgb,w,h);
    for(const name of which){
      const ids=Object.keys(variants).filter(id=>id.startsWith(name+'/'));
      const maxPass=Math.max(...ids.map(id=>+id.split('/')[1]));
      const arrays={};
      if(!cache)predict(nets[name],rgb,w,h,maxPass,(count,m)=>{arrays[count]=m;});
      for(const pass of [1,2,4]){
        const subset=ids.filter(id=>+id.split('/')[1]===pass);
        if(!subset.length)continue;
        const maps=cache?cache(name,j,pass):arrays[pass];
        for(const id of subset){
          const plants=group(maps,w,h,id.split('/')[2]);
          const leaves=link(plants,id.endsWith('/D')?adapted:blade,w,h);
          variants[id].push(inspect(file,raw,w,h,regions,plants,leaves));
        }
      }
    }
    if(j%5===0)console.log(split,j+1,photos);
  }
  const scores=Object.fromEntries(Object.entries(variants).map(([id,rows])=>[id,summary(rows,split)]));
  let selected=split==='val'?(scores[base]?select(scores):null):
    load(path.join(runDir,leafStage?'val.json':'leaves.json')).selected;
  if(leafStage){
    const old=scores[selected],d=scores[selected+'/D'];
    if(d.objective>old.objective&&d.pointRate>=old.pointRate&&d.pairRate>=old.pairRate)selected+='/D';
  }
  const report={split,photos,selected,scores};
  if(split==='test')report.rows=variants;
  fs.writeFileSync(path.join(runDir,split+'.json'),JSON.stringify(report,(k,v)=>typeof v==='number'?round(v):v,split==='test'?0:2)+'\n');
  console.log('Selected on validation',selected);
  return report;
}
module.exports={evaluate,inspect,landmarks,summary,select};
if(require.main===module)evaluate(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
