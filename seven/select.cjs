// Compare a fixed list of postprocessing settings on validation images only.
'use strict';
const fs=require('node:fs'),path=require('node:path');
const {array,score,summarize}=require('./evaluate.cjs');
const {create}=require('./net.js');
const {decode}=require('./decode.js');
async function select(kind,dataDir,modelDir,file) {
 const read=(root,name)=>fs.readFileSync(path.join(root,name));
 const {photos,height:h,width:w,data}=array(read(dataDir,'val.npy'));
 const classes=kind==='field'?['background','maize','weed']:['background','soy','cotton'];
 const net=await create(read(__dirname,'engine.wasm'),read(modelDir,kind+'.f16'),7);
 const cfgs=[];
 const base=kind==='field'?{prob:.49,min:8,center:.50,radius:7,shift:.84,factor:.24}:
                          {prob:.45,min:28,center:.49,radius:10,shift:.90,factor:.24};
 for(const prob of [base.prob,.55,.64]){
  for(const opt of [{},{min:kind==='field'?14:60},{center:.37,radius:kind==='field'?5:8},
    {center:.68,radius:kind==='field'?10:15},{center:.41,shift:1.04,factor:.07},{center:.56,shift:1.08,factor:.08}]){
   cfgs.push({config:{...base,prob,...opt},rows:[]});
  }
 }
 const rgb=new Uint8Array(w*h*3);
 for(let j=0;j<photos;j++){
  const raw=data.subarray(j*w*h*5,(j+1)*w*h*5);
  for(let i=0;i<w*h;i++)for(let c=0;c<3;c++)rgb[i*3+c]=raw[i*5+c];
  const maps=net.run(rgb,w,h);
  for(const trial of cfgs)trial.rows.push(score(String(j),raw,decode(maps,w,h,kind,trial.config),w,h).row);
 }
 const trials=cfgs.map(({config,rows})=>{
  const r=summarize(rows,classes);
  const a=r.box.all.f1,b=r.mask.all.f1,c=r.semantic.foreground_miou;
  return {config,box_f1:a,mask_f1:b,foreground_miou:c,objective:(a+b+c)/3};
 });
 const best=trials.reduce((a,b)=>a.objective>=b.objective?a:b);
 console.log(kind,photos,best);
 fs.writeFileSync(file,JSON.stringify({kind,split:'val',photos,best,trials},null,2)+'\n');
}
select(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
