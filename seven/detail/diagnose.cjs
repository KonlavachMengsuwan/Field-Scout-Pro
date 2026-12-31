/* Diagnostic only. Compare the same two decoders with annotated plant IDs.
   Reference labels are never supplied to the live application. */
'use strict';
const fs=require('node:fs'),path=require('node:path');
const {match,metrics,panel,keys,data,maps}=require('./bench.cjs');
const {create}=require('../net.js'),{link}=require('../decode.js');
const {group}=require('../association/infer.js'),{score}=require('../evaluate.cjs');
const {trace}=require('../stem/connect.js'),detail=require('./infer.js');
const [split,,out]=process.argv.slice(2);
const read=(...p)=>fs.readFileSync(path.join(...p));
const cfg=JSON.parse(read(out,'selection.json')).winner;
async function main(){
  const net=await create(read(__dirname,'../engine.wasm'),read(out,cfg.model,'leaf.f16'),7);
  const old=[],selected=[],available={all:0,small:0,overlap:0};
  const w=600,h=600,n=w*h;
  for(const [j,file] of keys.entries()){
    const refs=panel.filter(p=>p.file===file);
    if(!refs.length)continue;
    const raw=data.subarray(j*5*n,(j+1)*5*n);
    const rgb=new Uint8Array(3*n);
    const actual=group(maps(j,'plants',4),w,h,'broadJoin');
    const {parents}=score(file,raw,actual,w,h);
    const field={ids:new Uint16Array(n),list:refs.map((p,k)=>({
      id:k+1,cls:p.cls,box:[w,h,0,0],area:0}))};
    const remap=new Map(refs.map((p,k)=>[p.id,k+1]));
    for(let i=0;i<n;i++){
      for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
      const id=remap.get(raw[5*i+4]);
      if(!id)continue;
      field.ids[i]=id;
      const p=field.list[id-1],b=p.box,x=i%w,y=i/w|0;
      p.area++;
      b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);
      b[2]=Math.max(b[2],x+1);b[3]=Math.max(b[3],y+1);
    }
    const a=link(field,maps(j,'leaves',1),w,h);
    const b=detail.decode(field,detail.predict(net,rgb,w,h,field,cfg.passes),w,h,cfg);
    const stem=maps(j,'B',4);
    trace(field,a,w,stem,'peak');trace(field,b,w,stem,'peak');
    for(const [i,p] of refs.entries()){
      old.push(match(p,i+1,field,a));selected.push(match(p,i+1,field,b));
      if(parents.has(p.id)){
        available.all+=p.leaves.length;
        available.overlap+=p.leaves.filter(l=>l.overlap).length;
        if(p.cls===2)available.small+=p.leaves.filter(l=>l.area<150).length;
      }
    }
  }
  const result={split,available,referencePlantMasks:{previous:metrics(old),selected:metrics(selected)}};
  fs.writeFileSync(path.join(out,split+'-diagnosis.json'),JSON.stringify(result,null,2)+'\n');
  console.log(split,available,result.referencePlantMasks.previous.overlap,result.referencePlantMasks.selected.overlap);
}
main().catch(e=>{console.error(e);process.exitCode=1;});
