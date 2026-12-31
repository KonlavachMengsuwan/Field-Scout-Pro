/* Separate changes in leaf coverage from changes in assignment on the
   same, jointly covered points. Requires the released models and test.npy.
   node seven/association/coverage.cjs run/field run/parents/coverage.json */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {array,score}=require('../evaluate.cjs');
const {create}=require('../net.js'),{link}=require('../decode.js');
const {predict,group}=require('./infer.js');
const read=f=>fs.readFileSync(path.resolve(__dirname,f));
const settings=require('./leaves.json').selected;
const [model,passes,rule,extra]=settings.split('/');
const points=[...require('./early.json').plants,...require('./late.json').plants];
const empty=()=>({points:0,both:0,correctBefore:0,correctAfter:0,improved:0,lost:0,
                  newlyCovered:0,newCorrect:0,noLongerCovered:0,oldCorrect:0,neither:0});
async function main(dir,output){
  const files=JSON.parse(fs.readFileSync(path.join(dir,'keys.json'))).test;
  const {data,width:w,height:h}=array(fs.readFileSync(path.join(dir,'test.npy')));
  const wasm=read('../engine.wasm');
  const nets=await Promise.all(['../field.f16','../blade.f16',model+'/parent.f16',
    extra?'D/leaves.f16':'../blade.f16'].map(name=>create(wasm,read(name),7)));
  const n=w*h,rgb=new Uint8Array(3*n);
  const overall=empty(),records=[];
  for(const [j,file] of files.entries()){
    const regions=points.filter(p=>p.file===file);
    if(!regions.length)continue;
    const raw=data.subarray(5*j*n,5*(j+1)*n);
    for(let i=0;i<n;i++)for(let a=0;a<3;a++)rgb[3*i+a]=raw[5*i+a];
    const predictions=[0,1].map(k=>{
      const plants=group(predict(nets[2*k],rgb,w,h,k?Number(passes):1),w,h,k?rule:'original');
      const leaves=link(plants,nets[2*k+1].run(rgb,w,h),w,h);
      const {parents}=score(file,raw,plants,w,h);
      return (p,i)=>{
        const id=leaves.ids[i];
        return !id?0:leaves.list[id-1].parent===parents.get(p.id)?2:1;
      };
    });
    const row=empty();
    for(const p of regions)for(const [x,y] of p.points){
      const i=w*y+x;
      assert.equal(raw[i*5+4],p.id);
      const [a,b]=predictions.map(fn=>fn(p,i));
      row.points++;
      if(a&&b){
        row.both++;
        if(a===2)row.correctBefore++;if(b===2)row.correctAfter++;
        if(a<b)row.improved++;if(a>b)row.lost++;
      }else if(b){row.newlyCovered++;if(b===2)row.newCorrect++;}
      else if(a){row.noLongerCovered++;if(a===2)row.oldCorrect++;}
      else row.neither++;
    }
    for(const key of Object.keys(row))overall[key]+=row[key];
    records.push({file,...row});
  }
  assert.equal(overall.points,277);
  assert.equal(overall.points,overall.both+overall.newlyCovered+overall.noLongerCovered+overall.neither);
  console.log(overall);
  fs.writeFileSync(output,JSON.stringify({settings,overall,records},null,2)+'\n');
}
main(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
