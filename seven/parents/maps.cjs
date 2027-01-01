/* Cache raw four-orientation networks as float32 for experiments. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {array}=require('../evaluate.cjs'),{create}=require('../net.js'),parent=require('../association/infer.js');
async function compute(split,field,out,names){
  assert(['val','test'].includes(split));
  if(split==='test')assert(fs.existsSync(path.join(out,'selection.json')),'Select on validation first');
  const folder=path.join(out,'maps',split);
  fs.mkdirSync(folder,{recursive:true});
  const {photos,width:w,height:h,data}=array(fs.readFileSync(path.join(field,split+'.npy')));
  const wasm=fs.readFileSync(path.join(__dirname,'../engine.wasm'));
  const n=w*h,rgb=new Uint8Array(3*n);
  for(const name of names){
    assert(['context','contact'].includes(name));
    const net=await create(wasm,fs.readFileSync(path.join(out,name,'parent.f16')),7);
    for(let j=0;j<photos;j++){
      const raw=data.subarray(5*j*n,5*(j+1)*n);
      for(let i=0;i<n;i++)for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
      const m=parent.predict(net,rgb,w,h,4);
      fs.writeFileSync(path.join(folder,name+'-'+j+'.f32'),
        Buffer.concat(m.map(a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength))));
    }
    console.log(split,name,photos);
  }
}
const [split,field,out,...names]=process.argv.slice(2);
compute(split,field,out,names.length?names:['context','contact']).catch(err=>{console.error(err);process.exitCode=1;});
