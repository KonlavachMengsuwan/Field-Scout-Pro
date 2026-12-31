/* Cache unmodified f32 outputs for repeated evaluation. Files are local only. */
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {array}=require('../evaluate.cjs'),{create}=require('../net.js');
const {predict}=require('./predict.js'),parent=require('../association/infer.js');
async function compute(split,field,out,names){
  assert(['val','test'].includes(split));
  if(split==='test')assert(fs.existsSync(path.join(out,'selection.json')),'Select on validation first');
  const folder=path.join(out,'maps',split);
  fs.mkdirSync(folder,{recursive:true});
  const read=f=>fs.readFileSync(path.join(__dirname,f));
  const {photos,width:w,height:h,data}=array(fs.readFileSync(path.join(field,split+'.npy')));
  const wasm=read('../engine.wasm');
  const n=w*h,rgb=new Uint8Array(3*n);
  for(const name of names){
    const net=await create(wasm,name==='plants'?read('../association/B/parent.f16'):
      name==='leaves'?read('../association/D/leaves.f16'):fs.readFileSync(path.join(out,name,'stem.f16')),7);
    for(let j=0;j<photos;j++){
      const raw=data.subarray(5*j*n,5*(j+1)*n);
      for(let i=0;i<n;i++)for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
      const save=(pass,m)=>fs.writeFileSync(path.join(folder,[name,j,pass].join('-')+'.f32'),
        Buffer.concat(m.map(a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength))));
      if(name==='plants')save(4,parent.predict(net,rgb,w,h,4));
      else if(name==='leaves')save(1,net.run(rgb,w,h));
      else predict(net,rgb,w,h,4,save);
    }
    console.log(split,name,photos);
  }
}
const [split,field,out,...names]=process.argv.slice(2);
compute(split,field,out,names.length?names:['plants','leaves','B','D']).catch(err=>{console.error(err);process.exitCode=1;});
