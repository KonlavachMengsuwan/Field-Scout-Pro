/* Cache automatic proposals for a validation or test run.
   No supplementary labels are inputs to this script. */
const path=require('node:path'),fs=require('node:fs'),v8=require('node:v8'),assert=require('node:assert/strict');
const {array}=require('../evaluate.cjs'),{create}=require('../net.js'),{group}=require('../association/infer.js');
const {candidates}=require('./infer.js');
async function cache(split,field,out,passes){
  assert(['val','test'].includes(split));
  if(split==='test')assert(fs.existsSync(path.join(out,'selection.json')));
  const {photos,width:w,height:h,data}=array(fs.readFileSync(path.join(field,split+'.npy')));
  const net=await create(fs.readFileSync(path.join(__dirname,'../engine.wasm')),fs.readFileSync(path.join(out,'repair/mask.f16')),7);
  const n=w*h,rgb=new Uint8Array(3*n),dir=path.join(out,'maps',split);
  for(let j=0;j<photos;j++){
    const raw=data.subarray(5*j*n,(j+1)*5*n);
    for(let i=0;i<n;i++)for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
    const a=fs.readFileSync(path.join(dir,'plants-'+j+'-4.f32'));
    const field=group(Array.from({length:7},(_,i)=>new Float32Array(a.buffer,a.byteOffset+4*n*i,n)),w,h,'broadJoin');
    const offers=candidates(net,rgb,w,h,field,Number(passes));
    fs.writeFileSync(path.join(dir,'repair-'+j+'-'+passes+'.v8'),v8.serialize(offers));
    if(j%5===0)console.log(split,j+1,offers.length);
  }
}
cache(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
