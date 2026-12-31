/* Cache training-only proposals from our open plant detector. */
const path=require('node:path'),fs=require('node:fs');
const {array}=require('../evaluate.cjs'),{create}=require('../net.js'),{group}=require('../association/infer.js');
async function main(field,out){
  const read=f=>fs.readFileSync(path.join(__dirname,f));
  const {photos,width:w,height:h,data}=array(fs.readFileSync(path.join(field,'train.npy')));
  const net=await create(read('../engine.wasm'),read('../association/B/parent.f16'),7);
  const n=w*h,rgb=new Uint8Array(3*n);
  fs.mkdirSync(out,{recursive:true});
  const fd=fs.openSync(path.join(out,'proposals.u16'),'w');
  try{
    for(let j=0;j<photos;j++){
      const raw=data.subarray(5*j*n,5*(j+1)*n);
      for(let i=0;i<n;i++)for(let c=0;c<3;c++)rgb[3*i+c]=raw[5*i+c];
      const {ids}=group(net.run(rgb,w,h),w,h,'broadJoin');
      fs.writeSync(fd,Buffer.from(ids.buffer));
      if(j%20===0)console.log('Training tiles',j+1);
    }
  }finally{fs.closeSync(fd);}
}
main(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
