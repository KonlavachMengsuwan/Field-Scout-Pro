/* Score the exact deployed WebAssembly runner on a prepared split.
   node evaluate.cjs beet /path/to/val.npy 4   (or maize /path/to/test.npy)
   Writes an aggregate JSON report on stdout. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
const runner=require('./runner.js');
const read=name=>Uint8Array.from(fs.readFileSync(path.join(__dirname,name))).buffer;
function decode(file) {
  const part=Buffer.alloc(1024);
  fs.readSync(file,part,0,part.length,0);
  const pos=part[6]===1?10:12;
  const offset=pos+(pos===10?part.readUInt16LE(8):part.readUInt32LE(8));
  const header=part.toString('ascii',pos,offset);
  const fields=header.match(/'shape':\s*\((\d+),\s*(\d+),\s*(\d+),\s*4\)/);
  if(!fields||!header.includes("'|u1'")||!header.includes('False'))throw Error('Expect NHWC uint8 NumPy data from the preparation script.');
  const [,length,height,width]=fields.map(Number);
  if(fs.fstatSync(file).size!==offset+length*height*width*4)throw Error('Unexpected size');
  return {length,height,width,offset};
}
async function score({crop,name,first,stride}){
  const run=await runner(read('engine.wasm'),read(crop+'.f16'));
  const file=fs.openSync(name,'r');
  const {length,height,width,offset}=decode(file);
  const bytes=new Uint8Array(height*width*4);
  const rows=[];
  for(let i=first;i<length;i+=stride){
    if(fs.readSync(file,bytes,0,bytes.length,offset+i*bytes.length)!==bytes.length)throw Error('Short read');
    const pred=run(bytes,width,height);
    const counts=Array(9).fill(0);
    for(let j=0;j<pred.length;j++) counts[3*bytes[j*4+3]+pred[j]]++;
    rows.push({i,counts});
  }
  fs.closeSync(file);
  return rows;
}
async function main(){
  const [crop,name,cores='2']=process.argv.slice(2);
  if (!['beet','maize'].includes(crop)||!name) throw Error('Specify beet or maize, then a prepared .npy split.');
  const stride=Math.min(8,Math.max(1,parseInt(cores)));
  const parts=await Promise.all(Array.from({length:stride},(_,first)=>new Promise((resolve,reject)=>{
    const task=new Worker(__filename,{workerData:{crop,name,first,stride}});
    task.once('error',reject);task.once('message',resolve);
  })));
  const rows=parts.flat().sort((a,b)=>a.i-b.i).map(r=>r.counts);
  const sum=a=>a.reduce((x,y)=>x+y,0);
  const pooled=Array.from({length:9},(_,j)=>sum(rows.map(r=>r[j])));
  const classes={};
  for(let i=0;i<3;i++){
    const ref=a=>a[3*i]+a[3*i+1]+a[3*i+2];
    const pred=a=>a[i]+a[3+i]+a[6+i];
    const hit=pooled[4*i];
    classes[['background',crop,'weed'][i]]={
      iou:hit/(ref(pooled)+pred(pooled)-hit),
      precision:hit/pred(pooled),recall:hit/ref(pooled),
      cover_mae_percentage_points:100*sum(rows.map(a=>Math.abs(ref(a)-pred(a))/sum(a)))/rows.length,
      signed_cover_error_percentage_points:100*(pred(pooled)-ref(pooled))/sum(pooled)
    };
  }
  const sha=f=>crypto.createHash('sha256').update(new Uint8Array(read(f))).digest('hex');
  console.log(JSON.stringify({crop,split:path.basename(name),images:rows.length,pixels:sum(pooled),
    model_sha256:sha(crop+'.f16'),engine_sha256:sha('engine.wasm'),classes,
    confusion_reference_rows_prediction_columns: [pooled.slice(0,3),pooled.slice(3,6),pooled.slice(6)]},null,2));
}
if(isMainThread) main().catch(e=>{console.error(e);process.exitCode=1;});
else score(workerData).then(rows=>parentPort.postMessage(rows));
