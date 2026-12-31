// Snapshot arguments immediately before the unmodified v1.0 browser's Detail.apply.
// No page content, settings, inference parameters or model weights are replaced.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {chromium}=require('playwright'),{pathToFileURL}=require('node:url');
const {load,file}=require('./load.cjs');
const {jobs,W,hash}=require('./manifest.cjs');
const app=path.resolve(W,'../outputs/Field-Scout-Pro-Detail-Edition.html');
const digest=hash(fs.readFileSync(app));
assert.equal(digest,'3dd829b664bdb814b781d8fd44c498cd58cfa87169a4a443101b606cd21a0858');
const workers=Number(process.argv[2]||5);assert(Number.isInteger(workers)&&workers>=1&&workers<=5);
const cacheRoot=path.join(__dirname,'cache');
fs.mkdirSync(cacheRoot,{recursive:true});
for(const k of Object.keys(jobs))fs.writeFileSync(path.join(__dirname,k+'.json'),JSON.stringify(jobs[k],null,2));
const started=Date.now();
const log=(...a)=>console.log(new Date().toISOString(),Math.round((Date.now()-started)/1000),...a);
// Skip only committed and readable snapshots. A partial write cannot be mistaken
// for a finished photo, even if interruption happened just before the rename.
const stack=jobs.val.concat(jobs.test).filter(({name})=>{
 if(!fs.existsSync(file(name)))return true;
 try{load(name);return false}
 catch(error){log('Unusable snapshot, rerunning',name,error.message);return true}
});
async function onPage(data){
 const image=new Image();image.src=data;await image.decode();
 const canvas=document.createElement('canvas'),s=Math.min(1,2048/Math.max(image.naturalWidth,image.naturalHeight));
 canvas.width=Math.round(image.naturalWidth*s);canvas.height=Math.round(image.naturalHeight*s);
 const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.imageSmoothingQuality='high';
 ctx.drawImage(image,0,0,canvas.width,canvas.height);
 const start=performance.now();
 const raw=await Pro.infer(canvas,()=>{},true,true,true,true,true);
 const apply=Detail.apply;
 let snapshot=null;
 Detail.apply=(field,r,pc,wc)=>{
    const {w,h,labels,detail,detailConfig}=r;
    if(pc!==.4||wc!==.32||snapshot!==null)throw Error('Missing default mode');
    const text=JSON.stringify({field,raw:{w,h,labels,detail,detailConfig}},(k,v)=>
      ArrayBuffer.isView(v)?new Uint8Array(v.buffer,v.byteOffset,v.byteLength).toBase64():v);
    snapshot=new Blob([text]).stream().pipeThrough(new CompressionStream('gzip'));
    return apply(field,r,pc,wc);
 };
 const output=Pro.decode(raw,Pro.pc,Pro.lc,false,Pro.wc);
 Detail.apply=apply;
 const result=output.plantList.map(p=>[p.id,p.weed,p.box,p.px,p.cropID?.top?.[0]?.id||0]);
 const duration=performance.now()-start;
 const packed=new Uint8Array(await new Response(snapshot).arrayBuffer()).toBase64();
 return {packed,result,duration};
}
global.Overlap=require(path.join(W,'overlap/overlap.js'));
global.ScoutMix=require(path.join(W,'cropcount/mix.js'));
const detail=require(path.join(W,'detail/detail.js'));
const stamps=path.join(__dirname,'timings.jsonl');
async function run(){
 if(!stack.length){log('Cache complete');return}
 const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-gpu']});
 let idx=0,finished=0;
 log('Running',workers,'workers',stack.length,'pending',browser.version());
 try{
  await Promise.all(Array.from({length:workers},async(_,id)=>{
   const page=await browser.newPage({offline:true});
   page.setDefaultTimeout(360000);
   const errors=[];
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',req=>{if(/^https?:/.test(req.url()))errors.push(req.url())});
   await page.goto(pathToFileURL(app).href,{timeout:150000});
   await page.locator('body[data-ready="0"][data-done="1"]').waitFor();
   assert.equal(await page.evaluate(()=>typeof Detail.apply),'function');
   log('worker',id,'ready');
   while(idx<stack.length){
    const {photo,name,sha256}=stack[idx++];
    const pixels=fs.readFileSync(path.join(W,photo));assert.equal(hash(pixels),sha256);
    const {packed,result,duration}=await page.evaluate(onPage,'data:image/jpeg;base64,'+pixels.toString('base64'));
    assert.deepEqual(errors,[]);
    const tmp=file(name)+'.partial-'+process.pid;
    fs.writeFileSync(tmp,Buffer.from(packed,'base64'));
    const {field,raw}=load(name,tmp);
    const items=detail.apply(field,raw,.4,.32).items;
    assert.deepEqual(items.map(p=>[p.id,p.weed,p.box,p.px,p.cropID?.top?.[0]?.id||0]),result);
    fs.renameSync(tmp,file(name));
    fs.appendFileSync(stamps,JSON.stringify({name,id,duration_ms:duration,tiny:raw.detail.tiny.length,potatoes:raw.detail.potatoes.length,plants:items.length,sha256})+'\n');
    ++finished;
    if(finished<=6||finished%5===0||finished===stack.length)log('complete',finished,'of',stack.length,'last',name,'ms',Math.round(duration));
   }
   await page.close();
  }));
 }finally{await browser.close()}
 assert.equal(hash(fs.readFileSync(app)),digest);
 log('Finished and verified');
}
run().catch(e=>{console.error(e);process.exit(1)});
