/* Run the fixed earlier app and the new specialist independently on validation images only. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {createHash}=require('node:crypto');
const C=__dirname,W=path.dirname(C);
const file=process.argv[2]||'base',old=file==='base';
const app=old?path.join(W,'../outputs/Field-Scout-Pro-Multi-Edition.html'):path.join(C,file+'.html');
const limit=Number(process.argv[3]||'5');

const jobs=[];
for(const [folder,table] of (old?[['detail/potatoes','newval']]:[['detail/potatoes','newval'],['overlap/supplement','val'],['distance','frames'],['balanced/data','extra']])){
 const where=path.join(W,folder);
 const lines=fs.readFileSync(path.join(where,table+'.csv'),'utf-8').trim().split(/\r?\n/);
 for(const line of lines.slice(1)){
   const [name,session,split,sha]=line.split(',');
   if(split!=='val')continue;
   const photo=path.join(where,'frames',name);
   assert.equal(createHash('sha256').update(fs.readFileSync(photo)).digest('hex'),sha);
   jobs.push({photo,name,session});
 }
}
assert.equal(jobs.length,old?2:204);
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 const records={},start=Date.now();
 try{
  let next=0;
  await Promise.all(Array.from({length:limit},async ()=>{
   const page=await browser.newPage({offline:true});
   page.setDefaultTimeout(300000);
   await page.goto(pathToFileURL(app).href,{timeout:140000});
   if(old)await page.locator('body[data-ready="0"][data-done="1"]').waitFor();
   while(next<jobs.length){
     const {name,photo,session}=jobs[next++];
     const data='data:image/jpeg;base64,'+fs.readFileSync(photo).toString('base64');
     const r=await page.evaluate(async({data,old,file})=>{
       const img=new Image();img.src=data;await img.decode();
       const pic=document.createElement('canvas'),ratio=Math.min(1,2048/Math.max(img.naturalWidth,img.naturalHeight));
       pic.width=Math.round(img.naturalWidth*ratio);pic.height=Math.round(img.naturalHeight*ratio);
       const ctx=pic.getContext('2d',{willReadFrequently:true});ctx.imageSmoothingQuality='high';ctx.drawImage(img,0,0,pic.width,pic.height);
       let candidates;
       if(old){
          const raw=await Pro.infer(pic,()=>{},true,true,true,true);
          const fields=Pro.decode(raw,Pro.pc,Pro.lc,false,Pro.wc);
          candidates=fields.plantList.map(p=>({box:p.box,weed:p.weed,score:p.score,otherCrop:p.otherCrop,cropProbability:p.cropProbability,cropID:p.cropID,px:p.px}));
       }else{
          const all=await window.runProbe(pic,file);
          candidates=(file==='tiny'?all.tiny:all.potatoes).map(({values,...rest})=>{
            let z=0;for(let i=0;i<values.length;i++)if(values[i]>=-3)z++;
            return {...rest,px:z};
          });
       }
       return {width:pic.width,height:pic.height,candidates};
     },{data,old,file});
     records[name]={session,...r};
     let count=Object.keys(records).length;
     if(count%10===0||count===jobs.length)console.log(file,count,'photos',(Date.now()-start)/1000,'s');
   }
  }));
 }finally{await browser.close()}
 assert.equal(Object.keys(records).length,jobs.length);
 fs.writeFileSync(path.join(C,file+'.json'),JSON.stringify(records));
})().catch(err=>{console.error(err);process.exitCode=1});
