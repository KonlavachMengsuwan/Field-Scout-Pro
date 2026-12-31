// Run the actual single-threaded WASM decoder in offline Chrome. Only the changing branch is evaluated here.
'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),{pathToFileURL}=require('node:url'),{createHash}=require('node:crypto'),assert=require('node:assert/strict');
const {chromium}=require('playwright'),S=require('./score/index.cjs');
process.chdir(__dirname);
const read=f=>fs.readFileSync(f,'utf8'), bin=f=>fs.readFileSync(f).toString('base64');
const runtime='kit/work/pro/web/package/dist/';
const script=s=>'<script>'+s+'</script>\n';
function instrument(key){
 const original=read('app/browser.js'),marker='async function infer(canvas';
 assert(original.includes(marker));
 let prefix=original.split(marker)[0].replace(/for\(const id of \[.*?\]\)/,"for(const id of ['tiny'])")
 .replace(/const pause=.*?;/,'const pause=()=>Promise.resolve();');
 assert(prefix.includes("of ['tiny']"));
 return prefix+`window.warm=async()=>{init=load();await init};
 window.extract=async pic=>(await detailViews(await init,pic,()=>{},'tiny')).tiny;})();`;
}
const tag=(id,file)=>'<script id="'+id+'" type="application/octet-stream">'+bin(file)+'</script>';
function pageSource(key){
 const net=key==='E'?'D':key;
 const weights=key==='old'?'kit/work/detail/trained/tiny.onnx':'trained/'+net+'.onnx';
 const aux=key==='E'?tag('v','trained/E.onnx')+script(read('verify/verifier.js')):'';
 return '<!doctype html><meta charset=utf-8>'+tag('ort-wasm',runtime+'ort-wasm-simd.wasm')+
 tag('tiny-model',weights)+aux+script(read(runtime+'ort.wasm.min.js').split('//# sourceMappingURL=')[0])+
 script('const FieldScout={settings:{},labels:{}};')+script(read('app/overlap.js'))+script(read('app/core.js'))+
 script(instrument(key));
}
async function capture({data,verify}){
 const image=new Image();image.src=data;await image.decode();
 const canvas=document.createElement('canvas'),s=Math.min(1,2048/Math.max(image.naturalWidth,image.naturalHeight));
 canvas.width=Math.round(image.naturalWidth*s);canvas.height=Math.round(image.naturalHeight*s);
 const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.imageSmoothingQuality='high';
 ctx.drawImage(image,0,0,canvas.width,canvas.height);
 const start=performance.now();
 const list=verify??await window.extract(canvas);
 if(verify)await Verifier.score(window.vnet,canvas,list);
 const ms=performance.now()-start;
 if(verify)return {ms,results:list.map(c=>c.verify)};
 const results=list.map(({box,x1,y1,x2,y2,score,rawScore,confirm,window,values})=>({box,x1,y1,x2,y2,score,rawScore,confirm,window,values:Array.from(values)}));
 return {ms,results};
}
async function main(){
 const [key,split,k,limit]=process.argv.slice(2);
 assert(['val','test'].includes(split)&&['old','A','B','C','D','E'].includes(key));
 if(split==='test')assert(fs.existsSync('evidence/lock.json'),'First freeze validation selection');
 const dir='candidate/'+key;fs.mkdirSync(dir,{recursive:true});
 const source=pageSource(key),hash=createHash('sha256').update(source).digest('hex');
 const pagefile=path.resolve('tmp/probe-'+key+'-'+process.pid+'.html');fs.mkdirSync('tmp',{recursive:true});fs.writeFileSync(pagefile,source);
 const queue=S.list(split).slice(0,Number(limit)||undefined).filter(name=>{
  const f=dir+'/'+name+'.gz';if(!fs.existsSync(f))return true;
  assert.equal(JSON.parse(zlib.gunzipSync(fs.readFileSync(f))).hash,hash,'Source changed');return false;
 });
 const start=Date.now();let count=0,time=0;
 const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-gpu']});
 try{
  await Promise.all(Array.from({length:Number(k)||3},async()=>{
   const p=await browser.newPage({offline:true});
   p.on('pageerror',e=>console.error(e));p.setDefaultTimeout(90000);
   await p.goto(pathToFileURL(pagefile).href);
   await p.evaluate(async verify=>{
    await window.warm();
    if(verify)window.vnet=await ort.InferenceSession.create(Uint8Array.fromBase64(document.getElementById('v').textContent),{executionProviders:['wasm']});
   },key==='E');
   while(queue.length){
    const name=queue.shift(),data='data:image/jpeg;base64,'+bin(S.path(name));
    const verify=key==='E'?JSON.parse(zlib.gunzipSync(fs.readFileSync('candidate/D/'+name+'.gz'))).results.map(c=>({box:c.box})):null;
    const r=await p.evaluate(capture,{data,verify});
    if(verify)assert(r.results.every(q=>Number.isFinite(q)&&q>=0&&q<=1));
    if(verify)r.parent=createHash('sha256').update(fs.readFileSync('candidate/D/'+name+'.gz')).digest('hex');
    const file=dir+'/'+name+'.gz';
    fs.writeFileSync(file+'.tmp',zlib.gzipSync(JSON.stringify({name,hash,...r})));fs.renameSync(file+'.tmp',file);
    count++;time+=r.ms;
    if(count%10===0||count<=2)console.log(key,split,count,queue.length,'left',Math.round(time/count),'ms mean',Math.round((Date.now()-start)/1000),'elapsed s');
   }
  }));
 }finally{await browser.close();fs.unlinkSync(pagefile)}
 console.log('Finished',key,split,count);
}
module.exports={pageSource};
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1});
