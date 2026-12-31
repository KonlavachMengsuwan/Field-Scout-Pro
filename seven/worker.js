/* This worker fetches fixed same-site assets only. Image bytes stay inside the worker. */
'use strict';
importScripts('net.js','decode.js');
let active=null,loaded=null;
async function asset(file,hash){
  const res=await fetch(file,{credentials:'omit',referrerPolicy:'no-referrer'});
  if(!res.ok)throw Error('Model file unavailable');
  const bytes=await res.arrayBuffer();
  const actual=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
    b=>b.toString(16).padStart(2,'0')).join('');
  if(actual!==hash)throw Error('Model integrity check failed');
  return bytes;
}
async function initialize(kind) {
  const res=await fetch('models.json',{credentials:'omit',referrerPolicy:'no-referrer'});
  if(!res.ok)throw Error('Model list unavailable');
  const hashes=await res.json();
  const get=name=>asset(name,hashes[name]);
  const files=kind==='field'?['field.f16','blade.f16']:['soy.f16'];
  const [wasm,...networks]=await Promise.all(['engine.wasm',...files].map(get));
  return Promise.all(networks.map(bytes=>SevenNet.create(wasm,bytes,7)));
}
onmessage=async({data})=>{
  const {kind,w,h,pixels}=data;
  try{
    if(kind!=='field'&&kind!=='soy')throw Error('Unknown field type');
    if(!loaded||active!==kind){
      active=kind;
      loaded=null;
      postMessage({status:'Loading the browser models…'});
      loaded=await initialize(kind);
    }
    const field=kind==='field';
    postMessage({status:field?'Finding maize and weeds…':'Separating soybean and cotton leaves…'});
    const result=SevenDecode.decode(loaded[0].run(pixels,w,h),w,h,kind);
    const transfer=[result.semantic.buffer,result.ids.buffer];
    if(field){
      postMessage({status:'Linking leaves to plants…'});
      const leaves=SevenDecode.link(result,loaded[1].run(pixels,w,h),w,h);
      transfer.push(leaves.ids.buffer);
      postMessage({result,leaves},transfer);
    }else postMessage({result},transfer);
  }catch(error){
    loaded=null;
    postMessage({error:true});
  }
};
