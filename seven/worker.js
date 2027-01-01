/* This worker fetches fixed same-site assets only. Image bytes stay inside the worker. */
'use strict';
importScripts('net.js','decode.js','association/infer.js?v=7','stem/predict.js','stem/connect.js','detail/infer.js?v=6','crowd/infer.js?v=7','overlap/infer.js','parents/infer.js');
const release={"id":"B/4/broadJoin/D","files":["association/B/parent.f16","association/D/leaves.f16"],"passes":4,"method":"broadJoin"};
const stemConfig={"localizer":"B/4/peak","strength":0};
const [stemName,stemPasses,stemMode]=stemConfig.localizer.split('/');
const connected={...release,id:release.id+'+stem-'+stemConfig.localizer,
  files:[...release.files,'stem/'+stemName+'/stem.f16']};
const detailConfig={"model":"focus","passes":1,"cut":0.32,"radius":8,"shift":0.82,"refine":false};
const boxConfig={"passes":4,"cut":0.65};
const fine={...connected,id:'B/4/broadJoin/'+detailConfig.model+'-'+detailConfig.passes+'+stem-'+stemConfig.localizer,
  files:[connected.files[0],'detail/'+detailConfig.model+'/leaf.f16',connected.files[2],'detail/box/box.f16']};
const crowdConfig={"mask":{"min":90,"cut":0.72,"keep":0.06},"leaf":{"name":"mixed","passes":2,"cut":0.32,"refine":true,"trim":0.4}};
const crowded={...connected,id:'B/4/broadJoin/repair-mixed-2+stem-'+stemConfig.localizer,
  files:[connected.files[0],'crowd/mixed/leaf.f16',connected.files[2],'crowd/repair/mask.f16']};
const overlapConfig={"name":"layered","passes":2,"cut":0.32,"refine":true,"trim":0.4,"shift":0.94,"radius":8,"smooth":false,"span":88};
const overlap={...crowded,id:'B/4/broadJoin/repair-ps-layered-2+stem-B/4/peak',
  files:[connected.files[0],'overlap/'+overlapConfig.name+'/leaf.f16',connected.files[2],'crowd/repair/mask.f16']};
const groups={...overlap,id:'B/4/broadJoin/repair-post225-150-ps-layered-2+stem-B/4/peak',
  parentConfig:{"source":"B","fix":"repair","post":[2.25,1.5]}};
const context={...overlap,id:'context/4/broadJoin/repair-ps-layered-2+stem-B/4/peak',
  files:['parents/context/parent.f16',...overlap.files.slice(1)]};
const ensemble={...overlap,id:'B-contact/4/broadJoin/repair-post225-150-ps-layered-2+stem-B/4/peak',
  files:[...overlap.files,'parents/contact/parent.f16'],parentConfig:{"source":"B-contact","fix":"repair","post":[2.25,1.5]}};
const baseline={id:'field/1/original',files:['field.f16','blade.f16'],passes:1,method:'original'};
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
async function initialize(kind,profile) {
  const res=await fetch('models.json?v=7',{credentials:'omit',referrerPolicy:'no-referrer'});
  if(!res.ok)throw Error('Model list unavailable');
  const hashes=await res.json();
  const get=name=>asset(name,hashes[name]);
  const files=kind==='field'?profile.files:['soy.f16'];
  const [wasm,...networks]=await Promise.all(['engine.wasm',...files].map(get));
  return Promise.all(networks.map(bytes=>SevenNet.create(wasm,bytes,7)));
}
onmessage=async({data})=>{
  const {kind,w,h,pixels}=data;
  const profile=data.profile==='context'?context:data.profile==='parents'?groups:data.profile==='blend'?ensemble:data.profile==='overlap'?overlap:data.profile==='crowd'?crowded:data.profile==='detail'?fine:data.profile==='stem'?connected:data.profile==='updated'?release:baseline;
  const key=kind==='field'?profile.id:'soy';
  try{
    if(kind!=='field'&&kind!=='soy')throw Error('Unknown field type');
    if(!loaded||active!==key){
      active=key;
      loaded=null;
      postMessage({status:'Loading the browser models…'});
      loaded=await initialize(kind,profile);
    }
    const field=kind==='field';
    postMessage({status:field?'Finding maize and weeds…':'Separating soybean and cotton leaves…'});
    const layered=profile===overlap||profile===context||!!profile.parentConfig;
    const assisted=field&&profile===fine&&data.box;
    let result=assisted?SevenDetail.isolate(loaded[3],pixels,w,h,data.box,boxConfig):field&&profile.parentConfig?
      SevenPlants.predict(loaded[0],loaded[4],loaded[3],pixels,w,h,profile.parentConfig):field?
      SevenParent.group(SevenParent.predict(loaded[0],pixels,w,h,profile.passes),w,h,profile.method):
      SevenDecode.decode(loaded[0].run(pixels,w,h),w,h,kind);
    let maps;
    if(field&&(profile===crowded||profile===overlap||profile===context)){
      postMessage({status:'Separating neighboring plants…'});
      const offers=SevenCrowd.candidates(loaded[3],pixels,w,h,result,1);
      result=SevenCrowd.repair(result,offers,w,h,crowdConfig.mask);
    }
    if(field&&(profile===connected||profile===fine||profile===crowded||layered)){
      postMessage({status:'Estimating visible leaf bases and plant junctions…'});
      maps=StemPredict.predict(loaded[2],pixels,w,h,Number(stemPasses));
      result=StemConnect.reunite(result,maps,w,stemConfig.strength);
    }
    const transfer=[result.semantic.buffer,result.ids.buffer];
    if(field){
      let leaves;
      if(profile===crowded||layered){
        postMessage({status:'Checking leaf boundaries from two orientations…'});
        const parts=SevenDetail.predict(loaded[1],pixels,w,h,result,crowdConfig.leaf.passes,null,layered?overlapConfig.span:76);
        leaves=layered?SevenOverlap.separate(result,parts,w,h,overlapConfig):SevenCrowd.separate(result,parts,w,h,crowdConfig.leaf);
      }else if(profile===fine){
        postMessage({status:'Separating leaves on individual plants…'});
        const parts=SevenDetail.predict(loaded[1],pixels,w,h,result,detailConfig.passes);
        leaves=SevenDetail.decode(result,parts,w,h,detailConfig);
      }else{
        postMessage({status:'Linking leaves to plants…'});
        leaves=SevenDecode.link(result,loaded[1].run(pixels,w,h),w,h);
      }
      if(maps)StemConnect.trace(result,leaves,w,maps,stemMode);
      transfer.push(leaves.ids.buffer);
      postMessage({result,leaves,pipeline:profile.id+(assisted?'+box':'')},transfer);
    }else postMessage({result,pipeline:'soy'},transfer);
  }catch(error){
    loaded=null;
    postMessage({error:true});
  }
};
