/* Parent inference shared by the experiment and the browser. All crops,
   votes and instance decisions are automatic, from RGB alone. */
(function(scope){
'use strict';
const local=typeof module!=='undefined'&&module.exports;
const group=local?require('../association/infer.js'):scope.SevenParent;
const repair=local?require('../crowd/infer.js'):scope.SevenCrowd;

function combine(a,b){
  if(!b)return a;
  return a.map((plane,k)=>{
    const y=new Float32Array(plane.length);
    for(let i=0;i<y.length;i++)y[i]=.5*(plane[i]+b[k][i]);
    return y;
  });
}
function proposals(maps,w,h){
  return group.group(maps,w,h,'broadJoin');
}
function correct(net,photo,w,h,base,mode){
  const span=mode==='recovery'?64:80;
  const offers=repair.candidates(net,photo,w,h,base,1,span);
  return repair.repair(base,offers,w,h,{min:90,cut:.72,keep:.06});
}
function finish(field,maps,w,h,post){
  if(!post)return field;
  const result=group.rejoin({...field,ids:field.ids.slice()},maps,w,h,post);
  const seen=new Uint8Array(field.list.length+1);
  for(const p of result.list)p.sourceMasks=0;
  for(let i=0;i<field.ids.length;i++){
    const old=field.ids[i];
    if(old&&!seen[old]){
      seen[old]=1;
      result.list[result.ids[i]-1].sourceMasks++;
    }
  }
  return result;
}
function predict(net,second,fix,photo,w,h,cfg){
  const a=group.predict(net,photo,w,h,4);
  const m=combine(a,second?group.predict(second,photo,w,h,4):null);
  const corrected=correct(fix,photo,w,h,proposals(m,w,h),cfg.fix);
  return finish(corrected,m,w,h,cfg.post);
}
const api={combine,proposals,correct,finish,predict};
if(local)module.exports=api;else scope.SevenPlants=api;
})(globalThis);
