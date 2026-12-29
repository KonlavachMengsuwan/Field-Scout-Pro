/* The exact same fusion rules are used for validation and offline field scans. */
const ScoutMix=(()=>{
  'use strict';
  function rect(c){return c.box||[c.x1,c.y1,c.x2,c.y2]}
  function duplicate(a,b){
    const u=rect(a),v=rect(b);
    const shared=Math.max(0,Math.min(u[2],v[2])-Math.max(u[0],v[0]))*Math.max(0,Math.min(u[3],v[3])-Math.max(u[1],v[1]));
    if(!shared)return false;
    const A=(u[2]-u[0])*(u[3]-u[1]),B=(v[2]-v[0])*(v[3]-v[1]);
    const iou=shared/(A+B-shared);
    if(a.weed)return iou>=.48;
    return iou>=.36||(shared>.84*Math.min(A,B)&&Math.min(A,B)>.24*Math.max(A,B));
  }
  function score(c,mix){
    const s=c.rawScore,p=c.cropProbability??.5;
    const v=s*(1-mix.verify*(1-p));
    // Align the validation-selected operating point to the existing 40% slider position.
    const multiplier=(.4/.6)*(1-mix.cut)/mix.cut;
    return v*multiplier/(1-v+v*multiplier);
  }
  function identify(c,mix,labels){
    const y=c.vector;
    const best=y.indexOf(Math.max(...y)),k=c.logits;
    const multiplier=k?mix.species:1;
    const z=y.map((v,i)=>(k?k[i]:0)+multiplier*Math.log(.02+v/y[best]));
    const peak=Math.max(...z),weight=z.map(v=>Math.exp(v-peak)),total=weight.reduce((a,b)=>a+b,0);
    const top=labels.map((r,i)=>({...r,score:weight[i]/total})).sort((a,b)=>b.score-a.score).slice(0,3);
    const conflict=k&&best!==k.indexOf(Math.max(...k));
    const reason=!k?'Too little detail for a second check. Verify the detector suggestion.':
      c.cropProbability<.5?'Weak crop evidence on the individual plant. Check the original photo.':
      conflict?'The detector and single-plant classifier disagree. Check the alternatives.':
      Math.min(c.x2-c.x1,c.y2-c.y1)<70?'Small plant image. Use a closer view of one plant.':
      c.rawScore<.25||top[0].score<.65||top[0].score-top[1].score<.20?'Weak match. Check the alternatives.':'';
    return {top,uncertain:!!reason,unavailable:false,reason};
  }
  function prepare(c,mix,labels){
    const cropID=identify(c,mix,labels);
    return {...c,score:score(c,mix),cropID,weed:false,priorWeed:false,otherCrop:cropID.top[0].id!==7,cropDetector:true};
  }
  function combine(old,special,mix,pc,wc){
    const selected=special.filter(c=>c.score>=pc);
    const retained=old.filter(c=>{
      if(c.score<(c.weed?wc:pc))return false;
      if(!c.weed&&(c.cropProbability??1)<mix.keep&&!special.some(s=>duplicate(c,s)))return false;
      return !selected.some(s=>duplicate(c,s));
    });
    return selected.concat(retained).sort((a,b)=>b.score-a.score);
  }
  return {combine,score,prepare,identify,duplicate};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=ScoutMix;
