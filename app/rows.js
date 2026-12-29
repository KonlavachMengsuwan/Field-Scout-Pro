/* Neighbor review. Identical functions for validation and offline execution. */
const Rows=(()=>{
  'use strict';
  const iou=Overlap.iou, cover=Overlap.cover;
  const area=a=>(a[2]-a[0])*(a[3]-a[1]);
  const name=c=>c.cropID?.top?.[0]?.id;
  function soybean(list){
    const labels=list.filter(c=>!c.weed&&name(c));
    return labels.length&&labels.filter(c=>name(c)===94).length>=.6*labels.length;
  }
  function link(A,B,min=.31){
    const pairs=[];
    for(const a of A)for(const b of B){
      const v=iou(a.box,b.box);
      if(v>=min)pairs.push({a,b,v});
    }
    const used=new Set(),matches=[];
    for(const p of pairs.sort((a,b)=>b.v-a.v)){
      if(used.has(p.a)||used.has(p.b))continue;
      used.add(p.a);used.add(p.b);matches.push(p);
    }
    return {matches,used};
  }
  function blend(a,b,t){return a.map((v,i)=>Math.round(v+(b[i]-v)*t))}
  function merge(A,B){
    for(const c of A.concat(B))c.box=[c.x1,c.y1,c.x2,c.y2];
    const {matches,used}=link(A,B,.32),pool=[];
    for(const {a,b,v}of matches){
      const w=a.score/(a.score+b.score);
      const c=w>=.5?a:b;
      const score=.62*Math.max(a.score,b.score)+.38*Math.min(a.score,b.score);
      const vector=a.vector.map((p,i)=>p*w+(1-w)*b.vector[i]);
      const box=blend(b.box,a.box,w);
      pool.push({...c,box,score,rawScore:score,vector,agreement:v});
    }
    for(const c of A.concat(B))if(!used.has(c)&&c.score>=.14)pool.push({...c,rawScore:c.score,agreement:0});
    return pool.filter(c=>c.rawScore>=.105).sort((a,b)=>b.rawScore-a.rawScore);
  }
  function nearby(a,b){
    const dx=Math.max(0,Math.max(a[0],b[0])-Math.min(a[2],b[2]));
    const dy=Math.max(0,Math.max(a[1],b[1])-Math.min(a[3],b[3]));
    return dx*dx+dy*dy<.23*Math.min(area(a),area(b));
  }
  function slider(q,cut){const f=.4*(1-cut)/(.6*cut);return q*f/(1-q+q*f)}
  function support(c){return c.rawScore*(.45+.55*(c.cropProbability??.65))}
  function select(base,extra,weeds,config,pc){
    if(!extra.length||soybean(base))return base;
    const pool=extra.filter(c=>name(c)!==94);
    const {matches,used}=link(base,pool,config.link);
    const cropIds=base.map(name).filter(Boolean);
    const nearbyPool=pool.filter(c=>support(c)>.16);
    const busy=list=>list.some((a,i)=>list.slice(i+1).some(b=>nearby(a.box,b.box)));
    if(config.local&&!busy(base)&&!busy(nearbyPool))return base;
    const out=[];
    const retain=(c,box,score,id)=>({...c,score,box,outline:box,cropID:id,otherCrop:id?.top?.length?id.top[0].id!==7:c.otherCrop,overlapModel:true,cropDetector:true,priorWeed:false});
    for(const {a,b,v}of matches){
      const q=support(b),t=b.agreement?config.geometry:config.geometry*.62;
      const target=blend(a.box,b.box,t);
      const id=a.cropID?.top?.length?a.cropID:b.cropID;
      const use=b.agreement&&q>.22||q>.54;
      out.push(retain(use?b:a,target,a.score,id));
    }
    for(const a of base){
      if(used.has(a))continue;
      if(a.score*(.4+.6*(a.cropProbability??.75))>=config.keep||name(a)===94||!matches.length)out.push(a);
    }
    for(const c of pool){
      if(used.has(c))continue;
      const same=cropIds.includes(name(c));
      const peer=out.some(a=>nearby(a.box,c.box));
      const separate=out.every(a=>{
          const v=iou(c.box,a.box);
          return v<config.dup && !(v>=.18&&cover(c.box,a.box)>.87&&(!c.agreement||v>.34));
      });
      if(!separate||weeds.some(w=>iou(c.box,w.box)>.43))continue;
      const q=support(c)*(c.agreement?1:config.solo)*(same||!cropIds.length?1:.73);
      const threshold=peer?config.add:config.far;
      const score=slider(q,threshold);
      if(score>=pc)out.push({...retain(c,c.box,score,c.cropID),extraCrop:true});
    }
    return out.sort((a,b)=>b.score-a.score);
  }
  return {soybean,merge,select,link};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=Rows;
