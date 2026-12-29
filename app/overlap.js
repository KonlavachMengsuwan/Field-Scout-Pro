/* Pair the two scales once, then retain separate plants and suppress unsupported fragments. */
const Overlap=(()=>{
  'use strict';
  function area(a){return (a[2]-a[0])*(a[3]-a[1])}
  function common(a,b){return Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]))}
  function cover(a,b){return common(a,b)/Math.min(area(a),area(b))}
  function iou(a,b){const part=common(a,b);return part/(area(a)+area(b)-part)}
  function raw(c){return c.box||[c.x1,c.y1,c.x2,c.y2]}
  function quality(c,v){return (c.rawScore??c.score)*(1-v*(1-(c.cropProbability??.5)))}
  function slider(q,cut){const factor=.4*(1-cut)/(.6*cut);return q*factor/(1-q+q*factor)}
  function near(a,b){
    const dx=Math.max(0,Math.max(a[0],b[0])-Math.min(a[2],b[2]));
    const dy=Math.max(0,Math.max(a[1],b[1])-Math.min(a[3],b[3]));
    return dx*dx+dy*dy<.20*Math.min(area(a),area(b));
  }
  function select(base,extra,config,pc,weeds){
    const links=[];
    for(const a of base)for(const b of extra){
      const v=iou(a.box,b.box);
      if(v>=.32||(v>=.18&&cover(a.box,b.box)>.83))links.push({a,b,v});
    }
    const used=new Set(),pairs=[];
    for(const pair of links.sort((a,b)=>b.v-a.v)){
      if(used.has(pair.a)||used.has(pair.b))continue;
      pairs.push(pair);used.add(pair.a);used.add(pair.b);
    }
    const crowded=list=>list.some((a,i)=>list.slice(i+1).some(b=>near(a.box,b.box)));
    if(config.local&&!crowded(base)&&!crowded(extra.filter(c=>quality(c,config.verify)>.18)))return base;
    const out=[];
    const retain=(c,score,outline,donor)=>{
      const show=donor?.cropID?.top?.length?donor:c;
      const id=show.cropID;
      const other=id?.top?.length?id.top[0].id!==7:c.otherCrop;
      return {...c,score,outline,box:outline,cropID:id,otherCrop:other,overlapModel:true,cropDetector:true,priorWeed:false};
    };
    for(const {a,b,v}of pairs){
      const p=quality(a,.8),q=quality(b,config.verify);
      const support=slider(.5*(p+q),config.pair);
      if(support<pc&&q<config.single)continue;
      const use= q>p*.68||v>.65;
      const chosen=use?b:a;
      const t=config.geometry===0?(use?1:0):config.geometry;
      const box=a.box.map((x,i)=>Math.round(x*(1-t)+b.box[i]*t));
      const donor=(a.cropID?.top?.length&&p>=q*.75)?a:b;
      out.push(retain(chosen,Math.max(a.score,support),box,donor));
    }
    function fragment(c){
      return out.some(b=>{
        const i=common(c.box,b.box);
        return i>.78*area(c.box)&&i>.12*area(b.box)||i>.89*area(b.box)&&i>.27*area(c.box);
      });
    }
    for(const c of base){
      if(used.has(c)||fragment(c))continue;
      if(quality(c,.8)>=config.keep||(!config.local&&!extra.length&&c.score>.7))out.push(c);
    }
    for(const c of extra){
      if(used.has(c)||fragment(c))continue;
      const strength=slider(quality(c,config.verify),config.single);
      if(strength<pc)continue;
      if(weeds.some(w=>iou(c.box,raw(w))>.46))continue;
      out.push(retain(c,strength,c.box,c));
    }
    return out.sort((a,b)=>b.score-a.score);
  }
  return {select,cover,iou};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=Overlap;
