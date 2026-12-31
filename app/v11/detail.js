/* Validation and deployment share the same size, pairing and confidence rules. */
const Detail=(()=>{
  'use strict';
  const iou=Overlap.iou,cover=Overlap.cover;
  const edge=b=>Math.max(b[2]-b[0],b[3]-b[1]);
  const area=b=>(b[2]-b[0])*(b[3]-b[1]);
  const name=c=>c.cropID?.top?.[0]?.id;
  function adjust(q,cut,start){
    const ratio=start*(1-cut)/((1-start)*cut);
    return q*ratio/(1-q+q*ratio);
  }
  function duplicate(a,b,threshold=.26){
    const overlap=iou(a,b);
    return overlap>=threshold||(overlap>=.14&&cover(a,b)>.75);
  }
  function blend(a,b,t){return a.map((v,i)=>Math.round(v+(b[i]-v)*t))}
  // The verifier applies only to the changing branch, after deduplication.
  function rescore(rows,weight){
    if(!weight)return rows;
    return rows.map(q=>{
      if(!Number.isFinite(q.verify))throw Error('Missing patch verification');
      const p=Math.min(.95,Math.max(.05,q.verify));
      const odds=Math.pow(p/(1-p),weight);
      return {...q,score:q.score*odds/(1-q.score+q.score*odds)};
    }).sort((a,b)=>b.score-a.score);
  }
  function weeds(items,proposals,config,wc){
    proposals=rescore(proposals,config.verify);
    const out=[],used=new Set();
    for(const c of items){
      if(!c.weed||edge(c.box)>=42){out.push(c);continue}
      let match=null,top=.19;
      for(const q of proposals){
         const v=iou(q.box,c.box);
         if(!used.has(q)&&v>top){match=q;top=v}
      }
      if(match){
        used.add(match);
        if(config.matched && edge(c.box)<30 && edge(match.box)<30 && c.score<config.floor &&
           adjust(match.score,config.matched,.32)<wc)continue;
        const t=match.score>=.24?config.blend:config.blend*.45;
        out.push({...c,box:blend(c.box,match.box,t)});
      }else if(edge(c.box)>=30||c.score>=config.floor)out.push(c);
    }
    const blocked=items.concat(out);
    for(const q of proposals){
      if(used.has(q)||edge(q.box)>config.limit||area(q.box)<config.minArea)continue;
      const score=adjust(q.score,config.cut,.32);
      if(score<wc)continue;
      if(blocked.some(c=>duplicate(q.box,c.box,.21)))continue;
      const fresh={box:q.box,src:q,score,weed:true,otherCrop:false,priorWeed:true,extraCrop:false,leaves:[],
         species:{unavailable:true,uncertain:true,top:[],reason:'Detected in a detail window. Take a close-up before identifying this weed.'}};
      out.push(fresh);blocked.push(fresh);
    }
    return out;
  }
  const evidence=c=>c.rawScore+.20*c.confirm+.13*(c.potatoID||0);
  function potatoes(items,proposals,config,pc,labels,admit=null){
    if(!proposals.length)return items;
    const known=items.filter(c=>!c.weed&&name(c)===18);
    const candidates=proposals.filter(c=>edge(c.box)>=20);
    const votes=candidates.filter(c=>evidence(c)>=config.seed&&c.potatoID>=.55&&c.cropProbability>=.10);
    const other=items.filter(c=>!c.weed&&name(c)!==18&&c.score>.52);
    const fieldVote=known.length>=2||votes.length>=2&&votes.length>=other.length;
    const hasField=fieldVote||known.length>0&&votes.length>0;
    const out=items.slice(),matched=new Set();
    for(const q of candidates.slice().sort((a,b)=>evidence(b)-evidence(a))){
      const score=adjust(Math.min(.995,evidence(q)),hasField?config.group:config.single,.4);
      if(score<pc)continue;
      if(q.rawScore<config.raw)continue;
      const existing=out.filter(c=>!c.weed).sort((a,b)=>iou(b.box,q.box)-iou(a.box,q.box)).find(c=>duplicate(c.box,q.box,.36));
      if(existing){
        if(name(existing)===18&&!matched.has(existing)){
          const update={...existing,box:blend(existing.box,q.box,config.geo),potatoReview:true};
          out[out.indexOf(existing)]=update;matched.add(update);
        }
        continue;
      }
      // Other crops and large weeds often produce a strong detector response.
      // Require a second source of evidence before making a new count.
      if(!hasField&&!(q.potatoID>=.60&&q.cropProbability>=.55))continue;
      if(hasField&&!fieldVote&&!(q.potatoID>=.45&&q.cropProbability>=.10))continue;
      if(fieldVote&&!(q.potatoID>=.12&&q.cropProbability>=.09)){
        if(known.length<2||q.rawScore<.36||q.confirm<.16)continue;
      }
      const overlaps=out.filter(c=>c.weed&&duplicate(c.box,q.box,.34));
      if(overlaps.length&&edge(q.box)<30&&q.rawScore<.55)continue;
      if(admit&&!admit(q,overlaps))continue;
      for(const weed of overlaps)out.splice(out.indexOf(weed),1);
      const id=ScoutMix.identify({...q,logits:undefined},{species:1},labels);
      id.uncertain=true;
      id.reason='The potato specialist suggested this plant. Check for joined plants or weeds.';
      if(q.logits&&q.potatoID>=.5){
        const verified=ScoutMix.identify(q,{species:.5},labels);
        if(verified.top[0].id===18)Object.assign(id,verified);
      }
      const c={box:q.box,src:q,score,weed:false,priorWeed:overlaps.length?true:undefined,extraCrop:true,leaves:[],
        cropDetector:true,otherCrop:true,cropProbability:q.cropProbability,cropID:id,overlapModel:true,potatoReview:true};
      matched.add(c);out.push(c);
    }
    return out;
  }
  function reviewField(field,raw,pc){
    const {w,h,detail,detailConfig:config,labels}=raw;
    const old=field.items.map(c=>({...c,extraCrop:false}));
    const minimum=Math.max(2,Math.round(4*w*h/(704*704)));
    let reserved=null;
    function admit(c,overlaps){
      reserved??=field.masks.slice();
      const replace=new Set(overlaps.map(q=>q.id));replace.add(0);
      let positive=0,free=0,j=0;
      for(let y=c.y1;y<c.y2;y++)for(let x=c.x1;x<c.x2;x++,j++){
        if(c.values[j]<-3)continue;
        positive++;if(replace.has(reserved[y*w+x]))free++;
      }
      if(free<minimum||free<positive*.29)return false;
      j=0;
      for(let y=c.y1;y<c.y2;y++)for(let x=c.x1;x<c.x2;x++,j++){
        if(c.values[j]>=-3&&replace.has(reserved[y*w+x]))reserved[y*w+x]=65535;
      }
      return true;
    }
    return potatoes(old,detail.potatoes,config.potato,pc,labels,admit);
  }
  function apply(field,raw,pc,wc){
    const {w,h,detail,detailConfig:config}=raw;
    const minimum=Math.max(2,Math.round(4*w*h/(704*704)));
    const review=reviewField(field,raw,pc);
    const chosen=weeds(review,detail.tiny,config.tiny,wc);
    const items=[],added=[],masks=field.masks;
    const ids=new Uint16Array(field.items.length+1);
    for(const p of chosen){
      if(p.src){added.push(p);continue}
      ids[p.id]=items.length+1;p.id=items.length+1;items.push(p);
    }
    for(let i=0;i<masks.length;i++)masks[i]=ids[masks[i]];
    for(const p of added){
      const c=p.src,id=items.length+1;
      const width=c.x2-c.x1;
      let positive=0,free=0;
      for(let y=c.y1;y<c.y2;y++){
        let j=(y-c.y1)*width;
        for(let x=c.x1;x<c.x2;x++,j++){
          if(c.values[j]<-3)continue;
          positive++;if(!masks[y*w+x])free++;
        }
      }
      if(free<minimum||free<positive*(p.weed?.52:.29))continue;
      for(let y=c.y1;y<c.y2;y++){
        let j=(y-c.y1)*width;
        for(let x=c.x1;x<c.x2;x++,j++)if(!masks[y*w+x]&&c.values[j]>=-3)masks[y*w+x]=id;
      }
      const {src,...record}=p;
      items.push({...record,id,px:free});
    }
    return {masks,items,unlinked:0};
  }
  return {apply,edge,weeds,potatoes,evidence,reviewField,rescore};
})();
if(typeof module!=='undefined'&&module.exports)module.exports=Detail;
