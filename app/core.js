/* Field Scout Pro | deterministic postprocessing shared by evaluation and the browser. */
const ScoutCore = (() => {
  'use strict';
  const dim=704, minScore=.08;
  function geometry(w,h,d=dim){
    const scale=d/Math.max(w,h);
    const nw=Math.max(1,Math.round(w*scale)),nh=Math.max(1,Math.round(h*scale));
    return {w,h,nw,nh,x0:(d-nw)>>1,y0:(d-nh)>>1,dx:nw/w,dy:nh/h};
  }
  function iou(a,b) {
    const w=Math.min(a.r,b.r)-Math.max(a.l,b.l), h=Math.min(a.b,b.b)-Math.max(a.t,b.t);
    return w<=0||h<=0?0:w*h/(a.area+b.area-w*h);
  }
  function filter(outs,nc,dense=false){
    const {data:v,dims}=outs;
    if(dims[1]!==36+nc)throw Error('Unexpected prediction channels.');
    const n=dims[2],list=[];
    for(let i=0;i<n;i++){
      let beet=v[4*n+i],other=nc===2?v[5*n+i]:0;
      if(nc===9){
        for(let k=1;k<8;k++)beet=Math.max(beet,v[(4+k)*n+i]);
        if(beet<v[12*n+i])continue;
      }
      const score=Math.max(beet,other);
      if(!(score>=minScore))continue;
      const x=v[i],y=v[i+n],w=v[i+2*n],h=v[i+3*n];
      if(!(w>0 && h>0))continue;
      list.push({i,score,weed:other>beet,l:x-w/2,t:y-h/2,r:x+w/2,b:y+h/2,area:w*h});
    }
    const kept=[];
    list.sort((a,b)=>b.score-a.score);
    for(const c of list){
      if(kept.some(d=>iou(c,d)>(dense ? .74 : nc===9 ? .53 : nc===2 ? .55 : .60)))continue;
      c.coef=Float32Array.from({length:32},(_,k)=>v[(4+nc+k)*n+c.i]);
      if(nc===9)c.vector=Array.from({length:8},(_,k)=>v[(4+k)*n+c.i]);
      kept.push(c);
      if(kept.length===(nc===2?300:500))break;
    }
    return kept;
  }
  // Evaluate prototype masks only in the candidate rectangle and resample pixel centers.
  function project(c,m,g,S){
    const plane=S*S;
    const {w,h,dx,dy,x0,y0}=g;
    const x1=Math.max(0,Math.round((c.l-x0)/dx)),x2=Math.min(w,Math.round((c.r-x0)/dx));
    const y1=Math.max(0,Math.round((c.t-y0)/dy)),y2=Math.min(h,Math.round((c.b-y0)/dy));
    if(x2<=x1||y2<=y1)return null;
    const sx=Math.max(0,Math.floor(c.l/4-.5)),sy=Math.max(0,Math.floor(c.t/4-.5));
    const ex=Math.min(S,Math.ceil(c.r/4+.5)),ey=Math.min(S,Math.ceil(c.b/4+.5));
    const stride=ex-sx+1,rows=ey-sy+1,patch=new Float32Array(stride*rows);
    for(let k=0;k<32;k++){
      const a=c.coef[k];
      for(let y=sy;y<=ey;y++){
        let ix=plane*k+Math.min(S-1,y)*S+sx;
        let j=(y-sy)*stride;
        for(let x=sx;x<ex;x++)patch[j++]+=a*m[ix++];
        patch[j]+=a*m[ex===S?ix-1:ix];
      }
    }
    const values=new Int8Array((x2-x1)*(y2-y1));
    let j=0;
    for(let y=y1;y<y2;y++){
      const cy=Math.max(0,(y0+(y+.5)*dy)/4-.5-sy),iy=cy|0,fy=cy-iy;
      for(let x=x1;x<x2;x++){
        const cx=Math.max(0,(x0+(x+.5)*dx)/4-.5-sx),ix=cx|0,fx=cx-ix;
        const k=iy*stride+ix;
        const upper=patch[k]*(1-fx)+patch[k+1]*fx,lower=patch[k+stride]*(1-fx)+patch[k+stride+1]*fx;
        const z=upper*(1-fy)+lower*fy;
        values[j++]=Math.max(-127,Math.min(127,Math.round(z*16)));
      }
    }
    return {score:c.score,weed:c.weed,x1,x2,y1,y2,values,...(c.vector?{cropDetector:true,vector:c.vector}:{})};
  }
  function prepare(output,proto,nc,g,dense=false){
    const S=Math.sqrt(proto.length/32);
    if(!Number.isInteger(S) || S*4!==(g.D||Math.max(g.nw,g.nh)))throw Error('Unexpected segmentation resolution.');
    const all=filter(output,nc,dense).map(c=>project(c,proto,g,S)).filter(Boolean);
    if(!dense)return all;
    // Above the normal IoU limit two boxes can be two distinct plants. Compare their mask support.
    const distinct=[];
    function nearlySame(a,b){
      const x=Math.max(a.x1,b.x1),y=Math.max(a.y1,b.y1),r=Math.min(a.x2,b.x2),t=Math.min(a.y2,b.y2);
      if(r<=x||t<=y)return false;
      const aw=a.x2-a.x1,bw=b.x2-b.x1;
      const common=(r-x)*(t-y);
      if(common/(aw*(a.y2-a.y1)+bw*(b.y2-b.y1)-common)<.32)return false;
      const positive=q=>q.npos??(q.npos=q.values.reduce((n,x)=>n+(x>=-3),0));
      let shared=0;
      for(let j=y;j<t;j++){
        let ka=(j-a.y1)*aw+x-a.x1,kb=(j-b.y1)*bw+x-b.x1;
        for(let i=x;i<r;i++,ka++,kb++)if(a.values[ka]>=-3&&b.values[kb]>=-3)shared++;
      }
      const A=positive(a),B=positive(b);
      return shared>.50*(A+B-shared)||shared>.83*Math.min(A,B);
    }
    for(const c of all)if(!distinct.some(d=>nearlySame(c,d)))distinct.push(c);
    return distinct;
  }
  // Fusion adjusts the edge of a predicted plant. It cannot create new instances.
  function edgeMask(logits,w,h){
    const g=geometry(w,h,1024),out=new Int8Array(w*h);
    for(let y=0;y<h;y++){
      const iy=Math.min(1023,g.y0+Math.floor((y+.5)*g.dy));
      for(let x=0;x<w;x++){
        const ix=Math.min(1023,g.x0+Math.floor((x+.5)*g.dx));
        out[y*w+x]=Math.min(127,Math.max(-127,Math.round(logits[iy*1024+ix]*16)));
      }
    }
    return out;
  }
  function layer(dets,w,h,threshold,fg,settings,parent=null,blind=false){
    const masks=new Uint16Array(w*h),strength=new Uint16Array(w*h);
    // Keep detector admission and mask competition independent of crop verification.
    const active=settings.fused?dets:dets.filter(q=>q.score>=((q.priorWeed??q.weed) ? (settings.weedThreshold??threshold) : threshold));
    const frozen=settings.lockWeeds;
    if(frozen){
      const remap=new Uint16Array(frozen.items.length+1);
      let k=0;
      for(const q of frozen.items)if(q.weed)remap[q.id]=++k;
      for(let i=0;i<strength.length;i++){
        const id=remap[frozen.masks[i]];
        if(id){strength[i]=65535;masks[i]=id}
      }
    }
    const {offset,weight,bias,limit}=settings;
    const logitCut=16*offset,shift=16*bias,bound=16*limit;
    for(let i=0;i<active.length;i++){
      const c=active[i],score=c.score*10000;
      if(frozen&&c.weed)continue;
      let j=0;
      for(let y=c.y1;y<c.y2;y++){
        let k=y*w+c.x1;
        for(let x=c.x1;x<c.x2;x++,k++){
          const z=c.values[j++];
          if(z<logitCut-bound)continue;
          const fine=c.cropDetector?0:fg && weight?Math.max(-bound,Math.min(bound,(fg[k]-shift)*weight)):0;
          if(z+fine<(c.cropDetector?-3:logitCut))continue;
          const s=Math.floor(score/(1+Math.exp(-z/16)));
          if(s>strength[k]){strength[k]=s;masks[k]=i+1}
        }
      }
    }
    const items=[];
    const minArea=Math.max(2,Math.round(4*w*h/(dim*dim)));
    const hits=parent?new Uint32Array(parent.items.length+1):null;
    let unlinked=0;
    for(let i=0;i<active.length;i++){
      const c=active[i],orig=i+1,id=items.length+1;
      let area=0,owner=0;
      if(hits)hits.fill(0);
      for(let y=c.y1;y<c.y2;y++){
        let k=y*w+c.x1;
        for(let x=c.x1;x<c.x2;x++,k++){
          if(masks[k]!==orig)continue;
          area++;
          if(hits)hits[parent.masks[k]]++;
        }
      }
      if(!area)continue;
      if(hits){
        let max=0;
        for(let a=1;a<hits.length;a++){
          if(hits[a]>max&&(blind || (!parent.items[a-1].weed&&!parent.items[a-1].otherCrop))){max=hits[a];owner=a}
        }
        if(max<.45*area || max<minArea)owner=0;
      }
      let px=0,x1=w,y1=h,x2=0,y2=0;
      for(let y=c.y1;y<c.y2;y++){
        let k=y*w+c.x1;
        for(let x=c.x1;x<c.x2;x++,k++){
          if(masks[k]!==orig)continue;
          if(area<minArea || (owner&&parent.masks[k]!==owner)){masks[k]=0;continue}
          masks[k]=id;px++;
          if(x<x1)x1=x;if(x>=x2)x2=x+1;if(y<y1)y1=y;if(y>=y2)y2=y+1;
        }
      }
      if(!px)continue;
      const obj={id,score:c.score,px,box:[x1,y1,x2,y2]};
      if(parent){
        obj.parent=owner;
        if(owner)parent.items[owner-1].leaves.push(id);
        else unlinked++;
      }else{
        obj.weed=c.weed;obj.leaves=[];obj.candidate=dets.indexOf(c);obj.species=c.weed?c.species||null:null;
        obj.otherCrop=!!c.otherCrop;obj.cropProbability=c.cropProbability;obj.priorWeed=c.cropDetector?undefined:(c.priorWeed??c.weed);
        obj.cropID=c.weed?null:c.cropID||null;obj.cropDetector=!!c.cropDetector;
        if(frozen&&!c.weed){
          obj.overlapModel=!!c.overlapModel;obj.extraCrop=!!c.extraCrop;
          if(c.outline)obj.box=c.outline;
        }
      }
      items.push(obj);
    }
    return {items,masks,unlinked};
  }
  const base={offset:0,weight:0,bias:0,limit:0};
  function decode(raw,pc,lc,blind=false,config={plant:base,leaf:base}){
    const {w,h,p,l,fg}=raw;
    const active=raw.special?ScoutMix.combine(p,raw.special,raw.mix,pc,config.plant.weedThreshold):p;
    let a=layer(active,w,h,pc,fg,raw.special?{...config.plant,fused:true}:config.plant||base);
    let previousCrops=null;
    if(raw.crowd){
      const keep=a.items.filter(p=>p.weed).map(p=>active[p.candidate]);
      const first=a.items.filter(p=>!p.weed).map(p=>({...active[p.candidate],box:p.box}));
      const combined=Overlap.select(first,raw.crowd,raw.overlapConfig,pc,keep);
      a=layer(keep.concat(combined),w,h,pc,fg,{...config.plant,fused:true,lockWeeds:a});
      previousCrops=a.items.filter(p=>!p.weed).length;
      if(raw.rows?.length){
        const pass=keep.concat(combined);
        const prior=a.items.filter(c=>!c.weed).map(c=>({...pass[c.candidate],box:c.box,outline:c.box,px:c.px}));
        const weeds=a.items.filter(c=>c.weed);
        const next=Rows.select(prior,raw.rows,weeds,raw.rowConfig,pc);
        if(next!==prior)a=layer(weeds.map(c=>pass[c.candidate]).concat(next),w,h,pc,fg,{...config.plant,fused:true,lockWeeds:a});
      }
      if(raw.detail){
        previousCrops=a.items.filter(c=>!c.weed).length;
        a=Detail.apply(a,raw,pc,config.plant.weedThreshold??.32);
      }
      const crops=a.items.filter(q=>!q.weed);
      for(const q of crops)q.nearbyCrop=crops.some(z=>q!==z&&Overlap.cover(q.box,z.box)>=.1);
    }
    const b=layer(l,w,h,lc,fg,config.leaf||base,a,blind);
    return {width:w,height:h,plants:a.masks,leaves:b.masks,plantList:a.items,previousCrops,leafList:b.items,unlinked:b.unlinked};
  }
  function decodeWeed(raw,lc,offset=0){
    const {w,h,l}=raw;
    const res=layer(l,w,h,lc,null,{...base,offset});
    return {width:w,height:h,leaves:res.masks,leafList:res.items};
  }
  return {dim,geometry,prepare,decode,decodeWeed,edgeMask};
})();
if(typeof module!=='undefined' && module.exports)module.exports=ScoutCore;
