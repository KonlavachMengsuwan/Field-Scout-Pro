/* Per-plant leaf inference. Shared by the offline evaluation and browser. */
(function(scope){
'use strict';
const rot=typeof module!=='undefined'&&module.exports?require('../association/infer.js'):scope.SevenParent;
const sigmoid=x=>1/(1+Math.exp(-x));
const clip=(x,l,h)=>Math.max(l,Math.min(x,h));
const sq=x=>x*x;
const side=96,mid=47.5;
function crop(img,w,h,field,p,span=76){
  const [l,t,r,b]=p.box;
  const scale=span/Math.max(r-l,b-t),cx=(l+r-1)*.5,cy=(t+b-1)*.5;
  const rgba=new Uint8Array(side*side*4).fill(16),stride=img.length/(w*h);
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=(x-mid)/scale+cx,v=(y-mid)/scale+cy;
    const i=Math.round(u),j=Math.round(v);
    if(i<0||j<0||i>=w||j>=h||field.ids[j*w+i]!==p.id)continue;
    const a=clip(u,0,w-1),d=clip(v,0,h-1);
    const x0=a|0,y0=d|0,x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1);
    const fx=a-x0,fy=d-y0;
    for(let k=0;k<3;k++){
      const lo=img[stride*(y0*w+x0)+k]*(1-fx)+img[stride*(y0*w+x1)+k]*fx;
      const hi=img[stride*(y1*w+x0)+k]*(1-fx)+img[stride*(y1*w+x1)+k]*fx;
      rgba[4*(y*side+x)+k]=Math.round(lo*(1-fy)+hi*fy);
    }
  }
  return {rgba,cx,cy,scale};
}
function sample(plane,x,y){
  const i=(y|0)*side+(x|0),a=x-(x|0),b=y-(y|0);
  return ((1-a)*plane[i]+a*plane[i+1])*(1-b)+((1-a)*plane[i+side]+a*plane[i+side+1])*b;
}
function describe(p,indices,w,patch,maps){
  const {cx,cy,scale}=patch;
  const [bg,a,b,heat,dx,dy,seam]=maps;
  const peaks=[];
  for(let y=2;y<side-2;y++)for(let x=2;x<side-2;x++){
    const i=y*side+x,v=heat[i];
    if(v< -2.95)continue;
    let ok=true;
    for(let t=-2;t<=2&&ok;t++)for(let s=-2;s<=2;s++){
      const j=i+t*side+s;
      if(heat[j]>v||(heat[j]===v&&j<i)){ok=false;break;}
    }
    if(ok)peaks.push([x,y,sigmoid(v)]);
  }
  peaks.sort((a,b)=>b[2]-a[2]);
  const points=indices.map(i=>{
    const x=(i%w-cx)*scale+mid,y=((i/w|0)-cy)*scale+mid;
    const u=sample(a,x,y),v=sample(b,x,y);
    const score=sigmoid(Math.max(u,v)+Math.log1p(Math.exp(-Math.abs(u-v)))-sample(bg,x,y));
    return [i,x,y,clip(32*sample(dx,x,y),-48,48),clip(32*sample(dy,x,y),-48,48),
      score,sigmoid(sample(seam,x,y))];
  });
  return {id:p.id,peaks:peaks.slice(0,48),points};
}
// A fixed budget bounds run time in very dense scenes. No fabricated masks
// for plants that fall outside that budget.
function predict(net,img,w,h,field,passes=1,only=null,largeSpan=76){
  const indices=field.list.map(()=>[]);
  for(let i=0;i<field.ids.length;i++)if(field.ids[i])indices[field.ids[i]-1].push(i);
  const items=field.list.slice().sort((a,b)=>b.area-a.area||a.id-b.id).slice(0,320);
  const features=[];
  for(const p of items){
    if(only&&!only.has(p.id))continue;
    const patch=crop(img,w,h,field,p,p.area>=400?largeSpan:76);
    const maps=rot.predict(net,patch.rgba,side,side,passes);
    features.push(describe(p,indices[p.id-1],w,patch,maps));
  }
  return features.sort((a,b)=>a.id-b.id);
}
function decode(field,features,w,h,config){
  const {cut,radius,shift,refine}=config;
  const ids=new Uint16Array(w*h),list=[];
  for(const {id,peaks,points} of features){
    const p=field.list[id-1];
    if(!peaks.length||peaks[0][2]<.15)continue;
    const seeds=[];
    for(const [x,y,prob] of peaks){
      if(seeds.length&&(prob<cut||seeds.length>=Math.min(14,Math.max(1,p.area/7|0))))break;
      if(seeds.every(q=>sq(q.x-x)+sq(q.y-y)>=radius*radius))seeds.push({x,y});
    }
    const min=Math.max(5,Math.round(.016*p.area));
    const owner=new Uint8Array(points.length);
    // Pool predicted displacements. Pixels on a seam have less influence
    // on center refinement but retain a single visible mask assignment.
    function assign(){
      for(const q of seeds){q.n=q.u=q.v=q.mass=0;}
      for(let j=0;j<points.length;j++){
        const [,x,y,dx,dy,fg,border]=points[j];
        const u=x+shift*dx,v=y+shift*dy;
        let best=Infinity,at=0;
        for(let k=0;k<seeds.length;k++){
          const q=seeds[k];
          const cost=sq(u-q.x)+sq(v-q.y);
          if(cost<best){best=cost;at=k;}
        }
        owner[j]=at;
        const q=seeds[at],weight=(.25+.75*fg)*(1-.8*border);
        q.n++;q.mass+=weight;q.u+=weight*(x+dx);q.v+=weight*(y+dy);
      }
    }
    assign();
    if(refine&&seeds.length>1){
      for(const q of seeds)if(q.mass>0){
        q.x=.35*q.x+.65*q.u/q.mass;q.y=.35*q.y+.65*q.v/q.mass;
      }
      assign();
    }
    if(seeds.some(q=>q.n<min)&&seeds.length>1){
      const large=seeds.filter(q=>q.n>=min);
      if(!large.length)large.push(seeds.slice().sort((a,b)=>b.n-a.n)[0]);
      seeds.splice(0,seeds.length,...large);
      assign();
    }
    for(const q of seeds)if(q.n&&list.length<65534){
      q.part={id:list.length+1,cls:p.cls,parent:id,box:[w,h,0,0],area:q.n,score:0};
      list.push(q.part);
    }
    for(let j=0;j<points.length;j++){
      const [i,,,,,fg]=points[j],q=seeds[owner[j]].part;
      if(!q)continue;
      ids[i]=q.id;
      const b=q.box,x=i%w,y=i/w|0;
      b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);
      b[2]=Math.max(b[2],x+1);b[3]=Math.max(b[3],y+1);
      q.score+=fg/q.area;
    }
  }
  return {ids,list};
}
// An optional rough box specifies ONE plant. Mark box membership in
// the high bit of the blue channel, preserving the red and green bands.
function isolate(net,img,w,h,box,cfg){
  const [l,t,r,b]=box;
  if(![l,t,r,b].every(Number.isInteger)||l<0||t<0||r>w||b>h||l>=r||t>=b)throw Error('Invalid box');
  const cx=(l+r-1)*.5,cy=(t+b-1)*.5,scale=72/Math.max(r-l,b-t);
  const rgba=new Uint8Array(4*side*side),stride=img.length/(w*h);
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=(x-mid)/scale+cx,v=(y-mid)/scale+cy;
    const a=clip(u,0,w-1),d=clip(v,0,h-1);
    const x0=a|0,y0=d|0,x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1);
    const fx=a-x0,fy=d-y0;
    const inside=u>=l-.5&&u<r-.5&&v>=t-.5&&v<b-.5;
    for(let k=0;k<3;k++){
      const left=img[stride*(y0*w+x0)+k]*(1-fx)+img[stride*(y0*w+x1)+k]*fx;
      const right=img[stride*(y1*w+x0)+k]*(1-fx)+img[stride*(y1*w+x1)+k]*fx;
      const value=left*(1-fy)+right*fy;
      rgba[4*(y*side+x)+k]=Math.round(k===2?(inside?128:0)+value*127/255:value);
    }
  }
  const [bg,maize,weed]=rot.predict(net,rgba,side,side,cfg.passes);
  const ids=new Uint16Array(w*h),semantic=new Uint8Array(w*h),list=[];
  let score=0,area=0,clsVote=0;
  const bounds=[w,h,0,0];
  const padX=Math.ceil(.14*(r-l)),padY=Math.ceil(.14*(b-t));
  for(let y=Math.max(0,t-padY);y<Math.min(h,b+padY);y++){
    for(let x=Math.max(0,l-padX);x<Math.min(w,r+padX);x++){
      const u=(x-cx)*scale+mid,v=(y-cy)*scale+mid;
      if(u<0||u>=side-1||v<0||v>=side-1)continue;
      const a=sample(maize,u,v),d=sample(weed,u,v);
      const prob=sigmoid(Math.max(a,d)+Math.log1p(Math.exp(-Math.abs(a-d)))-sample(bg,u,v));
      if(prob<cfg.cut)continue;
      ids[y*w+x]=1;area++;score+=prob;clsVote+=a-d;
      bounds[0]=Math.min(bounds[0],x);bounds[1]=Math.min(bounds[1],y);
      bounds[2]=Math.max(bounds[2],x+1);bounds[3]=Math.max(bounds[3],y+1);
    }
  }
  if(area>=10){
    const cls=clsVote>=0?1:2;
    list.push({id:1,area,score:score/area,cls,box:bounds});
    for(let j=0;j<ids.length;j++)if(ids[j])semantic[j]=cls;
  }else ids.fill(0);
  return {ids,list,semantic};
}
const api={crop,predict,decode,isolate};
if(typeof module!=='undefined'&&module.exports)module.exports=api;
else scope.SevenDetail=api;
})(globalThis);
