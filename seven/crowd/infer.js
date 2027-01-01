/* Fully automatic local proposal refinement. No reference labels or boxes. */
(function(scope){
'use strict';
const rotate=typeof module!=='undefined'&&module.exports?require('../association/infer.js'):scope.SevenParent;
const detail=typeof module!=='undefined'&&module.exports?require('../detail/infer.js'):scope.SevenDetail;
const side=128,mid=63.5;
const clip=(x,l,h)=>Math.max(l,Math.min(x,h));
function sample(m,x,y){
  const i=side*(y|0)+(x|0),a=x-(x|0),b=y-(y|0);
  return ((1-a)*m[i]+a*m[i+1])*(1-b)+((1-a)*m[i+side]+a*m[i+1+side])*b;
}
function patch(img,w,h,field,p,span=80){
  const [l,t,r,b]=p.box,cx=(l+r-1)*.5,cy=(t+b-1)*.5;
  const scale=span/Math.max(r-l,b-t),stride=img.length/(w*h);
  const rgba=new Uint8Array(4*side*side);
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=(x-mid)/scale+cx,v=(y-mid)/scale+cy;
    const i=Math.round(u),j=Math.round(v);
    const prior=i>=0&&j>=0&&i<w&&j<h&&field.ids[j*w+i]===p.id;
    const a=clip(u,0,w-1),d=clip(v,0,h-1);
    const x0=a|0,y0=d|0,x1=Math.min(w-1,x0+1),y1=Math.min(h-1,y0+1);
    const fx=a-x0,fy=d-y0;
    for(let k=0;k<3;k++){
      const lo=img[stride*(y0*w+x0)+k]*(1-fx)+img[stride*(y0*w+x1)+k]*fx;
      const hi=img[stride*(y1*w+x0)+k]*(1-fx)+img[stride*(y1*w+x1)+k]*fx;
      const z=lo*(1-fy)+hi*fy;
      rgba[4*(y*side+x)+k]=Math.round(k===2?(prior?128:0)+127*z/255:z);
    }
  }
  return {rgba,cx,cy,scale};
}
function candidates(net,img,w,h,field,passes=1,span=80){
  const out=[];
  const selected=field.list.filter(p=>p.area>=90).sort((a,b)=>b.area-a.area||a.id-b.id).slice(0,64);
  for(const p of selected){
    const {rgba,cx,cy,scale}=patch(img,w,h,field,p,span);
    const maps=rotate.predict(net,rgba,side,side,passes);
    const r=62.9/scale;
    const left=Math.max(0,Math.ceil(cx-r)),top=Math.max(0,Math.ceil(cy-r));
    const right=Math.min(w,Math.floor(cx+r)+1),bottom=Math.min(h,Math.floor(cy+r)+1);
    const prob=new Float32Array((right-left)*(bottom-top));
    let hit=0,n=0;
    for(let y=top,k=0;y<bottom;y++)for(let x=left;x<right;x++,k++){
      const a=(x-cx)*scale+mid,b=(y-cy)*scale+mid;
      const v=sample(maps[p.cls],a,b);
      const q=1/(1+Math.exp(sample(maps[0],a,b)-v)+Math.exp(sample(maps[3-p.cls],a,b)-v));
      prob[k]=q;
      if(q>=.5){n++;if(field.ids[y*w+x]===p.id)hit++;}
    }
    if(hit>=.42*p.area&&hit>=.35*n)out.push({id:p.id,prob,left,top,right,bottom});
  }
  return out;
}
function repair(field,offers,w,h,cfg){
  if(!cfg||!cfg.min)return field;
  const ids=field.ids.slice(),semantic=field.semantic.slice();
  const active=new Uint8Array(field.list.length+1),conf=new Float32Array(w*h);
  for(const c of offers)if(field.list[c.id-1].area>=cfg.min)active[c.id]=1;
  for(let i=0;i<ids.length;i++)if(active[ids[i]])ids[i]=0;
  for(const {id,prob,left,top,right,bottom} of offers)if(active[id]){
    for(let y=top,k=0;y<bottom;y++)for(let x=left;x<right;x++,k++){
      const i=y*w+x,prev=field.ids[i];
      if(prev&&!active[prev])continue;
      const value=prob[k]+(id===prev?cfg.keep:0);
      if(value>=cfg.cut&&value>conf[i]){conf[i]=value;ids[i]=id;}
    }
  }
  // If competition would erase a plant, preserve the original partition
  // for that plant and return contested pixels to their initial owners.
  const protectedIds=new Uint8Array(active.length);
  for(;;){
    const areas=new Uint32Array(active.length);
    for(const id of ids)areas[id]++;
    let any=false;
    for(const p of field.list)if(active[p.id]&&!protectedIds[p.id]&&areas[p.id]<.32*p.area){
      protectedIds[p.id]=1;any=true;
    }
    if(!any)break;
    for(let i=0;i<ids.length;i++)if(protectedIds[ids[i]]||protectedIds[field.ids[i]])ids[i]=field.ids[i];
  }
  const list=field.list.map(p=>({...p,area:0,box:[w,h,0,0]}));
  for(let i=0;i<ids.length;i++){
    const id=ids[i];
    if(!id){if(field.ids[i])semantic[i]=0;continue;}
    const p=list[id-1],box=p.box,x=i%w,y=i/w|0;
    p.area++;semantic[i]=p.cls;
    box[0]=Math.min(box[0],x);box[1]=Math.min(box[1],y);
    box[2]=Math.max(box[2],x+1);box[3]=Math.max(box[3],y+1);
  }
  return {list,ids,semantic};
}
function separate(field,features,w,h,leaf){
  const cfg={passes:1,cut:leaf.cut,radius:8,refine:leaf.refine,shift:leaf.refine?.94:.82};
  if(leaf.trim){
    features=features.map(p=>({...p,points:p.points.filter(v=>v[5]>=leaf.trim)}));
  }
  return detail.decode(field,features,w,h,cfg);
}
const api={patch,candidates,repair,separate};
if(typeof module!=='undefined'&&module.exports)module.exports=api;
else scope.SevenCrowd=api;
})(globalThis);
