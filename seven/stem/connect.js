/* Visible attachment estimates in the analysis raster. All returned points
   are constrained to the corresponding predicted plant or leaf. */
(function(scope){
'use strict';
const sq=x=>x*x;
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const xy=(i,w)=>[i%w,Math.floor(i/w)];
const blend=(a,b,f)=>[a[0]*(1-f)+b[0]*f,a[1]*(1-f)+b[1]*f];
const limit=x=>Math.max(-125,Math.min(125,x));
const sigmoid=x=>1/(1+Math.exp(-x));
function pixels(group){
  const indices=group.list.map(()=>[]);
  for(let i=0;i<group.ids.length;i++)if(group.ids[i])indices[group.ids[i]-1].push(i);
  return indices;
}
function center(indices,w){
  let x=0,y=0;
  for(const i of indices){x+=i%w;y+=i/w|0;}
  return [x/indices.length,y/indices.length];
}
function nearest(indices,w,pt){
  let best=Infinity,at=-1;
  for(const i of indices){
    const d=sq(i%w-pt[0])+sq((i/w|0)-pt[1]);
    if(d<best){best=d;at=i;}
  }
  if(at<0)throw Error('Empty instance');
  return xy(at,w);
}
// Pool learned offsets by instance, then reduce the influence of distant votes.
function vote(indices,w,maps,k){
  let pos=null;
  for(let round=0;round<2;round++){
    let sx=0,sy=0,mass=0;
    for(const i of indices){
      const x=i%w+limit(maps[k][i]*64),y=(i/w|0)+limit(maps[k+1][i]*64);
      const q=.25+.75*sigmoid(maps[k===2?1:0][i]);
      const weight=q*(pos?1/(1+(sq(x-pos[0])+sq(y-pos[1]))/(16+.08*indices.length)):1);
      sx+=x*weight;sy+=y*weight;mass+=weight;
    }
    pos=[sx/mass,sy/mass];
  }
  return pos;
}
function junction(indices,w,maps,mode){
  if(mode==='geometry')return nearest(indices,w,center(indices,w));
  const v=vote(indices,w,maps,4);
  if(mode==='vectors')return nearest(indices,w,v);
  let mx=-Infinity,at=-1;
  const r=5+Math.sqrt(indices.length)*.62;
  for(const i of indices){
    const d=sq(i%w-v[0])+sq((i/w|0)-v[1]);
    const score=sigmoid(maps[6][i])-.24*d/(r*r);
    if(score>mx){mx=score;at=i;}
  }
  const peak=xy(at,w);
  return mode==='peak'?peak:nearest(indices,w,blend(v,peak,.68));
}
function trace(plants,leaves,w,maps,mode='blend'){
  const pp=pixels(plants),ll=pixels(leaves);
  for(const [j,obj] of plants.list.entries())obj.junction=junction(pp[j],w,maps,mode);
  for(const [j,obj] of leaves.list.entries()){
    const hub=plants.list[obj.parent-1].junction;
    const pos=center(ll[j],w);
    const v=mode==='geometry'?hub:vote(ll[j],w,maps,2);
    obj.base=nearest(ll[j],w,mode==='blend'?blend(v,hub,.35):v);
    obj.interior=nearest(ll[j],w,pos);
    obj.junction=hub;
    obj.gapPx=Math.round(100*dist(obj.base,hub))/100;
  }
  return {plants,leaves};
}

// Optional second stage, evaluated independently of localization. A fragment
// can merge only with a larger plant of its own class, never via another fragment.
function reunite(plants,maps,w,strength){
  if(!strength)return plants;
  const parts=pixels(plants);
  const items=plants.list.map((o,j)=>({...o,pos:vote(parts[j],w,maps,4),xy:center(parts[j],w)}));
  const roots=new Uint16Array(items.length+1),kept=[];
  for(const p of items.sort((a,b)=>b.area-a.area)){
    let best=1,pick;
    for(const q of kept){
      if(p.cls!==q.cls||p.area>q.area*.62)continue;
      const span=Math.sqrt(q.area);
      const ratio=dist(p.pos,q.pos)/((3+.23*span)*strength);
      if(ratio<best&&dist(p.xy,q.xy)<2*span+10&&dist(p.pos,q.xy)<span+.9*Math.sqrt(p.area)){
        pick=q;best=ratio;
      }
    }
    if(!pick){pick=p;kept.push(p);}
    roots[p.id]=pick.id;
  }
  const remap=new Uint16Array(roots.length),list=[];
  for(const o of plants.list)if(roots[o.id]===o.id){
    remap[o.id]=list.length+1;
    list.push({...o,box:o.box.slice(),id:list.length+1});
  }
  for(const p of plants.list)if(roots[p.id]!==p.id){
    const q=list[remap[roots[p.id]]-1];
    q.score=(q.score*q.area+p.score*p.area)/(q.area+p.area);q.area+=p.area;
    for(const k of [0,1]){
      q.box[k]=Math.min(q.box[k],p.box[k]);q.box[k+2]=Math.max(q.box[k+2],p.box[k+2]);
    }
  }
  return {semantic:plants.semantic,list,ids:plants.ids.map(id=>remap[roots[id]])};
}
const api={trace,reunite};
if(typeof module!=='undefined'&&module.exports)module.exports=api;
else scope.StemConnect=api;
})(globalThis);
