/* Predict plant ownership from one or more orientations. The same code runs
   in the browser worker and in the paired evaluation in Node. */
(function(scope) {
  'use strict';
  const decoder=typeof module!=='undefined'&&module.exports?require('../decode.js'):scope.SevenDecode;
  const near=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
  const own=(input,count=7)=>input.slice(0,count).map(m=>m.slice());

  // Average raw logits and displacements in the input coordinate system.
  // The sequence uses 0, 180, 90 and 270 degrees. Pairs are half-turns.
  function predict(net,image,w,h,passes=1,save){
    if(![1,2,4].includes(passes))throw Error('Use 1, 2 or 4 passes');
    const n=w*h,c=image.length/n;
    const sum=net.run(image,w,h);
    if(save)save(1,own(sum));
    if(passes===1)return sum;
    const tmp=new Uint8Array(image.length),perm=new Int32Array(n);
    for(let k=1;k<passes;k++){
      for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++){
        const j=perm[i]=k===1?n-1-i:k===2?x*h+(h-1-y):(w-1-x)*h+y;
        for(let a=0;a<c;a++)tmp[j*c+a]=image[i*c+a];
      }
      const m=net.run(tmp,k===1?w:h,k===1?h:w);
      for(const a of [0,1,2,3,6])for(let i=0;i<n;i++)sum[a][i]+=m[a][perm[i]];
      for(let i=0;i<n;i++){
        const j=perm[i],dx=m[4][j],dy=m[5][j];
        sum[4][i]+=k===1?-dx:k===2?dy:-dy;
        sum[5][i]+=k===1?-dy:k===2?-dx:dx;
      }
      if(k===1&&save)save(2,own(sum).map(m=>m.map(x=>x*.5)));
    }
    for(const plane of sum)for(let i=0;i<n;i++)plane[i]/=passes;
    if(passes===4&&save)save(4,sum);
    return sum;
  }

  // Group disconnected pieces only when they vote for nearly the same
  // parent center. Do not cascade unions through a chain of small pieces.
  function rejoin(field,maps,w,h,strength){
    const {list,ids}=field;
    const stats=list.map(p=>({x:0,y:0,ix:0,iy:0,mass:0,id:p.id,cls:p.cls,area:p.area,box:p.box}));
    for(let i=0;i<ids.length;i++){
      const id=ids[i];if(!id)continue;
      const p=stats[id-1],m=1/(1+Math.exp(maps[6][i])),x=i%w,y=i/w|0;
      const weight=.25+.75*m;
      p.x+=weight*(x+Math.max(-120,Math.min(120,maps[4][i]*64)));
      p.y+=weight*(y+Math.max(-120,Math.min(120,maps[5][i]*64)));
      p.mass+=weight;p.ix+=x;p.iy+=y;
    }
    for(const p of stats){p.x/=p.mass;p.y/=p.mass;p.ix/=p.area;p.iy/=p.area;}
    const order=stats.slice().sort((a,b)=>b.area-a.area);
    const roots=new Uint16Array(list.length+1),anchors=[];
    for(const p of order){
      let best=1,winner=null;
      for(const q of anchors){
        if(p.cls!==q.cls)continue;
        const radius=Math.min(32,3+Math.sqrt(q.area)*.30)*(Array.isArray(strength)?strength[p.cls-1]:strength);
        const d=near(p,q);
        if(d>radius)continue;
        const between=Math.hypot(p.ix-q.ix,p.iy-q.iy);
        if(between>12+Math.sqrt(q.area)*2.1)continue;
        const ratio=d/radius;
        if(ratio<best){best=ratio;winner=q;}
      }
      if(!winner){anchors.push(p);winner=p;}
      roots[p.id]=winner.id;
    }
    const remap=new Uint16Array(list.length+1),result=[];
    for(const o of list)if(roots[o.id]===o.id){
      remap[o.id]=result.length+1;
      result.push({...o,id:remap[o.id],box:o.box.slice()});
    }
    for(const o of list)if(roots[o.id]!==o.id){
      const p=result[remap[roots[o.id]]-1];
      p.score=(o.score*o.area+p.score*p.area)/(p.area+o.area);
      p.area+=o.area;
      for(const j of [0,1]){p.box[j]=Math.min(p.box[j],o.box[j]);p.box[j+2]=Math.max(p.box[j+2],o.box[j+2]);}
    }
    for(let i=0;i<ids.length;i++)ids[i]=remap[roots[ids[i]]];
    return {list:result,ids,semantic:field.semantic};
  }

  const settings={
    original:{},
    votes:{shift:1,factor:.045},
    fine:{shift:1,factor:.045,center:.42,radius:5},
    sparse:{shift:1,factor:.045,center:.59,radius:9},
    join:{shift:1,factor:.045,rejoin:1},
    splitJoin:{shift:1,factor:.045,center:.42,radius:5,rejoin:1},
    broadJoin:{shift:1,factor:.045,center:.42,radius:5,rejoin:1.55}
  };
  function group(maps,w,h,method){
    const s=settings[method];
    if(!s)throw Error('Unknown grouping method');
    const field=decoder.decode(maps,w,h,'field',s);
    return s.rejoin?rejoin(field,maps,w,h,s.rejoin):field;
  }
  const api={predict,group,settings,rejoin};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  else scope.SevenParent=api;
})(globalThis);
