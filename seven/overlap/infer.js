/* Optional local averaging of center votes. Strong predicted seams inhibit
   transfer between adjacent blades. The original plant partition is fixed. */
(function(scope){
'use strict';
const detail=typeof module!=='undefined'&&module.exports?require('../detail/infer.js'):scope.SevenDetail;

function smooth(points,w,h,index){
  for(let k=0;k<points.length;k++)index[points[k][0]]=k+1;
  const filtered=points.map(p=>{
    const [i,x,y,dx,dy,fg,seam]=p;
    const u=x+dx,v=y+dy;
    let a=0,b=0,total=1;
    const visit=j=>{
      const k=index[j]-1;
      if(k<0)return;
      const [,r,s,ddx,ddy,f,t]=points[k];
      const du=r+ddx-u,dv=s+ddy-v;
      const weight=(1-Math.max(seam,t))**2*f/(1+(du*du+dv*dv)/196);
      total+=weight;a+=weight*du;b+=weight*dv;
    };
    if(i%w)visit(i-1);
    if(i%w<w-1)visit(i+1);
    if(i>=w)visit(i-w);
    if(i<w*(h-1))visit(i+w);
    return [i,x,y,dx+a/total,dy+b/total,fg,seam];
  });
  for(const p of points)index[p[0]]=0;
  return filtered;
}
function separate(field,features,w,h,config){
  const index=config.smooth?new Int32Array(w*h):null;
  const ready=features.map(p=>{
    const points=p.points.filter(v=>v[5]>=config.trim);
    return {...p,points:index?smooth(points,w,h,index):points};
  });
  return detail.decode(field,ready,w,h,config);
}
const api={separate,smooth};
if(typeof module!=='undefined'&&module.exports)module.exports=api;
else scope.SevenOverlap=api;
})(globalThis);
