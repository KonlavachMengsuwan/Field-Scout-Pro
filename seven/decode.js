/* Dense masks -> centers -> nonoverlapping instances, shared by browser and evaluator. */
(function(scope) {
  'use strict';
  const sigmoid=x=>1/(1+Math.exp(-x));
  const sq=x=>x*x;
  const clip=(v,l,h)=>Math.max(l,Math.min(v,h));
  const plant={prob:.55, min:14, center:.50, radius:7, shift:.84, factor:.24};
  const leaf={prob:.64, min:60, center:.49, radius:10, shift:.9, factor:.24};

  // A plateau contributes one peak. Project a background center (e.g. a plant
  // with a central occlusion) onto nearby foreground before grouping.
  function peaks(heat,labels,w,h,r,cut) {
    const out=[];
    const cutoff=Math.log(cut/(1-cut));
    for(let i=0;i<heat.length;i++){
      const v=heat[i];
      if(v<cutoff)continue;
      const x=i%w,y=i/w|0;
      let best=-1,dist=Infinity;
      let higher=false;
      for(let b=Math.max(0,y-r);b<=Math.min(h-1,y+r)&&!higher;b++)
        for(let a=Math.max(0,x-r);a<=Math.min(w-1,x+r);a++){
          const j=b*w+a,d=sq(a-x)+sq(b-y);
          if(d>r*r)continue;
          if(heat[j]>v||(j<i&&heat[j]===v)){higher=true;break;}
          if(labels[j]&&d<dist){best=j;dist=d;}
        }
      if(!higher&&best>=0)out.push({x,y,v,at:best});
    }
    return out.sort((a,b)=>b.v-a.v);
  }

  function build(maps,labels,conf,w,h,cfg,parents) {
    const [,,,heat,fx,fy,edge]=maps,N=w*h;
    const ids=new Uint16Array(N),list=[];
    const votes=peaks(heat,labels,w,h,cfg.radius,cfg.center);
    const centers=new Map();
    for(const peak of votes)if(!centers.has(peak.at))centers.set(peak.at,peak);
    const seen=new Uint8Array(N);
    const queue=new Int32Array(N);
    const owner=new Uint16Array(N);
    // Keep distinct touching objects apart, without treating every small
    // change in confidence as a new plant or leaf.
    for(let begin=0;begin<N;begin++) {
      if(!labels[begin]||seen[begin])continue;
      let count=1;
      queue[0]=begin;seen[begin]=1;
      const label=labels[begin],parent=parents?parents[begin]:0;
      const found=[];
      for(let k=0;k<count;k++){
        const i=queue[k],x=i%w,y=i/w|0;
        if(centers.has(i))found.push(centers.get(i));
        for(let b=Math.max(0,y-1);b<=Math.min(h-1,y+1);b++)
          for(let a=Math.max(0,x-1);a<=Math.min(w-1,x+1);a++){
            const j=b*w+a;
            if(seen[j]||labels[j]!==label||(parents&&parents[j]!==parent))continue;
            seen[j]=1;queue[count++]=j;
          }
      }
      if(count<cfg.min)continue;
      const seeds=[];
      for(const p of found.sort((a,b)=>b.v-a.v)){
        if(seeds.length>=Math.min(256,Math.floor(count/cfg.min)))break;
        const radius=cfg.radius+Math.min(cfg.radius*1.7,Math.sqrt(count/Math.max(1,found.length))*.23);
        if(!seeds.some(q=>sq(q.x-p.x)+sq(q.y-p.y)<sq(radius)))seeds.push(p);
      }
      if(!seeds.length)seeds.push({x:0,y:0});
      const parts=seeds.map(()=>({id:0,cls:label,area:0,score:0,box:[w,h,0,0],parent}));
      for(let k=0;k<count;k++){
        const i=queue[k],x=i%w,y=i/w|0;
        let winner=0;
        if(seeds.length>1){
          const dx=clip(fx[i]*64,-100,100),dy=clip(fy[i]*64,-100,100);
          const cx=x+dx*cfg.shift,cy=y+dy*cfg.shift;
          let best=Infinity;
          for(let s=0;s<seeds.length;s++){
            const p=seeds[s];
            const cost=sq(p.x-cx)+sq(p.y-cy)+cfg.factor*(sq(p.x-x)+sq(p.y-y));
            if(cost<best){best=cost;winner=s;}
          }
        }
        owner[k]=winner;
        const o=parts[winner],b=o.box;
        o.area++;o.score+=conf[i];
        if(x<b[0])b[0]=x;if(y<b[1])b[1]=y;
        if(x>=b[2])b[2]=x+1;if(y>=b[3])b[3]=y+1;
      }
      for(const part of parts){
        if(part.area<cfg.min||list.length>=65534)continue;
        part.id=list.length+1;
        part.score/=part.area;
        list.push(part);
      }
      for(let k=0;k<count;k++)ids[queue[k]]=parts[owner[k]].id;
    }
    return {ids,list};
  }

  function decode(maps,w,h,kind='field',overrides={}){
    const cfg={...(kind==='field'?plant:leaf),...overrides};
    const semantic=new Uint8Array(w*h),prob=new Float32Array(w*h);
    const [bg,a,b]=maps;
    for(let i=0;i<w*h;i++){
      const cls=a[i]>b[i]?1:2;
      const best=maps[cls][i];
      const p=1/(1+Math.exp(bg[i]-best)+Math.exp(maps[3-cls][i]-best));
      prob[i]=p;
      if(p>=cfg.prob)semantic[i]=cls;
    }
    return {semantic,...build(maps,semantic,prob,w,h,cfg)};
  }

  // A linked leaf has one parent, and every assigned leaf pixel must be
  // inside it. No crop/weed label is used for the parent membership test.
  function link(field,maps,w,h,overrides={}){
    const labels=new Uint8Array(w*h),prob=new Float32Array(w*h);
    const cfg={min:12,center:.48,radius:5,shift:.86,factor:.19,prob:.35,edge:.82,...overrides};
    const [bg,a,b,,,,edge]=maps;
    for(let i=0;i<w*h;i++)if(field.ids[i]){
      const p=1/(1+Math.exp(bg[i]-Math.max(a[i],b[i]))/(1+Math.exp(-Math.abs(a[i]-b[i]))));
      prob[i]=p;
      if(p>=cfg.prob&&sigmoid(edge[i])<cfg.edge)labels[i]=1;
    }
    const result=build(maps,labels,prob,w,h,cfg,field.ids);
    for(const l of result.list)l.cls=field.list[l.parent-1].cls;
    return result;
  }
  const api={decode,link};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  else scope.SevenDecode=api;
})(globalThis);
