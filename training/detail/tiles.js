  // Full-resolution windows and the field scan use the same coordinate system.
  async function detailViews(models,pic,onStatus,kind='both'){
    const w=pic.width,h=pic.height;
    const potato=[],tiny=[];
    const grid=(span,border)=>{
      const starts=n=>{
        if(n<=span)return [0];
        const count=1+Math.ceil((n-span)/(span-border));
        return Array.from({length:count},(_,i)=>Math.round(i*(n-span)/(count-1)));
      };
      return starts(h).flatMap(y=>starts(w).map(x=>[x,y,Math.min(w,span),Math.min(h,span)]));
    };
    async function tiles(id,windows,level){
      const large=id==='potato',d=large?1024:672;
      for(let j=0;j<windows.length;j++){
        const [l,t,a,b]=windows[j];
        onStatus((large?'Reviewing potato plants':'Looking for tiny weeds')+' · '+(j+1)+' / '+windows.length);
        await pause();
        const src=pic.getContext('2d',{willReadFrequently:true}).getImageData(l,t,a,b).data;
        const g=ScoutCore.geometry(a,b,d);
        const res=await run(models[id],input(src,g,d));
        const list=ScoutCore.prepare(res.find(t=>t.dims.length===3),res.find(t=>t.dims.length===4).data,large?9:2,g,large);
        for(const c of list){
          if(large?(c.vector[4]<c.score||c.score<.08):(!c.weed||Math.max(c.x2-c.x1,c.y2-c.y1)>46))continue;
          if((l&&c.x1<3)||(t&&c.y1<3)||(l+a<w&&c.x2>a-3)||(t+b<h&&c.y2>b-3))continue;
          if(Math.min(c.x2-c.x1,c.y2-c.y1)<4)continue;
          c.x1+=l;c.x2+=l;c.y1+=t;c.y2+=t;
          c.box=[c.x1,c.y1,c.x2,c.y2];c.rawScore=c.score;c.level=level;c.window=j;
          if(large)potato.push(c);else tiny.push(c);
        }
      }
    }
    if(kind!=='potato')await tiles('tiny',grid(608,96),0);
    if(kind!=='tiny'){
      await tiles('potato',[[0,0,w,h]],0);
      if(Math.max(w,h)>1120)await tiles('potato',grid(1120,156),1);
      if(potato.length||Math.max(w,h)<=1120)await tiles('potato',grid(764,150),2);
    }
    const potatoes=[];
    for(const c of potato.sort((a,b)=>b.rawScore-a.rawScore)){
      const old=potatoes.find(p=>Overlap.iou(p.box,c.box)>.38);
      if(old){if(old.level!==c.level&&!old.votes.includes(c.level)){old.votes.push(c.level);old.confirm=Math.max(old.confirm,c.rawScore)}continue}
      c.votes=[c.level];c.confirm=0;
      potatoes.push(c);
    }
    for(const c of potatoes){
      const [x,y,a,b]=c.box,dx=Math.ceil(.08*(a-x)),dy=Math.ceil(.08*(b-y));
      const x0=Math.max(0,x-dx),y0=Math.max(0,y-dy);
      const width=Math.min(w,a+dx)-x0,height=Math.min(h,b+dy)-y0;
      if(!small(width,height,true)){
        const sub=document.createElement('canvas');sub.width=width;sub.height=height;
        sub.getContext('2d',{willReadFrequently:true}).drawImage(pic,x0,y0,width,height,0,0,width,height);
        const v=await identify(models.species,sub,true,true);
        c.cropProbability=v.cropProbability;c.logits=v.logits;
        c.potatoID=v.cropID?.top?.find(u=>u.id===18)?.score||0;
        sub.width=sub.height=1;
      }
    }
    const isolated=[];
    for(const c of tiny.sort((a,b)=>b.score-a.score)){
      const same=isolated.find(p=>Overlap.iou(p.box,c.box)>.28||Overlap.cover(p.box,c.box)>.77);
      if(!same)isolated.push(c);
      else if(c.window!==same.window)same.confirm=Math.max(same.confirm||0,c.rawScore);
    }
    return {potatoes,tiny:isolated};
  }
