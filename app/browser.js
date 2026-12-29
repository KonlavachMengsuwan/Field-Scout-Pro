/* Execution is entirely local. No service, downloads or browser storage. */
(() => {
  'use strict';
  const cfg=FieldScout.settings;
  const asBytes=id=>{
    const t=document.getElementById(id).textContent.trim();
    if(typeof Uint8Array.fromBase64==='function')return Uint8Array.fromBase64(t);
    const s=atob(t),out=new Uint8Array(s.length);
    for(let i=0;i<out.length;i++)out[i]=s.charCodeAt(i);
    return out;
  };
  let init;
  async function load(){
    const url=URL.createObjectURL(new Blob([asBytes('ort-wasm')],{type:'application/wasm'}));
    ort.env.wasm.numThreads=1;
    ort.env.wasm.simd=true;
    ort.env.wasm.proxy=false;
    ort.env.wasm.wasmPaths={'ort-wasm-simd.wasm':url};
    ort.env.logLevel='error';
    const models={};
    try {
      for(const id of ['plant','distance','leaf','refine','close','species','multicrop','overlap','multi','tiny','potato']){
        models[id]=await ort.InferenceSession.create(asBytes(id+'-model'),{executionProviders:['wasm'],graphOptimizationLevel:'all'});
      }
      return models;
    }finally{URL.revokeObjectURL(url)}
  }
  function input(src,g,d){
    const {w,h,nw,nh,x0,y0}=g;
    const out=new Float32Array(d*d*3);
    if(nh<d||nw<d)out.fill(114/255);
    for(let y=0;y<nh;y++){
      const v=Math.max(0,Math.min(h-1,(y+.5)*h/nh-.5));
      const ya=v|0,yb=Math.min(h-1,ya+1),fy=v-ya;
      for(let x=0;x<nw;x++){
        const u=Math.max(0,Math.min(w-1,(x+.5)*w/nw-.5));
        const xa=u|0,xb=Math.min(w-1,xa+1),fx=u-xa;
        const i=4*(ya*w+xa),j=4*(ya*w+xb),k=4*(yb*w+xa),l=4*(yb*w+xb);
        let ix=(y0+y)*d+x0+x;
        for(let c=0;c<3;c++,ix+=d*d){
          const a=src[i+c]*(1-fx)+src[j+c]*fx,b=src[k+c]*(1-fx)+src[l+c]*fx;
          out[ix]=Math.round(a*(1-fy)+b*fy)/255;
        }
      }
    }
    return new ort.Tensor('float32',out,[1,3,d,d]);
  }
  const pause=()=>new Promise(r=>setTimeout(r,12));
  async function run(session,tensor){
    const res=await session.run({[session.inputNames[0]]:tensor});
    return session.outputNames.map(n=>res[n]);
  }
  const classes=FieldScout.labels.weeds;
  const cropLabels=FieldScout.labels.crops;
  const unavailable=reason=>({top:[],uncertain:true,unavailable:true,reason});
  const small=(w,h,enhanced=false)=>Math.max(w,h)<(enhanced?30:85)||Math.min(w,h)<(enhanced?18:47);
  const tooSmall=()=>unavailable('Too little detail for identification. Take a closer photo of this weed.');
  function rankCrops(data,w,h,probability){
    const z=Array.from(data);
    if(z.length!==cropLabels.length||!z.every(Number.isFinite))throw Error('Invalid crop ID result');
    const peak=Math.max(...z),weight=z.map(v=>Math.exp(v-peak)),total=weight.reduce((a,b)=>a+b,0);
    const top=cropLabels.map((label,i)=>({...label,score:weight[i]/total})).sort((a,b)=>b.score-a.score).slice(0,3);
    const reason=probability<.5?'Weak evidence that this is a crop. Check the original plant.':
      Math.min(w,h)<70?'Small plant image. Use a closer view of one plant.':
      top[0].score<.65||top[0].score-top[1].score<.20?'The first match is weak. Check the alternatives.':'';
    return {top,uncertain:!!reason,unavailable:false,reason};
  }
  function cropResult(result,otherCrop){
    const id=result?.cropID;
    if(!id)return unavailable('Too little detail for crop ID. Use a closer photo with one whole plant.');
    if(otherCrop!==undefined&&(id.top[0].id===7)===otherCrop)
      return {...id,uncertain:true,reason:'The crop name and sugar beet check disagree. Verify with a close-up.'};
    return id;
  }
  async function identify(net,canvas,tiny=false,enhanced=false){
    const w=canvas.width,h=canvas.height;
    if(small(w,h,enhanced))return tooSmall();
    const pixels=canvas.getContext('2d').getImageData(0,0,w,h).data;
    const size=224;
    const x=input(pixels,{w,h,nw:size,nh:size,x0:0,y0:0},size);
    let sum=0,sq=0;
    for(let i=0;i<size*size;i+=7){
      const v=x.data[i+size*size];sum+=v;sq+=v*v;
    }
    const count=Math.ceil(size*size/7);
    if(sq/count-(sum/count)**2<.0005)return unavailable('Not enough visible detail. Try one clear weed against a plain background.');
    const outputs=await run(net,x),logits=Array.from(outputs[enhanced?1:0].data);
    if(logits.length!==12||!logits.every(Number.isFinite))throw Error('Invalid classifier output');
    const peak=Math.max(...logits),exp=logits.map(v=>Math.exp(v-peak)),den=exp.reduce((t,v)=>t+v,0);
    const top=classes.map((label,i)=>({...label,score:exp[i]/den})).sort((a,b)=>b.score-a.score).slice(0,3);
    const low=tiny||Math.min(w,h)<100;
    const uncertain=low||top[0].score<.6||top[0].score-top[1].score<.2;
    const reason=low?'Small image. A closer photo may improve identification.':uncertain?'The leading match is weak. Check the alternatives or try a closer photo.':'';
    const z=Array.from(outputs[2].data);
    if(z.length!==5||!z.every(Number.isFinite))throw Error('Invalid crop classifier output');
    const mx=Math.max(...z),weight=z.map(v=>Math.exp(v-mx)),total=weight.reduce((a,b)=>a+b,0);
    const cropProbability=1-weight[0]/total;
    const cropID=rankCrops(outputs[3].data,w,h,cropProbability);
    return {top,uncertain,unavailable:false,reason,cropProbability,beetProbability:weight[1]/total,cropID,logits:Array.from(outputs[3].data)};
  }
  function checkCrop(c,result,size){
    if(!Number.isFinite(result.cropProbability))return;
    const {cropProbability:p,beetProbability:beet}=result;
    c.priorWeed=c.weed;c.cropProbability=p;
    const limit=c.weed?(size<160?cfg.check.small:cfg.check.large):cfg.check.reverse;
    c.weed=p<limit;
    c.otherCrop=!c.weed&&beet<p*.5;
  }
  async function autoField(net,pic,raw,onStatus,enhanced,checked){
    // Keep suggestions with their detector proposals, not the IDs which can be renumbered by a filter.
    const settings={...cfg,plant:{...cfg.plant,weedThreshold:.08}};
    const field=ScoutCore.decode({...raw,l:[]},cfg.pc,cfg.lc,false,settings);
    const weeds=field.plantList.filter(p=>checked||p.weed);
    let index=0;
    for(const plant of weeds){
      const c=raw.p[plant.candidate];c.box=plant.box;
      const pad=enhanced?.08:.10;
      const [x,y,a,b]=plant.box,dx=Math.ceil(pad*(a-x)),dy=Math.ceil(pad*(b-y));
      const x0=Math.max(0,x-dx),y0=Math.max(0,y-dy);
      index++;
      const w=Math.min(pic.width,a+dx)-x0,h=Math.min(pic.height,b+dy)-y0;
      if(small(w,h,enhanced)){c.species=tooSmall();if(checked&&!c.weed)c.cropID=cropResult(null);continue}
      onStatus((checked?'Checking crops and weeds · ':'Checking weed species · ')+index+' / '+weeds.length);await pause();
      const sub=document.createElement('canvas');sub.width=w;sub.height=h;
      sub.getContext('2d',{willReadFrequently:true}).drawImage(pic,x0,y0,w,h,0,0,w,h);
      c.species=await identify(net,sub,Math.min(a-x,b-y)<100,enhanced);
      if(checked)checkCrop(c,c.species,Math.max(a-x,b-y));
      if(checked&&!c.weed){c.cropID=cropResult(c.species,c.otherCrop);c.species=null;}
      sub.width=sub.height=1;
    }
  }
  async function specialize(models,pic,src,onStatus,dense=false){
    const w=pic.width,h=pic.height,d=dense?cfg.overlap.size:cfg.multicrop.size;
    const g=ScoutCore.geometry(w,h,d);
    onStatus(dense?'Separating neighboring crops…':'Locating eight crops…');await pause();
    const res=await run(dense?models.overlap:models.multicrop,input(src,g,d));
    const proposals=ScoutCore.prepare(res.find(t=>t.dims.length===3),res.find(t=>t.dims.length===4).data,9,g,dense);
    const provisional=ScoutCore.decode({w,h,p:proposals,l:[],fg:null},.08,.40,false,cfg);
    const result=[];
    for(const plant of provisional.plantList){
      const c=proposals[plant.candidate];
      c.box=dense?[c.x1,c.y1,c.x2,c.y2]:plant.box;c.rawScore=c.score;
      if(dense&&c.rawScore<.115)continue;
      const [x,y,a,b]=c.box,dx=Math.ceil(.08*(a-x)),dy=Math.ceil(.08*(b-y));
      const x0=Math.max(0,x-dx),y0=Math.max(0,y-dy);
      const width=Math.min(w,a+dx)-x0,height=Math.min(h,b+dy)-y0;
      if(!small(width,height,true)){
        onStatus((dense?'Checking nearby plants ':'Reviewing crop ')+(result.length+1)+' / '+provisional.plantList.length);await pause();
        const sub=document.createElement('canvas');sub.width=width;sub.height=height;
        sub.getContext('2d',{willReadFrequently:true}).drawImage(pic,x0,y0,width,height,0,0,width,height);
        const verification=await identify(models.species,sub,false,true);
        c.cropProbability=verification.cropProbability;c.logits=verification.logits;
        sub.width=sub.height=1;
      }
      result.push(ScoutMix.prepare(c,cfg.multicrop,cropLabels));
    }
    return result;
  }
  // Compare a native and a smaller reflected view. Bring both back into camera coordinates.
  async function neighbors(models,pic,src,onStatus,previous){
    if(Rows.soybean(previous))return [];
    const w=pic.width,h=pic.height,d=cfg.multiview.size;
    async function scan(size,mirror){
      const g=ScoutCore.geometry(w,h,size);
      g.x0=(d-g.nw)>>1;g.y0=(d-g.nh)>>1;g.D=d;
      const tensor=input(src,g,d);
      function reverse(data,width){
        for(let i=0;i<data.length;i+=width)data.subarray(i,i+width).reverse();
      }
      if(mirror)reverse(tensor.data,d);
      const res=await run(models.multi,tensor);
      const outs=res.find(t=>t.dims.length===3),proto=res.find(t=>t.dims.length===4).data;
      if(mirror){
        for(let i=0;i<outs.dims[2];i++)outs.data[i]=d-outs.data[i];
        reverse(proto,d/4);
      }
      return ScoutCore.prepare(outs,proto,9,g,true);
    }
    onStatus('Checking crop rows…');await pause();
    const A=await scan(d,false);
    onStatus('Comparing neighboring plants…');await pause();
    const B=await scan(cfg.multiview.second,true),proposals=Rows.merge(A,B);
    const prior=previous.filter(c=>!c.weed);
    const known=new Map(Rows.link(prior,proposals,.30).matches.map(({a,b})=>[b,a]));
    const out=[];
    for(const c of proposals){
      const [x,y,a,b]=c.box,dx=Math.ceil(.08*(a-x)),dy=Math.ceil(.08*(b-y));
      const x0=Math.max(0,x-dx),y0=Math.max(0,y-dy);
      const width=Math.min(w,a+dx)-x0,height=Math.min(h,b+dy)-y0;
      const old=known.get(c);
      if(old)c.cropProbability=old.cropProbability;
      if(!old&&!small(width,height,true)){
        onStatus('Checking additional crop '+(out.length+1)+' / '+proposals.length);await pause();
        const sub=document.createElement('canvas');sub.width=width;sub.height=height;
        sub.getContext('2d',{willReadFrequently:true}).drawImage(pic,x0,y0,width,height,0,0,width,height);
        const verification=await identify(models.species,sub,false,true);
        c.cropProbability=verification.cropProbability;c.logits=verification.logits;
        sub.width=sub.height=1;
      }
      const q=ScoutMix.prepare(c,cfg.multicrop,cropLabels);
      if(old?.cropID?.top?.length){q.cropID=old.cropID;q.otherCrop=old.otherCrop}
      out.push(q);
    }
    return out;
  }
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
  async function infer(canvas,onStatus=()=>{},enhanced=true,checked=true,detector=true,overlap=true,detail=true){
    const w=canvas.width,h=canvas.height;
    if(!w||!h)throw Error('The image is empty.');
    const src=canvas.getContext('2d').getImageData(0,0,w,h).data;
    if(!init){
      onStatus('Loading models on this device…');await pause();
      init=load().catch(e=>{init=null;throw e});
    }
    const models=await init;
    const g=ScoutCore.geometry(w,h);
    onStatus('Finding individual plants…');await pause();
    const segment=async(key,nc,size)=>{
      const g=ScoutCore.geometry(w,h,size);
      const result=await run(models[key],input(src,g,size));
      return ScoutCore.prepare(result.find(t=>t.dims.length===3),result.find(t=>t.dims.length===4).data,nc,g);
    };
    const p=enhanced?await segment('distance',2,cfg.distanceSize):await segment('plant',2,cfg.fieldSize);
    onStatus('Separating leaves…');await pause();
    const l=await segment('leaf',1,704);
    let fg=null;
    if(cfg.refine){
      onStatus('Refining plant edges…');await pause();
      const [y]=await run(models.refine,input(src,ScoutCore.geometry(w,h,1024),1024));
      fg=ScoutCore.edgeMask(y.data,w,h);
    }
    const raw={w,h,p,l,fg};
    await autoField(models.species,canvas,raw,onStatus,enhanced,enhanced&&checked);
    if(detector&&enhanced&&checked){
      raw.mix=cfg.multicrop;
      raw.special=await specialize(models,canvas,src,onStatus);
      if(overlap){
        raw.crowd=await specialize(models,canvas,src,onStatus,true);
        raw.overlapConfig=cfg.overlap;
        const prior=ScoutCore.decode({...raw,l:[]},cfg.pc,cfg.lc,false,{...cfg,plant:{...cfg.plant,weedThreshold:cfg.distanceThreshold}});
        raw.rows=await neighbors(models,canvas,src,onStatus,prior.plantList);
        raw.rowConfig=cfg.multiview;
        if(detail){
          raw.detail=await detailViews(models,canvas,onStatus);
          raw.detailConfig=cfg.detail;raw.labels=cropLabels;
        }
      }
    }
    onStatus('Linking leaves to plants…');
    return raw;
  }
  async function inferWeed(canvas,onStatus=()=>{},enhanced=false,manualCheck=false){
    if(!init)init=load().catch(e=>{init=null;throw e});
    const models=await init,w=canvas.width,h=canvas.height;
    const src=canvas.getContext('2d').getImageData(0,0,w,h).data;
    const g=ScoutCore.geometry(w,h,352);
    onStatus('Separating weed leaves…');await pause();
    const result=await run(models.close,input(src,g,352));
    const l=ScoutCore.prepare(result.find(t=>t.dims.length===3),result.find(t=>t.dims.length===4).data,1,g);
    onStatus('Comparing 12 weed species…');await pause();
    const species=await identify(models.species,canvas,false,enhanced);
    if(manualCheck&&Number.isFinite(species.cropProbability)){
      const entry={weed:true};
      checkCrop(entry,species,Math.max(w,h));
      if(!entry.weed){
        return {w,h,l:[],cropRejected:true,cropLabel:entry.otherCrop?'other crop':'sugar beet',cropID:cropResult(species,entry.otherCrop),species:unavailable('Crop detected. No weed leaf estimate is shown.')};
      }
    }
    return {w,h,l,species};
  }
  async function inferCrop(canvas,onStatus=()=>{}){
    if(!init)init=load().catch(e=>{init=null;throw e});
    const models=await init,w=canvas.width,h=canvas.height;
    onStatus('Comparing eight crops…');await pause();
    const result=await identify(models.species,canvas,false,true);
    const cropID=cropResult(result);
    return {w,h,l:[],cropID,cropRejected:true,cropLabel:cropID.unavailable?'':cropID.top[0].id===7?'sugar beet':'other crop'};
  }
  window.Pro={
    inferCrop,
    weedLC:cfg.closeScore,inferWeed,
    decodeWeed:(raw,lc=cfg.closeScore)=>ScoutCore.decodeWeed(raw,lc,cfg.closeOffset),
    pc:cfg.pc,wc:cfg.distanceThreshold,standardWC:cfg.plant.weedThreshold,lc:cfg.lc,countLC:cfg.count_lc,infer,
    decode:(raw,pc=cfg.pc,lc=cfg.lc,blind=false,wc=cfg.plant.weedThreshold)=>ScoutCore.decode(raw,pc,lc,blind,{...cfg,plant:{...cfg.plant,weedThreshold:wc}})
  };
})();
