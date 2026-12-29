/* Field Scout Pro public photo tool. User photos never enter fetch, storage or a URL. */
(() => {
  'use strict';
  const by = id => document.getElementById(id);
  const canvas = by('canvas'), ctx = canvas.getContext('2d',{alpha:false});
  const base = document.createElement('canvas'), layer = base.getContext('2d',{alpha:false,willReadFrequently:true});
  const advice = {
    green:'For any field. Green leaves, algae and other green objects can all contribute. Pale or shaded leaves may be missed.',
    beet:'Choose only for overhead sugar beet rows. Other vegetation may be marked as a weed. Noncommercial research use under the archived PhenoBench terms.',
    maize:'Choose only for overhead maize, ideally about 1.5 m across. Trained on drone images of one field. Phone photos and other fields may give poor results.'
  };
  const names = {beet:'Sugar beet',maize:'Maize',green:'Green cover'};
  const palette = [[0,0,0],[0,189,160],[255,146,43],[101,211,83]];
  const fileTypes = new Set(['image/jpeg','image/webp','image/png','image/avif','image/bmp']);
  const buttons = Array.from(by('view').querySelectorAll('button'));
  const exports = Array.from(by('exports').querySelectorAll('button'));
  let job=0, loading=0, mode='green', kind='overlay', worker=null, image=null, result=null, sample=true;
  const source = () => sample?(mode==='maize'?'WeedsGalore example':'PhenoBench example'):'Your photo';
  const help = (msg,error=false) => {
    by('progress').textContent=msg;
    by('progress').classList.toggle('error',error);
  };
  function busy(message) {
    by('waiting').hidden=!message;
    by('waiting').textContent=message;
    by('workspace').setAttribute('aria-busy',String(!!message));
    for (const b of exports) b.disabled=!!message||!result;
  }
  function paint(view=kind) {
    if(!image)return;
    const w=base.width,h=base.height;
    if(canvas.width!==w||canvas.height!==h) {canvas.width=w;canvas.height=h;}
    ctx.drawImage(base,0,0);
    if(!result||view==='original')return;
    if(view==='mask')ctx.fillRect(0,0,w,h);
    ctx.globalAlpha=view==='mask'?1:Number(by('opacity').value)/100;
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(result.colors,0,0,w,h);
    ctx.globalAlpha=1;
  }
  function changeView(next){
    kind=next;
    buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===kind)));
    by('opacity').disabled=kind!=='overlay';
    paint();
  }
  function complete(mask,w,h) {
    const colors=document.createElement('canvas');
    colors.width=w;colors.height=h;
    const colorCtx=colors.getContext('2d'), pixels=colorCtx.createImageData(w,h);
    const counts=[0,0,0];
    for(let i=0;i<mask.length;i++) {
      const cls=mask[i];
      counts[cls]++;
      if(!cls)continue;
      const rgb=palette[mode==='green'?3:cls],offset=i*4;
      pixels.data[offset]=rgb[0];pixels.data[offset+1]=rgb[1];pixels.data[offset+2]=rgb[2];pixels.data[offset+3]=255;
    }
    colorCtx.putImageData(pixels,0,0);
    const rows=mode==='green'?[[1,'Visible green','green'],[0,'Other pixels','bg']]:
      [[1,names[mode],'crop'],[2,'Possible weeds','weed'],[0,'Background','bg']];
    const measurements=rows.map(([id,label,style])=>({id,label,style,pixels:counts[id],pct:counts[id]*100/mask.length}));
    result={colors,w,h,measurements,threshold:mode==='green'?Number(by('cut').value):null};
    by('numbers').replaceChildren();
    for(const entry of measurements){
      const row=document.createElement('div'), label=document.createElement('span'), value=document.createElement('strong');
      row.className='row';label.className=entry.style;label.textContent=entry.label;
      value.textContent=entry.pct>0&&entry.pct<.005?'<0.01%':entry.pct.toFixed(2)+'%';
      row.append(label,value);by('numbers').append(row);
    }
    by('size').textContent=image.width+' × '+image.height+' px  ·  Analysis '+w+' × '+h;
    canvas.setAttribute('aria-label',source()+' with '+names[mode]+' results');
    const headline=measurements.filter(x=>x.id).map(x=>x.label+' '+x.pct.toFixed(2)+'%').join(' · ');
    help(headline);
    busy('');paint();
  }
  function greenMask() {
    if(!image||mode!=='green')return;
    const {width:w,height:h}=base;
    const rgba=layer.getImageData(0,0,w,h).data, mask=new Uint8Array(w*h),limit=Number(by('cut').value);
    for(let i=0,j=0;i<rgba.length;i+=4,j++) {
      const g=rgba[i+1];
      mask[j]=g>=16 && 2*g-rgba[i]-rgba[i+2]>=limit?1:0;
    }
    complete(mask,w,h);
  }
  function stop(){
    ++job;
    if(worker){worker.terminate();worker=null;}
    clearTimeout(stop.timer);
  }
  function modelError(id) {
    if(id!==job)return;
    stop();busy('');
    const msg=location.protocol==='file:'?'Open the live GitHub Pages site for crop models. Green cover works from this file.':
      'Could not load this crop model. Check your connection and use a current browser with WebAssembly SIMD, or choose Green cover.';
    help(msg,true);by('numbers').textContent='No prediction available.';
  }
  function analyze(){
    stop();
    result=null;
    by('advice').textContent=advice[mode];
    by('filter').hidden=mode!=='green';
    by('numbers').textContent='Waiting for a photo';
    busy('');
    if(!image)return;
    by('size').textContent=image.width+' × '+image.height+' px';
    paint();
    if(mode==='green'){greenMask();return;}
    const max=mode==='beet'?512:600;
    const ratio=max/Math.max(image.width,image.height);
    const w=Math.max(1,Math.round(image.width*ratio)), h=Math.max(1,Math.round(image.height*ratio));
    const input=document.createElement('canvas');input.width=w;input.height=h;
    const scratch=input.getContext('2d',{alpha:false});
    scratch.imageSmoothingQuality='low';
    scratch.drawImage(image,0,0,w,h);
    const rgba=scratch.getImageData(0,0,w,h).data;
    const id=job;
    by('numbers').textContent='Processing…';
    busy('Mapping '+names[mode].toLowerCase()+' and weeds…');
    help('Loading the compact model and analyzing in this tab…');
    try {
      worker=new Worker('scout/runner.js');
      worker.onmessage=({data})=>{
        if(id!==job||data.id!==id)return;
        if(data.error||!data.mask||data.mask.length!==w*h){modelError(id);return;}
        stop();complete(data.mask,w,h);
      };
      worker.onerror=()=>modelError(id);
      stop.timer=setTimeout(()=>modelError(id),60000);
      worker.postMessage({id,crop:mode,width:w,height:h,rgba},[rgba.buffer]);
    } catch {modelError(id);}
  }
  async function load(file){
    const token=++loading, intended=mode;
    if(!file){
      stop();result=null;busy('Loading example…');
      if(image)image.close();
      image=null;sample=true;
      canvas.width=base.width=1;canvas.height=base.height=1;
      by('numbers').textContent='Loading example…';
      by('name').textContent='Loading example…';
      by('size').textContent='';
      help('');
    }
    if(file&&(!fileTypes.has(file.type)||file.size>32*1024*1024||file.size<1)){
      if(!image){busy('');by('numbers').textContent='Waiting for a photo';by('name').textContent='Open a field photo';}
      help('Choose a JPG, PNG, WebP, BMP or AVIF file up to 32 MB. The current view is unchanged.',true);return;
    }
    try {
      let blob=file;
      if(!blob){
        const src=new Image();
        src.src=intended==='maize'?'figures/maize.png':'figures/field.jpg';
        await src.decode();
        blob=src;
      }
      const pic=await createImageBitmap(blob,{imageOrientation:'from-image'});
      if(token!==loading||(!file&&intended!==mode)){pic.close();return;}
      if(pic.width*pic.height>50000000||Math.min(pic.width,pic.height)<32||Math.max(pic.width,pic.height)>Math.min(pic.width,pic.height)*10){
        pic.close();throw Error('dimensions');
      }
      if(image)image.close();
      image=pic;sample=!file;
      const scale=Math.min(1,2048/Math.max(pic.width,pic.height));
      base.width=Math.max(1,Math.round(pic.width*scale));base.height=Math.max(1,Math.round(pic.height*scale));
      layer.imageSmoothingQuality='high';layer.drawImage(pic,0,0,base.width,base.height);
      by('name').textContent=source();
      by('size').textContent=pic.width+' × '+pic.height+' px';
      by('sample').textContent=sample?'Reset example':'Clear photo & load example';
      if(sample){

        by('cut').value=25;by('cutN').value=25;
      }
      result=null;changeView('overlay');analyze();
    } catch (e) {
      if(token!==loading)return;
      help(e.message==='dimensions'?'Choose an image up to 50 megapixels with both sides at least 32 pixels and aspect ratio up to 10:1.':
        'This image could not be opened. Try a JPG or PNG from your device.',true);
      busy('');if(!image){by('name').textContent='Open a field photo';by('numbers').textContent='Waiting for a photo';}
    }
  }
  function save(blob,label) {
    if(!blob){help('The export could not be created.',true);return;}
    const link=document.createElement('a');
    link.href=URL.createObjectURL(blob);
    link.download='field-scout-'+label;
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  }
  function downloadImage(view){
    if(!result)return;
    paint(view);
    const label=mode+'-'+view+'.png';
    canvas.toBlob(blob=>save(blob,label),'image/png');
    paint();
  }
  by('csv').onclick=()=>{
    if(!result)return;
    const lines=['source,mode,image_width,image_height,analysis_width,analysis_height,threshold,class_id,class,analysis_pixels,cover_percent'];
    for(const r of result.measurements){
      lines.push([sample?'example':'local',mode,image.width,image.height,result.w,result.h,result.threshold??'',r.id,r.label,r.pixels,r.pct.toFixed(6)].join(','));
    }
    save(new Blob([lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'}),mode+'-cover.csv');
  };
  by('overlay').onclick=()=>downloadImage('overlay');by('mask').onclick=()=>downloadImage('mask');
  by('mode').onchange=e=>{
    mode=e.target.value;
    if(sample){
      by('advice').textContent=advice[mode];
      by('filter').hidden=mode!=='green';load(null);
    }else{changeView('overlay');analyze();}
  };
  by('file').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)load(f);};
  by('sample').onclick=()=>load(null);
  by('opacity').oninput=e=>{by('opacityN').value=e.target.value+'%';paint();};
  by('cut').oninput=e=>{by('cutN').value=e.target.value;greenMask();};
  by('reset').onclick=()=>{by('cutN').value=by('cut').value=25;greenMask();};
  buttons.forEach(b=>b.onclick=()=>changeView(b.dataset.view));
  const drop=by('drop');
  for(const name of ['dragenter','dragover'])drop.addEventListener(name,e=>{e.preventDefault();drop.classList.add('over');});
  drop.ondragleave=()=>drop.classList.remove('over');
  drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');if(e.dataTransfer.files[0])load(e.dataTransfer.files[0]);};
  analyze();load(null);
})();
