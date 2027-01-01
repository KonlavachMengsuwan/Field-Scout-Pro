/* Seven views, Field Scout Pro. Inference is entirely local to this tab. */
(() => {
 'use strict';
 const $=id=>document.getElementById(id);
 const cv=$('photo'),ctx=cv.getContext('2d',{alpha:false});
 const raw=document.createElement('canvas'),layer=document.createElement('canvas');
 const modes=[...document.querySelectorAll('button[data-view]')];
 const samples=[...document.querySelectorAll('button[data-photo]')];
 const examples={
   row:['seven/row.png','Maize row · WeedsGalore validation','field'],
   dense:['figures/maize.png','Dense weeds · WeedsGalore validation','field'],
   cotton:['seven/cotton.png','Broad leaves · SoyCotton validation','soy']
 };
 const views={
   plants:['Plant detection','Plant detection','Each rectangle encloses a predicted maize plant or weed. Inspect neighboring boxes for merges and duplicate counts.'],
   boxes:['Leaf detection','Leaf detection','Each box encloses a predicted visible leaf. A box can also contain pixels from nearby leaves.'],
   semantic:['Semantic mask','Semantic segmentation','Every pixel is labeled background, maize or weed. Coverage measures the visible share of the photo. The mask can include small areas excluded from the instance counts.'],
   panoptic:['Plant instances','Panoptic segmentation','Color families show the class. Different shades separate individual plants. Every retained pixel has a single plant ID and class.'],
   leaves:['Leaf instances','Leaf instance segmentation','Each outlined region is one predicted visible leaf. Select a region to read its area and inspect its outline. Zoom in to check split or fused leaves.'],
   links:['Class-agnostic links','Hierarchical class-agnostic plant–leaf segmentation','Colors group leaves by parent ID without using crop or weed names for the link. White lines separate leaves. The same plant masks are used in both hierarchy views.'],
   hier:['Plants & leaves','Hierarchical panoptic segmentation','Each retained plant has a class and an ID. Leaf boundaries appear inside it. Select a plant to highlight its linked leaves. Plant pixels can remain unassigned to a leaf.']
 };
 const fields=['Background','Maize','Weed'],broad=['Background','Soybean','Cotton'];
 const colors=[[0,0,0],[34,232,193],[255,166,45]];
 const palette=[[70,228,198],[243,188,61],[121,187,255],[240,126,150],[172,230,83],[198,151,255],[255,154,88],[66,226,240],[255,229,97],[244,154,244],[134,237,157],[157,178,255]];
 const colorHex=a=>'rgb('+a.join(',')+')';
 const mix=(c,f)=>c.map(x=>Math.max(0,Math.min(255,Math.round(x+f))));
 const sampleTone=i=>palette[((i*7)%palette.length)];
 const tag=(label,value,color)=>'<div class="metric"><span>'+(color?'<i class="dot" style="background:'+colorHex(color)+'"></i>':'')+label+'</span><b>'+value+'</b></div>';
 const pc=(x,n)=>(x*100/n).toFixed(2)+'%';
 let kind='field',source=null,view='hier',data=null,leaves=null,chosen=0,zoom=1,compare=false;
 let pipeline='',region=null,boxing=false,startBox=null;
 let groups=[],groupIndex=0,joined=[],joinIndex=0;
 const crowded=()=>isField()&&['parents','blend','context','overlap','crowd'].includes($('profile').value);
 // Locate neighboring masks for visual inspection only. The network has
 // already completed segmentation before this list is constructed.
 function neighbors(){
   const pairs=new Map();
   const ids=data.ids;
   for(let i=0;i<ids.length;i++){
     const a=ids[i];
     if(!a||!data.list[a-1].count)continue;
     const x=i%w,y=i/w|0;
     for(const [dx,dy] of [[1,0],[0,1],[3,0],[0,3]]){
       if(x+dx>=w||y+dy>=h)continue;
       const b=ids[i+dx+dy*w];
       if(!b||a===b||!data.list[b-1].count)continue;
       const first=Math.min(a,b),last=Math.max(a,b),key=first*65536+last;
       const item=pairs.get(key)||{first,last,n:0,x:0,y:0};
       item.x+=x;item.y+=y;item.n++;pairs.set(key,item);
     }
   }
   const picks=[];
   for(const p of [...pairs.values()].sort((a,b)=>b.n-a.n)){
     if(p.n<3)break;
     p.x/=p.n;p.y/=p.n;
     if(!picks.some(q=>Math.hypot(q.x-p.x,q.y-p.y)<42))picks.push(p);
     if(picks.length===10)break;
   }
   return picks;
 }
 function reviewHint(){
   $('crowdTools').hidden=!crowded();
   $('reviewJoin').hidden=!joined.length||!['parents','blend'].includes($('profile').value);
   $('reviewJoin').disabled=busy||!data||!joined.length;
   $('reviewJoin').textContent='Review joins'+(joined.length?' ('+joined.length+')':'');
   $('inspectGroup').disabled=busy||!data||!groups.length;
   $('inspectGroup').textContent='Inspect neighbors';
   $('crowdInfo').textContent=busy?'Automatic analysis · No tracing required.':groups.length?
     'Automatic analysis · Zoom to nearby plant outlines to check the leaves.':
     'No close pairs with visible leaves found. Select an individual plant to inspect it.';
 }
 $('reviewJoin').onclick=()=>{
   if(!joined.length||busy||!crowded())return;
   const obj=joined[joinIndex];
   view='hier';show();choose(obj.id);$('zoomPlant').click();
   $('crowdInfo').textContent='Join '+(joinIndex+1)+' of '+joined.length+' · '+obj.sourceMasks+
     ' masks grouped as plant #'+obj.id+'. Check for merged neighbors with Photo only.';
   joinIndex=(joinIndex+1)%joined.length;
   $('reviewJoin').textContent=joined.length>1?'Next join':'Review join';
 };
 $('inspectGroup').onclick=()=>{
   if(!groups.length||busy||!crowded())return;
   const pair=groups[groupIndex];
   view='leaves';show();zoom=5;resize();
   centerSelection({box:[pair.x,pair.y,pair.x,pair.y]});
   $('crowdInfo').textContent='Area '+(groupIndex+1)+' of '+groups.length+' · Plants #'+pair.first+' and #'+pair.last+' are close. Check the boundary on the photo.';
   groupIndex=(groupIndex+1)%groups.length;
   $('inspectGroup').textContent=groups.length>1?'Next area':'Show area';
   if(window.innerWidth<=670)$('frame').scrollIntoView({block:'center'});
 };
 function assistState(){
   reviewHint();
   $('assist').hidden=!isField()||$('profile').value!=='detail';
   $('isolate').disabled=$('resetPlant').disabled=busy||!data;
   $('isolate').setAttribute('aria-pressed',String(boxing));
   $('isolate').textContent=boxing?'Cancel':region?'Redraw box':'Isolate plant';
   $('resetPlant').hidden=!region;
   $('assistHint').textContent=boxing?'Drag across the photo to enclose one whole plant.':
     region?(data&&!data.list.length?'No plant found. Try a tighter box.':'Box-assisted result · Counts and exports cover one plant only.'):
     'Optional · Isolate one plant by drawing a rectangle.';
   cv.classList.toggle('boxing',boxing);
 }
 function endBox(){
   startBox=null;boxing=false;assistState();
 }
 $('resetPlant').onclick=()=>load(source);
 $('isolate').onclick=()=>{
   if(boxing){endBox();draw();return;}
   boxing=true;original(false);assistState();draw();
 };
 function xy(e){
   const b=cv.getBoundingClientRect();
   return [Math.max(0,Math.min(w-1,Math.floor((e.clientX-b.left)*w/b.width))),
     Math.max(0,Math.min(h-1,Math.floor((e.clientY-b.top)*h/b.height)))];
 }
 function rectangle(e){
   const [x,y]=xy(e),[a,b]=startBox;
   return [Math.min(a,x),Math.min(b,y),Math.max(a,x)+1,Math.max(b,y)+1];
 }
 cv.onpointerdown=e=>{
   if(!boxing||busy||!e.isPrimary||e.button!==0)return;
   cv.setPointerCapture(e.pointerId);startBox=xy(e);
 };
 cv.onpointermove=e=>{
   if(!startBox||!e.isPrimary)return;
   const [a,b,r,d]=rectangle(e);
   draw();ctx.save();
   ctx.strokeStyle='#062c21';ctx.lineWidth=4;ctx.strokeRect(a,b,r-a,d-b);
   ctx.strokeStyle='#ffe04b';ctx.lineWidth=2;ctx.strokeRect(a,b,r-a,d-b);
   ctx.restore();
 };
 cv.onpointerup=e=>{
   if(!startBox||!e.isPrimary)return;
   const rect=rectangle(e);startBox=null;
   if(rect[2]-rect[0]<5||rect[3]-rect[1]<5){
     $('assistHint').textContent='Drag a larger box around a whole plant.';draw();return;
   }
   endBox();view='hier';load(source,'field',rect);
 };
 cv.onpointercancel=()=>{startBox=null;draw();};
 window.addEventListener('keydown',e=>{if(boxing&&e.key==='Escape'){endBox();draw();}});
 let w=600,h=600,worker=null,serial=0,busy=true;
 const isField=()=>kind==='field',isBox=()=>view==='plants'||view==='boxes';
 const leafMode=()=>view==='leaves'||view==='boxes';
 const nameOf=cls=>(isField()?fields:broad)[cls];
 const objects=()=>leafMode()?leaves:data;
 const setError=s=>{$('error').hidden=!s;$('error').textContent=s;};
 const profileName=()=>$('profile').selectedOptions[0].textContent;
 const tracing=()=>isField()&&['parents','blend','context','overlap','crowd','detail','stem'].includes($('profile').value)&&['leaves','links','hier'].includes(view);
 function activeView(){
   $('stemKey').hidden=!tracing();reviewHint();
   $('methodRow').hidden=!isField();
   if(!isField()&&!leafMode())view='leaves';
   for(const button of modes){
     button.hidden=!isField()&&!['leaves','boxes'].includes(button.dataset.view);
     button.setAttribute('aria-pressed',String(button.dataset.view===view));
   }
   $('viewTitle').textContent=views[view][0];
   $('whyTitle').textContent=views[view][1];
   $('why').textContent=views[view][2];
   $('scope').textContent=isField()?profileName()+'. '+(crowded()?'Automatic leaf separation. Use Inspect neighbors to zoom in.':$('profile').value==='detail'?'Select a plant to zoom in and inspect its leaves.':'Select a leaf to find its plant. Links are experimental.'):'Leaf study only. The training photos have leaf labels without parent plant IDs.';
   $('key').textContent=isField()?(view==='links'?'Colors group leaves by plant. Data exports include class names.':view==='leaves'||view==='boxes'?'Individual leaf colors repeat. Parent links are experimental.':'Teal marks maize. Orange marks possible weeds.'):'Teal marks soybean leaves. Orange marks cotton leaves. The two species can be confused.';
 }
 function setBusy(value,text=''){
   busy=value;assistState();$('loading').hidden=!value;$('loading').textContent=text;
   for(const id of ['original','save','plus','minus','fit','opacity','item','next'])$(id).disabled=value||!data;
   if(!value&&data)resize(false);
 }
 function resize(center=false){
   const f=$('frame');
   if(!f.clientWidth||!w||!h)return;
   const ratio=Math.min(f.clientWidth/w,f.clientHeight/h)*zoom;
   cv.style.width=Math.floor(w*ratio)+'px';cv.style.height=Math.floor(h*ratio)+'px';
   if(center){
     f.scrollLeft=(f.scrollWidth-f.clientWidth)/2;
     f.scrollTop=(f.scrollHeight-f.clientHeight)/2;
   }
   $('plus').disabled=busy||!data||zoom>=8;
   $('minus').disabled=$('fit').disabled=busy||!data||zoom===1;
 }
 new ResizeObserver(()=>resize()).observe($('frame'));
 $('plus').onclick=()=>{zoom=Math.min(8,zoom*2);resize(true);centerSelection();};
 $('minus').onclick=()=>{zoom=Math.max(1,zoom/2);resize(true);centerSelection();};
 $('fit').onclick=()=>{zoom=1;resize(true);reviewHint();};
 function original(flag){
   compare=flag;$('original').setAttribute('aria-pressed',String(compare));
   $('original').textContent=compare?'Show result':'Photo only';
   $('opacity').disabled=compare||busy||!data;
 }
 $('original').onclick=()=>{original(!compare);draw()};
 $('opacity').oninput=draw;
 function fillStats(){
   const list=data.list;
   const a=list.reduce((s,o)=>s+(o.cls===1),0),b=list.length-a;
   const n=w*h;
   let html='';
   if(view==='semantic'){
     const counts=[0,0,0];
     for(const c of data.semantic)counts[c]++;
     for(const c of [1,2,0])html+=tag(fields[c],pc(counts[c],n),c?colors[c]:null);
   }else if(view==='links'){
     html+=tag('Plants',list.length)+tag('Leaves',leaves.list.length)+tag('With leaves',list.filter(o=>o.count).length);
   }else{
     html+=tag(isField()?'Maize plants':'Soybean leaves',a,colors[1])+tag(isField()?'Weeds':'Cotton leaves',b,colors[2])+tag(isField()?'Linked leaves':'All leaves',leaves.list.length);
   }
   $('summary').innerHTML=html;
   if(region)$('key').textContent='Box-assisted · One plant only. '+$('key').textContent;
   if(isField()&&(crowded()||$('profile').value==='detail')&&list.length>320)
     $('key').textContent+=' Only the largest 320 plants were checked for leaves.';
 }
 const shortName=o=>leafMode()?(isField()?'Leaf':nameOf(o.cls))+' #'+o.id:(view==='links'?'Plant':nameOf(o.cls))+' #'+o.id;
 function fillItems(){
   const opt=$('item'),obj=objects(),isSem=view==='semantic';
   $('selectLabel').textContent=isSem?'Pixel labels':leafMode()?'Inspect a leaf':'Inspect a plant';
   opt.replaceChildren(new Option(isSem?'All classes':leafMode()?'All leaves':'All plants','0'));
   if(!isSem)for(const o of obj.list)opt.add(new Option(shortName(o),String(o.id)));
   opt.disabled=$('next').disabled=isSem||!obj.list.length;
   opt.value=String(chosen);
   report();
 }
 function report(){
   const o=objects().list[chosen-1];
   const parent=leafMode()&&isField()&&o?data.list[o.parent-1]:null;
   const focus=parent||(isField()&&!leafMode()&&view!=='semantic'?o:null);
   const chips=$('siblings');
   chips.replaceChildren();
   const note=$('stemInfo');
   note.hidden=!tracing()||!leaves.list.length;
   if(!note.hidden){
     const fmt=p=>'('+p.join(', ')+')';
     note.textContent=o?.base?'Visible base '+fmt(o.base)+' · Junction '+fmt(o.junction)+' · Gap '+o.gapPx.toFixed(1)+' px':
       o?.junction?'Estimated junction '+fmt(o.junction)+' on the analysis grid.':
       'Preview of up to four large plants. Select a plant or leaf to isolate its connections.';
   }
   $('relations').hidden=!focus;
   $('trace').hidden=!parent;
   $('zoomPlant').onclick=()=>{
     if(!focus||busy||!data)return;
     const [a,b,c,d]=focus.box;
     zoom=Math.min(8,Math.max(2,Math.floor(.78*Math.min(w/(c-a),h/(d-b)))));
     resize();centerSelection(focus);
     if(window.innerWidth<=670)$('frame').scrollIntoView({block:'center'});
   };
   if(focus&&focus.count){
     if(parent){
       $('trace').textContent='Show parent plant #'+parent.id+' →';
       $('trace').onclick=()=>jump('hier',parent.id);
     }
     for(const leaf of leaves.list)if(leaf.parent===focus.id){
       const chip=document.createElement('button');
       chip.type='button';chip.textContent='Leaf '+leaf.id;
       chip.setAttribute('aria-pressed',String(leafMode()&&leaf.id===chosen));
       chip.onclick=()=>jump('leaves',leaf.id);
       chips.append(chip);
     }
   }
   $('detail').textContent=view==='semantic'?'Cover is measured on the analysis grid.':o?
      o.area.toLocaleString('en-US')+' pixels · '+(o.box[2]-o.box[0])+' × '+(o.box[3]-o.box[1])+' px'+
      (leafMode()?(parent?' · '+nameOf(parent.cls)+' #'+parent.id:''):' · '+o.count+' linked '+(o.count===1?'leaf':'leaves')):
      !objects().list.length?'No instances in this view. Try a closer overhead photo.':
      leafMode()?'Select a leaf to inspect its area.':'Select a plant in the photo or use this list.';
 }
 function centerSelection(obj=chosen&&objects().list[chosen-1]){
   if(!obj||zoom===1)return;
   const [a,b,c,d]=obj.box,f=$('frame');
   f.scrollLeft=(a+c)*cv.clientWidth/(2*w)-f.clientWidth/2;
   f.scrollTop=(b+d)*cv.clientHeight/(2*h)-f.clientHeight/2;
 }
 function jump(target,id){
   if(busy||!data)return;
   view=target;show();choose(id);
   centerSelection();
   if(window.innerWidth<=670)$('frame').scrollIntoView({block:'center'});
 }
 function choose(id){
   chosen=id;$('item').value=String(id);original(false);report();draw();centerSelection();
 }
 $('item').onchange=()=>choose(+$('item').value);
 $('next').onclick=()=>choose((chosen%objects().list.length)+1);
 cv.onclick=e=>{
   if(boxing||busy||!data||view==='semantic')return;
   const b=cv.getBoundingClientRect(),x=Math.floor((e.clientX-b.left)*w/b.width),y=Math.floor((e.clientY-b.top)*h/b.height);
   const obj=objects();
   let id=obj.ids[y*w+x]||0;
   if(!id&&isBox()){
     const hits=obj.list.filter(({box:[l,t,r,b]})=>x>=l&&x<r&&y>=t&&y<b);
     id=hits.sort((a,b)=>a.area-b.area)[0]?.id||0;
   }
   choose(chosen===id?0:id);
 };
 function show(){
   chosen=0;original(false);activeView();$('output').onchange();
   if(!busy&&data){fillStats();fillItems();draw();}
 }
 for(const button of modes)button.onclick=()=>{view=button.dataset.view;show();};

 function draw(){
   if(!data||busy)return;
   ctx.globalAlpha=1;
   ctx.drawImage(raw,0,0);
   if(compare||boxing)return;
   const alpha=Number($('opacity').value)/100;
   if(!alpha)return;
   const active=objects(),isLeaf=leafMode();
   const tone=part=>view==='links'?sampleTone(part.id):mix(colors[part.cls],((part.id*13)%7-3)*14);
   if(isBox()){
     const boxes=active.list.slice().sort((a,b)=>(a.id===chosen)-(b.id===chosen));
     ctx.lineJoin='round';
     for(const part of boxes){
       const [x,y,r,b]=part.box,selected=part.id===chosen;
       ctx.globalAlpha=alpha*((chosen&&!selected) ? .35 : 1);
       const color=selected?[255,255,255]:isLeaf&&isField()?sampleTone(part.id):colors[part.cls];
       ctx.strokeStyle='#062c21';ctx.lineWidth=selected?5:3;
       ctx.strokeRect(x+.5,y+.5,Math.max(1,r-x-1),Math.max(1,b-y-1));
       ctx.strokeStyle=colorHex(color);ctx.lineWidth=selected?3:1.75;
       ctx.strokeRect(x+.5,y+.5,Math.max(1,r-x-1),Math.max(1,b-y-1));
       if(selected){
         ctx.font='600 13px "Segoe UI",sans-serif';
         const label=shortName(part),width=Math.ceil(ctx.measureText(label).width+14);
         const l=Math.max(0,Math.min(w-width,x)),top=y>25?y-24:Math.min(y+2,h-23);
         ctx.globalAlpha=1;ctx.fillStyle='#103e33';ctx.fillRect(l,top,width,22);ctx.fillStyle='white';ctx.fillText(label,l+7,top+15);
       }
     }
     ctx.globalAlpha=1;
     return;
   }
   const dst=layer.getContext('2d');
   const image=dst.createImageData(w,h),pixels=image.data;
   const pal=[null,...active.list.map(o=>isLeaf&&isField()?sampleTone(o.id):tone(o))];
   const edge=(ids,i,id)=>i<w||i>=ids.length-w||i%w===0||i%w===w-1||ids[i-1]!==id||ids[i+1]!==id||ids[i-w]!==id||ids[i+w]!==id;
   const hierarchy=view==='links'||view==='hier';
   for(let i=0;i<w*h;i++){
     const id=active.ids[i],cls=data.semantic[i];
     const k=4*i;
     let c,weight=1;
     if(view==='semantic'){
       if(!cls)continue;
       c=colors[cls];
     }else{
       if(!id)continue;
       c=pal[id];
       const outline=edge(active.ids,i,id);
       if(hierarchy){
         const l=leaves.ids[i];
         if(!l)weight=.42;
         else if(edge(leaves.ids,i,l)){c=[254,255,236];weight=1.35;}
         else weight=.65+((l*13)%5)*.11;
       }
       if(outline){
         c=chosen===id?[255,255,255]:view==='links'||isLeaf&&isField()?[16,39,35]:colors[active.list[id-1].cls];
         weight=1.5;
       }
       if(chosen&&id!==chosen)weight*=.16;
     }
     pixels[k]=c[0];pixels[k+1]=c[1];pixels[k+2]=c[2];
     pixels[k+3]=Math.min(255,255*alpha*weight);
   }
   dst.putImageData(image,0,0);
   ctx.drawImage(layer,0,0);
   if(tracing()&&$('showStem').checked)drawConnections(alpha);
 }
 $('showStem').onchange=draw;
 function drawConnections(alpha){
   const parents=chosen?null:new Set(data.list.filter(p=>p.count).sort((a,b)=>b.area-a.area).slice(0,4).map(p=>p.id));
   const parts=leaves.list.filter(o=>chosen?(leafMode()?o.id:o.parent)===chosen:parents.has(o.parent));
   const hubs=new Set(parts.map(o=>o.parent));
   if(chosen&&!leafMode())hubs.add(chosen);
   ctx.save();
   ctx.globalAlpha=Math.min(1,1.65*alpha);
   ctx.translate(.5,.5);
   ctx.lineCap=ctx.lineJoin='round';
   const ink='#092821';
   for(const o of parts){
     ctx.beginPath();ctx.moveTo(...o.interior);ctx.lineTo(...o.base);ctx.lineTo(...o.junction);
     ctx.lineWidth=chosen?4:3;ctx.strokeStyle=ink;ctx.stroke();
     ctx.lineWidth=chosen?2:1.4;ctx.strokeStyle='#fffef0';ctx.stroke();
   }
   function point([x,y],r,color,diamond=false){
     ctx.beginPath();
     if(diamond){
       ctx.moveTo(x,y-r);ctx.lineTo(x+r,y);ctx.lineTo(x,y+r);ctx.lineTo(x-r,y);ctx.closePath();
     }else ctx.arc(x,y,r,0,2*Math.PI);
     ctx.fillStyle=color;ctx.fill();ctx.strokeStyle=ink;ctx.lineWidth=1.35;ctx.stroke();
   }
   for(const o of parts)point(o.interior,chosen?2.8:2,'white');
   for(const o of parts)point(o.base,chosen?3.6:2.7,'#ff7566');
   for(const id of hubs)point(data.list[id-1].junction,chosen?5.5:4.5,'#ffe04b',true);
   ctx.restore();
 }
 function analyze(pic,key,seq){
   if(seq!==serial)return;
   const ow=pic.naturalWidth,oh=pic.naturalHeight;
   if(!ow||!oh||ow*oh>50000000)throw Error('Use an image of up to 50 megapixels.');
   const scale=Math.min(1,(isField()?600:544)/Math.max(ow,oh));
   w=Math.max(1,Math.round(ow*scale));h=Math.max(1,Math.round(oh*scale));
   for(const c of [raw,cv,layer]){c.width=w;c.height=h;}
   const input=raw.getContext('2d',{willReadFrequently:true});
   input.fillStyle='white';input.fillRect(0,0,w,h);
   input.imageSmoothingQuality='high';input.drawImage(pic,0,0,w,h);
   ctx.drawImage(raw,0,0);resize(true);
   const pixels=input.getImageData(0,0,w,h).data;
   $('caption').textContent=(key?examples[key][1]:'Your photo')+' · '+ow+' × '+oh+' px · Analysis grid '+w+' × '+h+' px'+(isField()?' · '+profileName():'');
   if(region)$('caption').textContent+=' · Box-assisted';
   if(!worker)worker=new Worker('seven/worker.js?v=7');
   worker.onerror=()=>failure(seq,'The browser worker could not start. Open the live site in a current browser and try again.');
   worker.onmessage=({data:reply})=>{
     if(seq!==serial)return;
     if(reply.status){$('loading').textContent=reply.status;return;}
     if(reply.error)return failure(seq,'The model files could not be loaded or verified. Check the connection and reopen the photo.');
     data=reply.result;pipeline=reply.pipeline;
     leaves=reply.leaves||data;
     if(isField()){
       for(const p of data.list)p.count=0;
       for(const l of leaves.list)data.list[l.parent-1].count++;
     }
     if(crowded()){
       groups=neighbors();
       joined=data.list.filter(p=>p.sourceMasks>1).sort((a,b)=>b.area-a.area);
     }
     setBusy(false);show();
     if(region&&view==='hier'&&data.list.length){
       choose(1);$('zoomPlant').click();
     }
   };
   worker.postMessage({kind,w,h,pixels,box:region,profile:$('profile').value},[pixels.buffer]);
 }
 function failure(seq,message){
   if(seq!==serial)return;
   if(worker)worker.terminate();
   worker=null;data=null;leaves=null;
   setBusy(false);setError(message);
   $('summary').textContent='No result';
   $('detail').textContent='Try a different photo or example.';
 }
 async function load(value,target=kind,box=null){
   region=box;startBox=null;boxing=false;groups=[];groupIndex=0;joined=[];joinIndex=0;
   const seq=++serial;
   const key=typeof value==='string'?value:null;
   if(busy&&worker){worker.terminate();worker=null;}
   if(key)target=examples[key][2];
   if(target!==kind){view=target==='soy'?'leaves':'hier';}
   kind=target;source=value;
   $('domain').value=kind;
   for(const b of samples)b.setAttribute('aria-pressed',String(b.dataset.photo===key));
   data=null;leaves=null;chosen=0;zoom=1;
   $('stemInfo').hidden=true;$('relations').hidden=true;$('siblings').replaceChildren();
   ctx.clearRect(0,0,cv.width,cv.height);raw.width=0;layer.width=0;
   $('summary').replaceChildren();$('item').replaceChildren();$('caption').textContent='';
   $('detail').textContent='Waiting for results…';
   setError('');original(false);setBusy(true,'Reading the photo…');activeView();
   let blob;
   try{
     if(!key){
       if(!value||!['image/png','image/jpeg','image/webp'].includes(value.type)||value.size<1||value.size>33554432)throw Error('Choose a JPEG, PNG or WebP file up to 32 MB.');
       blob=URL.createObjectURL(value);
     }
     const picture=new Image();
     picture.src=key?examples[key][0]:blob;
     await picture.decode();
     analyze(picture,key,seq);
   }catch(e){failure(seq,e.message.startsWith('Choose ')||e.message.startsWith('Use an image')?e.message:'Could not read the photo. Try a smaller JPEG, PNG or WebP in a recent browser.');}
   finally{if(blob)URL.revokeObjectURL(blob);}
 }
 for(const button of samples)button.onclick=()=>load(button.dataset.photo);
 $('profile').onchange=()=>{if(isField()&&source)load(source,'field');};
 $('domain').onchange=()=>{
   const domain=$('domain').value;
   load(source instanceof File?source:domain==='field'?'row':'cotton',domain);
 };
 $('open').onclick=()=>$('file').click();
 $('file').onchange=()=>{
   const f=$('file').files[0];$('file').value='';
   if(f)load(f);
 };
 for(const name of ['dragenter','dragover'])window.addEventListener(name,e=>{
   e.preventDefault();document.body.classList.add('drop');
 });
 window.addEventListener('dragleave',e=>{if(!e.relatedTarget)document.body.classList.remove('drop')});
 window.addEventListener('drop',e=>{
   e.preventDefault();document.body.classList.remove('drop');
   if(e.dataTransfer.files.length===1)load(e.dataTransfer.files[0]);
   else setError('Drop one image at a time.');
 });

 const help={
   view:'Saves the current overlay or original at analysis resolution.',
   csv:'Objects, scores and areas. Profiles with stem links include points and gaps in grid pixels.',
   labels:'Plant and leaf instances. Red stores class, green + 256 × blue stores ID. For all semantic pixels, use JSON.',
   json:'All IDs, parent links, available endpoints and mask runs. Grid coordinates start at zero.'
 };
 $('output').onchange=()=>{
   const value=$('output').value;
   $('exportHelp').textContent=value==='labels'&&!isField()?'Leaf IDs only. Red stores class, green + 256 × blue stores each leaf ID.':help[value];
 };
 function idsPNG(){
   const out=document.createElement('canvas'),sheets=isField()?[data,leaves]:[leaves];
   out.width=w*sheets.length;out.height=h;
   const c=out.getContext('2d',{alpha:false});
   sheets.forEach(({ids,list},n)=>{
     const frame=c.createImageData(w,h),p=frame.data;
     for(let i=0;i<ids.length;i++){
       const id=ids[i],k=4*i;
       p[k]=id?list[id-1].cls:0;p[k+1]=id&255;p[k+2]=id>>8;p[k+3]=255;
     }
     c.putImageData(frame,n*w,0);
   });
   return out;
 }
 function runs(arr){
   const out=[];
   for(let i=0;i<arr.length;){
     const n=arr[i],start=i++;
     while(i<arr.length&&arr[i]===n)i++;
     out.push(n,i-start);
   }
   return out;
 }
 function json(){
   const pack=o=>({objects:o.list,runs:runs(o.ids)});
   return JSON.stringify({source:'Field Scout Pro · Seven views',mode:kind,pipeline,width:w,height:h,...(region?{promptBox:region}:{}),
     classes:isField()?fields:broad,coordinates:'xyxy, zero based, end exclusive',encoding:'alternating ID and length, row major',
     semantic:runs(data.semantic),plants:isField()?pack(data):null,leaves:pack(leaves)});
 }
 function csv(){
   const rows=[['mode','pipeline','grid_w','grid_h','plants','leaves','type','id','class','parent_id','leaf_count','area_px','mean_score','left','top','right_exclusive','bottom_exclusive','junction_x','junction_y','base_x','base_y','interior_x','interior_y','gap_px']];
   const common=[kind,pipeline,w,h,isField()?data.list.length:'',leaves.list.length];
   for(const [name,parts] of [['plant',isField()?data.list:[]],['leaf',leaves.list]]){
     for(const o of parts)rows.push([...common,name,o.id,nameOf(o.cls),o.parent||'',o.count??'',o.area,o.score.toFixed(5),...o.box,
       ...(o.junction||['','']),...(o.base||['','']),...(o.interior||['','']),o.gapPx??'']);
   }
   if(rows.length===1)rows.push([...common,'none',...Array(rows[0].length-common.length-1).fill('')]);
   return rows.map(a=>a.join(',')).join('\r\n')+'\r\n';
 }
 $('save').onclick=async()=>{
   if(!data||busy)return;
   if(boxing){endBox();draw();}
   try{
     const type=$('output').value;
     const ext=['labels','view'].includes(type)?'png':type;
     const name='field-scout-'+kind+'-'+(isField()?$('profile').value+(region?'-box-':'-'):'')+(type==='view'?(compare?'original':view):type)+'.'+ext;
     const blob=type==='json'?new Blob([json()],{type:'application/json'}):
       type==='csv'?new Blob([csv()],{type:'text/csv;charset=utf-8'}):
       await new Promise(resolve=>(type==='labels'?idsPNG():cv).toBlob(resolve,'image/png'));
     if(!blob)throw Error();
     const url=URL.createObjectURL(blob),a=document.createElement('a');
     a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();
     setTimeout(()=>URL.revokeObjectURL(url),20000);
   }catch{setError('The export could not be prepared. Please try another format.');}
 };
 $('output').onchange();
 if(location.hash==='#context')$('profile').value='context';
 if(location.hash==='#parents')$('profile').value='parents';
 if(location.hash==='#blend')$('profile').value='blend';
 if(location.hash==='#overlap')$('profile').value='overlap';
 if(location.hash==='#crowd')$('profile').value='crowd';
 load('row');
})();
