(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const buttons = [...document.querySelectorAll('button[data-view]')];
  const descriptions = {
    plants:['Plant detection','Each box marks one detected plant. Select a plant to inspect its label and score.'],
    leaves:['Leaf detection','One box per predicted beet leaf. Colors group leaves by parent. Unmatched leaves have a white box.'],
    sem:['Semantic segmentation','Cover uses each class’s share of the photo. The uncolored area is background, including soil and any missed plants.'],
    pan:['Panoptic segmentation','Each plant has its own ID. Shades distinguish individual plants within each class.'],
    leaf:['Leaf instances','Each colored region follows a predicted beet leaf. Select a linked leaf to see its area and parent.'],
    hier:['Plants and their leaves','Select a plant to check its name. Sugar beets also show linked leaves.'],
    agn:['Class-agnostic hierarchy','Links use overlap with any plant. The model learned from beet leaves only. Links to other species are experimental.']
  };
  const colors=['#27f1d0','#ffba46','#b39aff','#ff8393','#64bdff','#d0f977','#ec8ee9','#ff966c','#8ed8ac','#f7ec6a','#83a3ff','#fe709e','#f9b99c','#c89afb','#04dbef'];
  const beet=['#2ceac3','#5fe3f6','#8cde99','#44bffd','#cbef83'];
  const otherCrop=['#6596ff','#7893ff','#9281ff','#5b78f4','#b09aff'];
  const beetChecked=['#2ceac3','#7ceda2','#5aead7','#6ee984','#99dfb5'];
  const weed=['#ff9b44','#ffcf4f','#ff786c','#ffb181'];
  const rgb=hex=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16));
  const pct=(n,total=1)=>total?(100*n/total).toFixed(n&&100*n/total<.01?3:2)+'%':'—';
  const report=(label,value)=>'<div class="reading"><span>'+label+'</span><strong>'+value+'</strong></div>';
  const key=(style,title)=>'<span class="legend"><i class="'+style+'"></i>'+title+'</span>';
  const metric=(id,style,title,n)=>'<div class="count">'+key(style,title)+'<strong id="'+id+'">'+n+'</strong></div>';
  const delay=()=>new Promise(resolve=>setTimeout(resolve,16));
  const scene=$('scene').getContext('2d'),zoom=$('zoom').getContext('2d');
  const layer=document.createElement('canvas'),detail=document.createElement('canvas');
  const initial={pc:Math.round((window.Pro?.pc??.35)*100),wc:Math.round((window.Pro?.wc??window.Pro?.pc??.35)*100),lc:Math.round((window.Pro?.lc??.32)*100)};
  const countLC=Math.round((window.Pro?.countLC??initial.lc/100)*100);
  $('presets').hidden=countLC===initial.lc;
  const filters=()=>[Number($('pc').value)/100,Number($('lc').value)/100,noClass(),Number($('wc').value)/100];
  const hierarchical=()=>mode==='hier'||mode==='agn';
  const leafOnly=()=>mode==='leaf'||mode==='leaves';
  const noClass=()=>mode==='agn';
  const className=p=>p.weed?'Weed':p.otherCrop?'Other crop':'Sugar beet';
  const optionName=p=>{
    if(noClass())return 'Plant #'+p.id;
    if(!showCrops()||p.weed)return className(p)+' #'+p.id;
    const r=cropIdentification(p);
    return (r.top[0]?.common||'Unidentified crop')+(r.uncertain&&!r.unavailable?' ?':'')+' #'+p.id;
  };
  const showCrops=()=>!!state?.item.checked&&!noClass();
  const selectedPhoto=()=>items[index] || {
    name:'',enhanced:$('distantWeeds').checked,checked:$('cropCheck').checked,
    detector:$('cropDetector').checked,overlap:$('overlap').checked,detail:$('detail').checked
  };
  const scanMode=t=>t.source==='crop'?'crop-close-up':t.enhanced===undefined?'close-up':t.overlap?'overlap':t.detector?'detector':t.checked?'checked':t.enhanced?'distant':'standard';
  let items=[],index=0,mode='plants',state=null,working=false,saving=false;
  function notice(message){
    $('notice').hidden=!message;
    $('message').textContent=message;
  }
  function counts(r){
    let b=0,w=0,o=0,bpx=0,wpx=0,opx=0;
    for(const p of r.plantList)if(p.weed){w++;wpx+=p.px}else if(p.otherCrop){o++;opx+=p.px}else{b++;bpx+=p.px}
    return {b,w,o,bpx,wpx,opx,total:r.width*r.height,n:r.leafList.length,u:r.unlinked};
  }
  const cropNames=['Maize','Sugar beet','Pea','Pumpkin','Potato','Sunflower','Faba bean','Soybean'];
  const cropFields=cropNames.map(name=>name.toLowerCase().replaceAll(' ','_'));
  function groupCrops(r){
    const groups=new Map(),uncertain=[],nearby=[];
    let total=0;
    for(const p of r.plantList){
      if(p.weed)continue;
      const result=cropIdentification(p),name=result.top[0]?.common;
      const label=cropNames.includes(name)?name:'Unidentified';
      if(!groups.has(label))groups.set(label,[]);
      groups.get(label).push(p.id);
      if(p.nearbyCrop)nearby.push(p.id);
      if(result.uncertain&&label!=='Unidentified')uncertain.push(p.id);
      total++;
    }
    return {groups,uncertain,nearby,total};
  }
  function cycleCrops(r,ids){
    if(!state||!showCrops()||state.r!==r||!ids.length)return;
    state.selected=ids.find(i=>i>state.selected)||ids[0];state.focus=0;render();
    $('fieldCrop').scrollIntoView({block:'nearest'});
  }
  function updateStats(r){
    const {b,w,o,bpx,wpx,opx,total,n,u}=counts(r);
    const covered=bpx+opx+wpx;
    const cropMetric=showCrops()?metric('crops','crops','Crops',b+o)+'<span id="beets" hidden>'+b+'</span><span id="otherCrops" hidden>'+o+'</span>':metric('beets','beet','Sugar beets',b);
    $('counts').innerHTML=(noClass()?metric('plants','id','Plants',b+o+w):cropMetric+metric('weeds','weed','Weeds',w))+metric('leaves','id','Leaves',n);
    const tally=$('cropTally'),review=$('reviewCrops');
    const comparison=$('comparison'),inspect=$('inspectAdded');
    comparison.hidden=!showCrops()||!state.item.overlap||r.previousCrops==null;
    inspect.hidden=true;inspect.onclick=null;
    if(!comparison.hidden){
      const ids=r.plantList.filter(p=>!p.weed&&p.extraCrop).map(p=>p.id);
      const diff=b+o-r.previousCrops;
      $('comparedVersion').textContent=state.item.detail?'Multi-Crop Edition':'Overlap Edition';
      $('previousCrops').textContent=r.previousCrops;
      $('currentCrops').textContent=b+o;
      $('addedCrops').textContent=ids.length;
      $('countDelta').textContent=diff?(diff>0?'+':'')+diff+' crop'+(Math.abs(diff)===1?'':'s'):'Same total';
      if(ids.length){inspect.hidden=false;inspect.onclick=()=>{if(cropping)setCrop(false);mode='plants';$('raw').checked=false;if(!Number($('opacity').value))$('opacity').value=70;cycleCrops(r,ids)}}
    }
    const tinyBtn=$('inspectTiny');
    tinyBtn.hidden=true;tinyBtn.onclick=null;
    if(showCrops()&&state.item.detail){
      const ids=r.plantList.filter(p=>p.weed&&Detail.edge(p.box)<30).map(p=>p.id);
      if(ids.length){
        tinyBtn.hidden=false;tinyBtn.innerHTML='<span>Inspect tiny weeds</span><strong>'+ids.length+' →</strong>';
        tinyBtn.onclick=()=>{
          if(!state||!showCrops()||state.r!==r)return;
          if(cropping)setCrop(false);mode='plants';$('raw').checked=false;
          if(!Number($('opacity').value))$('opacity').value=70;
          state.selected=ids.find(i=>i>state.selected)||ids[0];state.focus=0;
          render();$('zoom').scrollIntoView({block:'nearest'});
        };
      }
    }
    const checkNearby=$('nearbyCrops'),nearbyCount=$('nearbyCount');
    checkNearby.hidden=true;checkNearby.onclick=null;checkNearby.removeAttribute('aria-label');nearbyCount.textContent='';
    review.hidden=true;review.textContent='';review.onclick=null;
    tally.replaceChildren();tally.hidden=!showCrops()||!(b+o);
    if(!tally.hidden){
      const {groups,uncertain,nearby}=groupCrops(r);
      const title=document.createElement('span');title.className='tallyTitle';title.textContent='Estimated crop counts';tally.append(title);
      for(const [label,ids] of [...groups].sort((a,b)=>b[1].length-a[1].length||a[0].localeCompare(b[0]))){
        const btn=document.createElement('button'),qty=document.createElement('strong');
        btn.textContent=label;qty.textContent=ids.length;btn.append(qty);btn.title='Inspect '+label+' in this photo';
        btn.setAttribute('aria-label',label+' · '+ids.length+' · Inspect next plant');
        btn.onclick=()=>cycleCrops(r,ids);
        tally.append(btn);
      }
      if(uncertain.length){
        review.hidden=false;
        review.textContent='Review '+uncertain.length+' uncertain '+(uncertain.length===1?'name':'names')+' →';
        review.onclick=()=>cycleCrops(r,uncertain);
      }
      if(state.item.overlap){
        nearbyCount.textContent=String(nearby.length);
        checkNearby.hidden=false;checkNearby.disabled=!nearby.length;
        checkNearby.setAttribute('aria-label',nearby.length?'Nearby crops · '+nearby.length+' · Review next overlapping box':'No nearby crop boxes found');
        checkNearby.onclick=()=>{
          if(!state||!showCrops()||state.r!==r||!nearby.length)return;
          if(cropping)setCrop(false);
          mode='plants';$('raw').checked=false;
          if(!Number($('opacity').value))$('opacity').value=70;
          state.selected=nearby.find(i=>i>state.selected)||nearby[0];state.focus=0;
          render();$('zoom').scrollIntoView({block:'nearest'});
        };
      }
    }
    $('match').innerHTML=(n-u)+' linked leaves · <span id="unlinked">'+u+'</span> unlinked';
    $('cb').style.width=100*(noClass()?covered:bpx)/total+'%';
    $('co').style.width=(showCrops()?100*opx/total:0)+'%';
    $('cw').style.width=(noClass()?0:100*wpx/total)+'%';
    $('coverage').innerHTML=(noClass()?report('Plant cover',pct(covered,total)):report(showCrops()?'Crop cover':'Beet cover',pct(bpx+opx,total))+report('Weed cover',pct(wpx,total)))+report('Background',pct(total-covered,total));
  }
  function drawMask(target,kind){
    const {r,selected,focus,leafPalette}=state;
    const {plants,leaves,width:W,height:H}=r;
    const close=kind==='close', byId=kind==='leaf', hier=kind==='hier'||kind==='agn';
    const plantColors=[null,...r.plantList.map(p=>{
      const palette=noClass()?colors:p.weed?weed:p.otherCrop?otherCrop:showCrops()?beetChecked:beet;
      return rgb(palette[kind==='sem'?0:(p.id-1)%palette.length]);
    })];
    if(target.width!==W||target.height!==H){target.width=W;target.height=H}
    const ctx=target.getContext('2d'),out=ctx.createImageData(W,H),d=out.data;
    const edge=Math.max(1,Math.round(Math.max(W,H)/640));
    const pixelAlpha=close?196:Math.round(Number($('opacity').value)*2.55);
    for(let i=0;i<plants.length;i++){
      const pi=plants[i],li=leaves[i],active=pi===selected;
      if(byId?!li:!pi||close&&!active)continue;
      const byLeaf=li&&(byId||((close||hier)&&active&&r.leafList[li-1].parent===pi));
      const c=byLeaf?leafPalette[li]:plantColors[pi];
      const m=byLeaf?leaves:plants,v=m[i];
      const end=kind!=='sem'&&(i%W<edge||i%W>=W-edge||m[i-edge]!==v||m[i+edge]!==v||m[i-W*edge]!==v||m[i+W*edge]!==v);
      const k=4*i,focused=byLeaf&&li===focus;
      const scale=(end&&byLeaf)?0.38:(focus&&byLeaf&&active&&!focused)?0.48:1;
      for(let j=0;j<3;j++)d[k+j]=end&&focused?255:c[j]*scale;
      d[k+3]=end?Math.min(255,pixelAlpha*1.6):hier&&!active?pixelAlpha*.82:pixelAlpha;
    }
    ctx.putImageData(out,0,0);
  }
  function box(r,c,line){
    const [x,y,a,b]=r;
    scene.strokeStyle='#0a1e18ce';scene.lineWidth=line*1.95;scene.strokeRect(x,y,a-x,b-y);
    scene.strokeStyle=c;scene.lineWidth=line;scene.strokeRect(x,y,a-x,b-y);
  }
  function brackets(p){
    const {width:W,height:H}=state.r;
    let [x,y,a,b]=p.box;
    const t=Math.max(.2,Math.max(W,H)/1024);
    x=Math.max(5*t,x-10*t);a=Math.min(W-5*t,a+10*t);
    y=Math.max(5*t,y-10*t);b=Math.min(H-5*t,b+10*t);
    const s=Math.min(28*t,(a-x)/3,(b-y)/3);
    scene.beginPath();
    for(const [xx,yy,sx,sy] of [[x,y,1,1],[x,b,1,-1],[a,y,-1,1],[a,b,-1,-1]]){
      scene.moveTo(xx+s*sx,yy);scene.lineTo(xx,yy);scene.lineTo(xx,yy+s*sy);
    }
    scene.strokeStyle='#0f251f';scene.lineWidth=8*t;scene.stroke();
    scene.strokeStyle='#fffef5';scene.lineWidth=4*t;scene.stroke();
  }
  function drawPhoto(){
    if(!state)return;
    const {r,pic,selected,focus}=state;
    const line=Math.max(1,Math.max(r.width,r.height)/282);
    scene.drawImage(pic,0,0);
    if($('raw').checked||Number($('opacity').value)===0)return;
    if(mode==='plants'||mode==='leaves'){
      scene.save();scene.globalAlpha=Math.min(1,Number($('opacity').value)/70);
      if(mode==='plants')r.plantList.forEach(o=>box(o.box,o.weed?weed[0]:o.otherCrop?otherCrop[0]:beet[0],line));
      else r.leafList.forEach(o=>box(o.box,o.parent?colors[o.parent%colors.length]:'#fff',o.id===focus?line*1.7:line*.8));
      scene.restore();
    }else{
      drawMask(layer,mode);
      scene.drawImage(layer,0,0);
    }
    if(selected&&(hierarchical()||(state.item.enhanced&&mode==='plants'&&(showCrops()||r.plantList[selected-1].weed))))brackets(r.plantList[selected-1]);
  }
  function neighbors(r,p){
    if(!showCrops()||!state.item.overlap||!p||p.weed||!p.nearbyCrop)return [];
    const [x,y,a,b]=p.box,area=(a-x)*(b-y);
    return r.plantList.filter(q=>{
      if(q===p||q.weed||!q.nearbyCrop)return false;
      const [l,t,u,v]=q.box;
      const common=Math.max(0,Math.min(a,u)-Math.max(x,l))*Math.max(0,Math.min(b,v)-Math.max(y,t));
      return common>0&&common*10>=Math.min(area,(u-l)*(v-t));
    });
  }
  function inspect(){
    const {r,pic,selected}=state, p=r.plantList[selected-1];
    const close=neighbors(r,p);
    $('nearbyNote').hidden=!close.length;
    $('neighbor').onclick=null;$('neighbor').textContent='';
    $('nextCrop').hidden=!showCrops()||!r.plantList.some(o=>!o.weed&&o.id!==selected);
    $('nextWeed').hidden=noClass()||!r.plantList.some(o=>o.weed&&o.id!==selected);
    showFieldCrop(showCrops()&&p&&!p.weed?p:null);
    $('inspectWeed').hidden=!p||!p.weed||noClass();
    showFieldSpecies($('inspectWeed').hidden?null:p);
    $('empty').hidden=!!p;$('inspector').hidden=!p;
    if(!p){
      $('empty').textContent='No plants found at this confidence. Lower the plant threshold or try a closer overhead photo.';
      return;
    }
    const showLeaves=(hierarchical()||leafOnly())&&p.leaves.length>0;
    if(!showLeaves||!p.leaves.includes(state.focus))state.focus=0;
    $('plant').value=p.id;
    $('leafPicker').hidden=!showLeaves;
    $('zoom').classList.toggle('pick',showLeaves);
    const label=optionName(p);
    const focus=r.leafList[state.focus-1];
    if(showLeaves){
      $('leafChoice').replaceChildren(new Option('All linked leaves ('+p.leaves.length+')',0),...p.leaves.map(i=>new Option('Leaf #'+i,i)));
      $('leafChoice').value=state.focus;
      $('leafRead').innerHTML=focus?report('Leaf confidence',Math.round(100*focus.score)+'%')+report('Leaf area',focus.px.toLocaleString('en-US')+' px²')+report('Share of plant',pct(focus.px,p.px)):'';
    }
    drawMask(detail,'close');
    const [x,y,a,b]=p.box;
    const span=Math.min(Math.max(r.width,r.height),Math.max(30,Math.max(a-x,b-y)*(close.length?1.85:1.25)));
    const start=(center,dim)=>dim<span?(dim-span)/2:Math.max(0,Math.min(dim-span,center-span/2));
    const xx=start((x+a)/2,r.width),yy=start((y+b)/2,r.height);
    state.zoomRect={xx,yy,span};
    zoom.clearRect(0,0,540,540);
    zoom.drawImage(pic,xx,yy,span,span,0,0,540,540);
    zoom.fillStyle='rgba(6,21,17,.4)';zoom.fillRect(0,0,540,540);
    zoom.drawImage(detail,xx,yy,span,span,0,0,540,540);
    if(close.length){
      const scale=540/span;
      zoom.save();
      zoom.setLineDash([14,9]);
      for(const q of close){
        const [l,t,u,v]=q.box;
        const rect=[(l-xx)*scale,(t-yy)*scale,(u-l)*scale,(v-t)*scale];
        zoom.strokeStyle='#142d39';zoom.lineWidth=7;zoom.strokeRect(...rect);
        zoom.strokeStyle='#fffcde';zoom.lineWidth=4;zoom.strokeRect(...rect);
      }
      zoom.restore();
      const q=close.find(q=>q.id>selected)||close[0];
      $('neighbor').textContent='Inspect neighbor #'+q.id+' →';
      $('neighbor').onclick=()=>{
        if(!state||!showCrops()||state.r!==r)return;
        state.selected=q.id;state.focus=0;render();
      };
    }
    $('zoom').setAttribute('aria-label',label+' enlarged, '+p.leaves.length+' linked leaves');
    const count=noClass()?p.leaves.length||'—':p.weed||p.otherCrop?'—':p.leaves.length;
    const prior=showCrops()&&typeof p.priorWeed==='boolean'?(p.priorWeed?'Weed':'Sugar beet'):'';
    const source=(showCrops()&&state.item.detector&&p.cropDetector?report('Crop detector','Used'):'')+
      (showCrops()&&state.item.overlap&&!p.weed&&p.overlapModel?report('Overlap model',p.extraCrop?'New crop box':'Used'):'')+
      (showCrops()&&state.item.detail&&p.potatoReview?report('Potato check','Reviewed'):'')+
      (showCrops()&&state.item.detail&&p.weed&&Detail.edge(p.box)<30?report('Tiny weed',Detail.edge(p.box)+' px'):'');
    const change=prior&&prior!==className(p)?report('Initial label',prior):'';
    const check=showCrops()?change+(!p.weed?report('Mask class',className(p)):'')+report('Crop score',Number.isFinite(p.cropProbability)?(100*p.cropProbability).toFixed(1)+'%':'Unavailable'):'';
    $('plantRead').innerHTML=report('Plant confidence',Math.round(p.score*100)+'%')+source+check+report('Visible area',p.px.toLocaleString('en-US')+' px²')+report('Linked leaves',count);
    $('tip').textContent=showLeaves?(focus?'The white outline marks the selected leaf. Tap again to clear.':'Select a leaf in the close-up to see its area and share of the plant.'):
      noClass()&&!p.leaves.length?'No linked leaves. The leaf count is unknown.':!noClass()&&p.weed?'Weed leaves are estimated separately. Close-ups work best.':
      !noClass()&&p.otherCrop?'Field leaf counts are available only for plants marked as sugar beets in the mask.':
      p.leaves.length?'The close-up shows linked leaves in different colors.':'No leaves linked at these settings.';
  }
  function viewLabels(){
    const raw=$('raw').checked;
    buttons.forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.view===mode)));
    const both=!!selectedPhoto()?.checked;
    $('selectWeed').querySelector('span').textContent=cropping?'Cancel':both?'Select plant':'Select weed';
    $('selectWeed').title=both?'Drag a box around one crop or weed for identification':'Drag a box around one weed to check its species and leaves';
    $('heading').textContent=cropping?(both?'Drag around one plant':'Drag around one weed'):raw?'Original photo':descriptions[mode][0];
    $('caption').textContent=cropping?(both?'Drag around a whole crop or weed to check its name. Field counts stay unchanged.':'Drag a box around the whole weed, then release to check its species and leaves. Field counts stay unchanged.'):raw?'The inspector still shows predictions. Clear Original to restore the overlay.':descriptions[mode][1];
    $('keys').innerHTML=raw?'<span>Overlay hidden</span>':
      mode==='leaves'?key('id','Leaf boxes by parent'):
      mode==='leaf'?key('id','Individual leaves'):
      noClass()?key('id','Plants and linked leaves'):
      key('beet','Sugar beet')+(showCrops()?key('otherCrop','Other crop'):'')+key('weed','Weed')+(hierarchical()?key('id','Selected leaves'):mode==='sem'?key('bg','Background'):'');
    $('opacity').disabled=raw;
    $('opacityValue').textContent=$('opacity').value+'%';
  }
  function render(){
    viewLabels();
    if(!state)return;
    inspect();drawPhoto();
    document.body.dataset.ready=String(index);
  }
  function applyFilters(){
    if(!state)return;
    const {item,pic}=state;
    const r=Pro.decode(item.raw,...filters());
    if(r.width!==pic.width||r.height!==pic.height)throw Error('Image size mismatch');
    const previous=state.r?.plantList[state.selected-1];
    const chosen=r.plantList.find(p=>previous&&p.score===previous.score&&p.box.every((v,i)=>Math.abs(v-previous.box[i])<=1))||
      [...r.plantList].sort((a,b)=>b.leaves.length-a.leaves.length||b.px-a.px)[0];
    const leafPalette=[null,...r.leafList.map(l=>rgb(colors[(l.parent?r.plantList[l.parent-1].leaves.indexOf(l.id)*4+l.parent*2:l.id)%colors.length]))];
    state={item,pic,r,selected:chosen?.id||0,focus:0,leafPalette};
    $('plant').replaceChildren(...r.plantList.map(p=>new Option(optionName(p),p.id)));
    updateStats(r);render();
  }
  function update(){
    $('selectWeed').disabled=!state;
    const item=selectedPhoto(),multi=items.length>1;
    const errors=items.filter(t=>t.error).length;
    const success=items.filter(t=>t.raw&&!t.error).length;
    const done=errors+success;
    document.body.dataset.done=String(done);
    document.body.dataset.errors=String(errors);
    document.body.dataset.scanMode=scanMode(item);
    $('distantWeeds').disabled=saving;
    $('cropCheck').disabled=saving||!item.enhanced;
    $('cropDetector').disabled=saving||!item.checked;
    $('overlap').disabled=saving||!item.detector;
    $('detail').disabled=saving||!item.overlap;
    $('pcLabel').textContent=item.detector?'Crops':'Beets';
    $('cropPNG').hidden=!showCrops();
    $('countCSV').hidden=!item.checked||noClass();
    $('countsHelp').hidden=$('countCSV').hidden;
    $('singleHelp').hidden=!$('countsHelp').hidden;
    $('prev').hidden=$('next').hidden=!multi;
    $('prev').disabled=index===0;$('next').disabled=index===items.length-1;
    $('photo').disabled=!multi;
    $('photo').title=item.name;
    $('download').disabled=!items.length;
    if(!items.length)return;
    $('status').hidden=!!state;
    $('status').textContent=item.error||item.message||'Opening photo…';
    $('displayStatus').className='status'+(item.error?' error':done<items.length||!state?' busy':'');
    $('displayStatus').textContent=multi?done+' / '+items.length+' processed'+(errors?' · '+errors+' failed':''):
      item.error?'Unavailable':state?'Analyzed on device':'Analyzing on device';
    $('stats').hidden=!state;
    if(!state){
      $('empty').hidden=false;
      $('empty').textContent=item.error?'Choose another photo to continue.':'Plant and leaf estimates will appear here.';
      $('inspector').hidden=true;
    }
    for(const id of ['png','classPNG','cropPNG','plantPNG','leafPNG'])$(id).disabled=saving||!state;
    for(const id of ['summaryCSV','countCSV','plantCSV','leafCSV'])$(id).disabled=saving||!success||done!==items.length;
    $('exportNote').textContent=saving?'Preparing download…':done!==items.length?'CSV files are available when the batch finishes.':
      !success?'Open a supported photo to export results.':(noClass()?'Class names hidden. ':'')+(errors?'The summary marks failed photos.':'Tables use the current confidence filters.');
    $('hint').textContent=(state?state.pic.width+' × '+state.pic.height+' px · ':'')+'Drop up to 24 photos here · Runs offline';
  }
  async function picture(item){
    if(item.file&&(/\.svgz?$/i.test(item.name)||item.file.type.includes('svg')))throw Error('format');
    const src=item.file?URL.createObjectURL(item.file):item.src;
    try{
      const image=new Image();image.src=src;
      await image.decode();
      const w=image.naturalWidth,h=image.naturalHeight;
      if(!w||!h)throw Error('format');
      const ratio=Math.min(1,(item.enhanced?2048:1280)/Math.max(w,h));
      const pic=document.createElement('canvas');
      pic.width=Math.max(1,Math.round(w*ratio));pic.height=Math.max(1,Math.round(h*ratio));
      const ctx=pic.getContext('2d',{willReadFrequently:true});
      ctx.fillStyle='#fff';ctx.fillRect(0,0,pic.width,pic.height);
      ctx.imageSmoothingQuality='high';
      ctx.drawImage(image,0,0,pic.width,pic.height);
      return pic;
    }finally{if(item.file)URL.revokeObjectURL(src)}
  }
  function fail(item,error,unreadable){
    if(!items.includes(item))return;
    item.error=unreadable?'This photo could not be opened. Try a JPEG, PNG or WebP file.':'Analysis failed. Try opening the file in a recent Chrome or Edge browser.';
    item.raw=null;
    if(!unreadable)console.error(error);
    if(item===selectedPhoto()){
      state=null;delete document.body.dataset.ready;
      scene.clearRect(0,0,scene.canvas.width,scene.canvas.height);
    }
    update();
  }
  function prepareScene(pic){
    scene.canvas.width=pic.width;scene.canvas.height=pic.height;
    scene.canvas.parentElement.style.setProperty('--aspect',String(pic.width/pic.height));
  }
  async function processBatch(){
    if(working)return;
    working=true;
    try{
      for(;;){
        const item=!state&&!selectedPhoto().error?selectedPhoto():items.find(t=>!t.raw&&!t.error);
        if(!item)break;
        let unreadable=true;
        try{
          const pic=await picture(item);
          if(!items.includes(item))continue;
          unreadable=false;
          if(item===selectedPhoto()){
            prepareScene(pic);
            scene.drawImage(pic,0,0);
          }
          if(!item.raw){
            const progress=message=>{
              if(!items.includes(item))throw new DOMException('Scan replaced','AbortError');
              item.message=message;
              if(item===selectedPhoto())update();
            };
            progress('Finding plants and leaves…');await delay();
            if(!items.includes(item))continue;
          item.raw=await Pro.infer(pic,progress,item.enhanced,item.checked,item.detector,item.overlap,item.detail);
            if(!items.includes(item))continue;
          }
          if(item===selectedPhoto()){
            prepareScene(pic);
            state={item,pic};applyFilters();
          }
          update();
        }catch(error){fail(item,error,unreadable)}
        await delay();
      }
    }finally{working=false}
  }
  function choose(i){
    if(cropping)setCrop(false);
    index=Math.max(0,Math.min(items.length-1,i));
    $('photo').value=index;
    state=null;
    delete document.body.dataset.ready;
    scene.clearRect(0,0,scene.canvas.width,scene.canvas.height);
    update();processBatch();
  }
  function openBatch(files){
    if(!files.length)return;
    if(files.length>24){notice('Choose up to 24 photos per batch. Your current photos are still open.');return}
    notice('');
    const enhanced=$('distantWeeds').checked,checked=enhanced&&$('cropCheck').checked,detector=checked&&$('cropDetector').checked;
    const overlap=detector&&$('overlap').checked,detail=overlap&&$('detail').checked;
    items=files.map(file=>({name:file.name,file,enhanced,checked,detector,overlap,detail}));
    $('welcome').hidden=true;
    if(ws?.item.enhanced!==undefined)ws=null;
    $('photo').replaceChildren(...items.map((t,i)=>new Option((items.length>1?(i+1)+' · ':'')+t.name,i)));
    $('raw').checked=false;
    viewLabels();choose(0);
  }
  let preferCheck=true,preferDetector=true,preferOverlap=true,preferDetail=true;
  $('distantWeeds').onchange=$('cropCheck').onchange=$('cropDetector').onchange=$('overlap').onchange=$('detail').onchange=e=>{
    const enhanced=$('distantWeeds').checked;
    if(enhanced&&e.target===$('cropCheck'))preferCheck=$('cropCheck').checked;
    const checked=enhanced&&preferCheck;
    $('cropCheck').checked=checked;
    if(checked&&e.target===$('cropDetector'))preferDetector=$('cropDetector').checked;
    const detector=checked&&preferDetector;
    $('cropDetector').checked=detector;
    if(detector&&e.target===$('overlap'))preferOverlap=$('overlap').checked;
    const overlap=detector&&preferOverlap;
    $('overlap').checked=overlap;
    if(overlap&&e.target===$('detail'))preferDetail=$('detail').checked;
    const detail=overlap&&preferDetail;
    $('detail').checked=detail;
    $('detailHelp').textContent=overlap?(detail?'Potatoes & tiny weeds':'Multi-Crop Edition'):'Needs Overlapping crops';
    if(items.length&&enhanced===selectedPhoto().enhanced&&checked===selectedPhoto().checked&&detector===selectedPhoto().detector&&overlap===selectedPhoto().overlap&&detail===selectedPhoto().detail)return;
    const wasDefault=Number($('wc').value)===initial.wc;
    initial.wc=Math.round((enhanced?Pro.wc:Pro.standardWC)*100);
    if(wasDefault)$('wc').value=initial.wc;
    setFilterLabels();
    // Replace every entry together. Existing work can finish, but no previous
    // image, model output or cached error can enter the new batch.
    items=items.map(({name,file})=>({name,file,enhanced,checked,detector,overlap,detail,message:'Rescanning field photos…'}));
    if(ws?.item.enhanced!==undefined)ws=null;
    $('scanHelp').textContent=enhanced?'Look for small plants':'Standard scan';
    $('cropHelp').textContent=enhanced?(checked?'Identify crop species':'Use original plant labels'):'Needs Distant weeds';
    $('detectorHelp').textContent=checked?(detector?'Find and count crops':'Crop ID scan only'):'Needs Crop check';
    $('overlapHelp').textContent=detector?(overlap?'Check neighboring crops':'Crop detector only'):'Needs Crop detector';
    if(!items.length){viewLabels();update();return}
    notice('');choose(index);
  };
  const tinyNames={standard:'Standard',strict:'Fewer alerts',wide:'Wider search'};
  for(const key of Object.keys(FieldScout.settings.v11.profiles)){
    $('tinyFilter').add(new Option(tinyNames[key],key));
  }
  function applyProfile(){
    const profile=$('tinyFilter').value;
    FieldScout.settings.detail.tiny=FieldScout.settings.v11.profiles[profile];
  }
  $('tinyFilter').onchange=()=>{applyProfile();refresh()};
  function setFilterLabels(){
    $('tinyFilterRow').hidden=!$('detail').checked||$('tinyFilter').options.length<2;
    for(const id of ['pc','wc','lc'])$(id+'Value').textContent=$(id).value+'%';
    const defaultPlants=(!$('detail').checked||$('tinyFilter').value==='standard')&&Number($('pc').value)===initial.pc&&Number($('wc').value)===initial.wc;
    $('reset').disabled=defaultPlants&&Number($('lc').value)===initial.lc;
    $('balanced').setAttribute('aria-pressed',String($('reset').disabled));
    $('countMode').setAttribute('aria-pressed',String(defaultPlants&&Number($('lc').value)===countLC));
  }
  function refresh(){
    setFilterLabels();
    try{applyFilters()}catch(e){fail(selectedPhoto(),e,false)}
  }
  function reset(){
    $('tinyFilter').value='standard';applyProfile();
    for(const id of ['pc','wc','lc'])$(id).value=initial[id];
    refresh();
  }
  $('reset').onclick=reset;
  $('balanced').onclick=reset;
  $('countMode').onclick=()=>{$('tinyFilter').value='standard';applyProfile();$('pc').value=initial.pc;$('wc').value=initial.wc;$('lc').value=countLC;refresh()};
  $('pc').oninput=$('lc').oninput=$('wc').oninput=refresh;
  $('opacity').oninput=()=>{viewLabels();drawPhoto()};
  $('raw').onchange=render;
  $('prev').onclick=()=>choose(index-1);
  $('next').onclick=()=>choose(index+1);
  $('photo').onchange=()=>choose(Number($('photo').value));
  $('choosePhotos').onclick=$('open').onclick=()=>$('files').click();
  $('files').onchange=e=>{
    const files=[...e.target.files];
    e.target.value='';
    if(files.length)openBatch(files);
  };
  $('dismiss').onclick=()=>notice('');
  $('about').onclick=()=>$('details').showModal();
  for(const type of ['dragenter','dragover'])window.addEventListener(type,e=>{
    if(![...e.dataTransfer.types].includes('Files'))return;
    e.preventDefault();
    if($('weedDialog').open){$('weedDialog').classList.add('drag');return}
    $('drop').hidden=false;
  });
  window.addEventListener('dragleave',e=>{if(!e.relatedTarget){$('drop').hidden=true;$('weedDialog').classList.remove('drag')}});
  window.addEventListener('drop',e=>{
    e.preventDefault();$('drop').hidden=true;
    const files=[...e.dataTransfer.files];
    if($('weedDialog').open){
      $('weedDialog').classList.remove('drag');
      if(files.length===1)(wd.dataset.cropRejected==='1'||wd.dataset.source==='crop'?openCropFile:openWeedFile)(files[0]);
      else if(files.length>1)weedWarning('Drop one close-up at a time.');
      return;
    }
    if(files.length)openBatch(files);
  });
  buttons.forEach(btn=>btn.onclick=()=>{
    if(cropping)setCrop(false);
    const wasHidden=noClass();mode=btn.dataset.view;
    $('raw').checked=false;
    if(state&&wasHidden!==noClass())refresh();
    else render();
    update();
  });
  $('nextWeed').onclick=()=>{
    if(!state||noClass())return;
    const list=state.r.plantList;
    const plant=list.find(p=>p.weed&&p.id>state.selected)||list.find(p=>p.weed);
    if(plant){state.selected=plant.id;state.focus=0;render()}
  };
  $('nextCrop').onclick=()=>{
    if(!state||!showCrops())return;
    const list=state.r.plantList;
    const plant=list.find(p=>!p.weed&&p.id>state.selected)||list.find(p=>!p.weed);
    if(plant){state.selected=plant.id;state.focus=0;render()}
  };
  $('plant').onchange=()=>{
    if(!state)return;
    state.selected=Number($('plant').value);state.focus=0;render();
  };
  $('leafChoice').onchange=()=>{
    if(state){state.focus=Number($('leafChoice').value);render()}
  };
  $('zoom').onclick=e=>{
    if(!state||$('leafPicker').hidden)return;
    const rect=$('zoom').getBoundingClientRect(),{xx,yy,span}=state.zoomRect;
    const x=Math.floor(xx+(e.clientX-rect.left)*span/rect.width),y=Math.floor(yy+(e.clientY-rect.top)*span/rect.height);
    const {width:W,height:H,leaves,leafList}=state.r;
    if(x<0||x>=W||y<0||y>=H)return;
    const id=leaves[y*W+x];
    state.focus=id&&leafList[id-1].parent===state.selected&&id!==state.focus?id:0;
    render();
  };
  const fieldCanvas=$('scene'),cropBox=$('cropBox');
  let cropping=false,drag=null;
  function setCrop(enabled){
    cropping=enabled;drag=null;cropBox.hidden=true;
    fieldCanvas.classList.toggle('cropping',enabled);
    $('selectWeed').setAttribute('aria-pressed',String(enabled));
    viewLabels();
  }
  $('selectWeed').onclick=()=>setCrop(!cropping);
  document.addEventListener('keydown',e=>{if(cropping&&e.key==='Escape')setCrop(false)});
  function cropPoint(e){
    const r=fieldCanvas.getBoundingClientRect(),{width:w,height:h}=fieldCanvas;
    const s=Math.min(r.width/w,r.height/h);
    const left=r.left+(r.width-w*s)/2,top=r.top+(r.height-h*s)/2;
    const x=(e.clientX-left)/s,y=(e.clientY-top)/s;
    return {x:Math.max(0,Math.min(w,x)),y:Math.max(0,Math.min(h,y)),left,top,s,inside:x>=0&&y>=0&&x<w&&y<h};
  }
  fieldCanvas.onpointerdown=e=>{
    if(!state||!cropping||!e.isPrimary||e.button!==0)return;
    const pt=cropPoint(e);if(!pt.inside)return;
    e.preventDefault();fieldCanvas.setPointerCapture(e.pointerId);
    drag={...pt,id:e.pointerId};
  };
  fieldCanvas.onpointermove=e=>{
    if(drag?.id!==e.pointerId)return;
    const p=cropPoint(e),r=fieldCanvas.parentElement.getBoundingClientRect();
    Object.assign(cropBox.style,{left:p.left-r.left+Math.min(p.x,drag.x)*p.s+'px',top:p.top-r.top+Math.min(p.y,drag.y)*p.s+'px',
      width:Math.abs(p.x-drag.x)*p.s+'px',height:Math.abs(p.y-drag.y)*p.s+'px'});
    cropBox.hidden=false;
  };
  fieldCanvas.onpointercancel=fieldCanvas.onlostpointercapture=e=>{
    if(drag?.id===e.pointerId){drag=null;cropBox.hidden=true}
  };
  fieldCanvas.onpointerup=e=>{
    if(!state||drag?.id!==e.pointerId)return;
    const p=cropPoint(e),x0=Math.floor(Math.min(p.x,drag.x)),y0=Math.floor(Math.min(p.y,drag.y));
    const w=Math.ceil(Math.max(p.x,drag.x))-x0,h=Math.ceil(Math.max(p.y,drag.y))-y0;
    drag=null;cropBox.hidden=true;
    if(w<4||h<4){$('caption').textContent='Drag a larger box around one whole plant.';return}
    const pic=document.createElement('canvas');pic.width=w;pic.height=h;
    pic.getContext('2d').drawImage(state.pic,-x0,-y0);
    setCrop(false);
    analyzeWeed({source:'manual',name:state.item.name,pic,x0,y0,smallest:Math.min(w,h),enhanced:state.item.enhanced,checked:state.item.checked});
  };
  $('scene').onclick=e=>{
    if(!state||cropping||wd.open)return;
    const rect=$('scene').getBoundingClientRect(),{width:W,height:H,plants,leaves,plantList,leafList}=state.r;
    const scale=Math.min(rect.width/W,rect.height/H);
    const x=Math.floor((e.clientX-rect.left-(rect.width-W*scale)/2)/scale);
    const y=Math.floor((e.clientY-rect.top-(rect.height-H*scale)/2)/scale);
    if(x<0||x>=W||y<0||y>=H)return;
    const at=y*W+x;
    const match=list=>list.filter(p=>x>=p.box[0]&&x<p.box[2]&&y>=p.box[1]&&y<p.box[3]).sort((a,b)=>a.px-b.px)[0];
    const li=leaves[at]||(mode==='leaves'?match(leafList)?.id:0);
    if(leafOnly()&&li&&!leafList[li-1].parent){
      const leaf=leafList[li-1];
      $('caption').textContent='Leaf #'+li+' · '+leaf.px.toLocaleString('en-US')+' px² · '+Math.round(leaf.score*100)+'% confidence · No matching plant.';
      return;
    }
    const id=(leafOnly()&&li?leafList[li-1].parent:plants[at])||match(plantList)?.id;
    if(id){state.selected=id;state.focus=leafOnly()&&li?li:0;render()}
  };
  function menu(show){
    $('menu').hidden=!show;
    $('download').setAttribute('aria-expanded',String(show));
  }
  $('download').onclick=()=>menu($('menu').hidden);
  document.addEventListener('click',e=>{if(!e.target.closest('.dl'))menu(false)});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('menu').hidden){menu(false);$('download').focus()}});
  function save(blob,name){
    const link=document.createElement('a');
    link.href=URL.createObjectURL(blob);link.download=name;
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  }
  $('png').onclick=()=>{
    if(!state||saving)return;
    menu(false);
    const filename=state.item.name.replace(/\.[^.]*$/,'')+'-'+($('raw').checked?'original':mode)+'.png';
    scene.canvas.toBlob(blob=>{
      if(blob)save(blob,filename);else notice('Could not export this image.');
    },'image/png');
  };
  // Canvas exports 8-bit channels. Write a lossless, unsigned 16-bit grayscale PNG
  // directly so plant and leaf instance IDs above 255 remain intact.
  const crcTable=Uint32Array.from({length:256},(_,i)=>{
    for(let n=0;n<8;n++)i=(i>>>1)^((i&1)?0xedb88320:0);
    return i;
  });
  function pngChunk(name,bytes){
    const data=new Uint8Array(12+bytes.length),dv=new DataView(data.buffer);
    dv.setUint32(0,bytes.length);
    for(let i=0;i<4;i++)data[4+i]=name.charCodeAt(i);
    data.set(bytes,8);
    let crc=0xffffffff;
    for(let i=4;i<data.length-4;i++)crc=crcTable[(crc^data[i])&255]^(crc>>>8);
    dv.setUint32(data.length-4,crc^0xffffffff);
    return data;
  }
  async function maskPNG(r,type,agn){
    const {width:w,height:h}=r;
    const header=new Uint8Array(13),dv=new DataView(header.buffer);
    dv.setUint32(0,w);dv.setUint32(4,h);header[8]=16;
    const classes=[0,...(r.plantList||[]).map(p=>agn?1:p.weed?2:p.otherCrop?3:1)];
    const cropCodes=type==='crop'?[0,...(r.plantList||[]).map(p=>agn||p.weed?0:(p.cropID?.top?.[0]?.id??0))]:null;
    const data=new Uint8Array(h*(2*w+1));
    let i=0,j=0;
    for(let y=0;y<h;y++){
      j++; // zero filter byte
      for(let x=0;x<w;x++,i++){
        const label=type==='crop'?cropCodes[r.plants[i]]:type==='class'?classes[r.plants[i]]:type==='plant'?r.plants[i]:r.leaves[i];
        data[j++]=label>>>8;data[j++]=label&255;
      }
    }
    const stream=new Blob([data]).stream().pipeThrough(new CompressionStream('deflate'));
    const packed=new Uint8Array(await new Response(stream).arrayBuffer());
    return new Blob([new Uint8Array([137,80,78,71,13,10,26,10]),pngChunk('IHDR',header),pngChunk('IDAT',packed),pngChunk('IEND',new Uint8Array())],{type:'image/png'});
  }
  for(const type of ['class','crop','plant','leaf'])$(type+'PNG').onclick=async()=>{
    if(!state||saving||(type==='crop'&&!showCrops()))return;
    const {item,r}=state,agn=noClass();
    const filename=item.name.replace(/\.[^.]*$/,'')+'-'+type+'-ids'+(agn?'-agnostic':'')+'.png';
    saving=true;menu(false);update();
    try{save(await maskPNG(r,type,agn),filename)}
    catch(e){notice('Could not export the raw mask. Try a current version of Chrome or Edge.')}
    finally{saving=false;update()}
  };
  function field(v){
    const t=String(v??'');
    return /[",\r\n]/.test(t)?'"'+t.replaceAll('"','""')+'"':t;
  }
  async function exportData(type){
    if(saving||(type==='count'&&(!selectedPhoto()?.checked||noClass())))return;
    saving=true;
    const batch=items,[pc,lc,agn,weedMin]=filters();
    const withCheck=!!batch[0]?.checked&&!agn;
    const withDetector=!!batch[0]?.detector&&withCheck;
    const withOverlap=!!batch[0]?.overlap&&withDetector;
    const headers=['photo','image','width','height','plant_threshold','leaf_threshold','weed_threshold','scan_mode',...(withOverlap?['detail_scan']:[]),'app_version','tiny_model','tiny_filter'];
    const version=t=>['1.1',t.detail?FieldScout.settings.v11.model:'off',t.detail?$('tinyFilter').value:'off'];
    const tail={
      summary:['status','plants',...(agn?[]:['sugar_beets','weeds',...(withCheck?['other_crops']:[])]),'leaves','linked_leaves','unlinked_leaves',...(agn?['plant_cover_percent']:['beet_cover_percent','weed_cover_percent',...(withCheck?['other_crop_cover_percent']:[])]),'background_percent'],
      count:['status',...cropFields,'unidentified','uncertain','total_crops',...(withOverlap?['nearby_crops','previous_crops','count_change']:[])],
      plant:['plant_id','class','confidence','visible_pixels','photo_cover_percent','linked_leaves','leaf_ids','x1','y1','x2','y2',...(agn?[]:speciesColumns),...(withCheck?['prior_class','crop_probability',...cropColumns]:[]),...(withDetector?['crop_detector']:[]),...(withOverlap?['overlap_model','nearby_crop','tiny_weed','potato_review']:[])],
      leaf:['leaf_id','plant_id','confidence','visible_pixels','plant_share_percent','x1','y1','x2','y2']
    }[type];
    const lines=[[...headers,...tail].join(',')];
    const cover=(px,area)=>(100*px/area).toFixed(5);
    menu(false);update();
    try{
      for(let i=0;i<batch.length;i++){
        const t=batch[i];
        const image=/^\s*[=+@\-\t\r\n]/.test(t.name)?"'"+t.name:t.name;
        if(t.error){
          if(type==='summary'||type==='count')lines.push([i+1,image,'','',pc,lc,weedMin,scanMode(t),...(withOverlap?[!!t.detail]:[]),...version(t),'error',...Array(tail.length-1).fill('')].map(field).join(','));
          continue;
        }
        const r=Pro.decode(t.raw,pc,lc,agn,weedMin);
        const add=values=>lines.push([i+1,image,r.width,r.height,pc,lc,weedMin,scanMode(t),...(withOverlap?[!!t.detail]:[]),...version(t),...values].map(field).join(','));
        const {b,w,o,bpx,wpx,opx,total,n,u}=counts(r);
        if(type==='summary'){
          const covered=bpx+opx+wpx;
          add(['ok',b+w+o,...(agn?[]:[b,w,...(withCheck?[o]:[])]),n,n-u,u,...(agn?[cover(covered,total)]:[cover(bpx,total),cover(wpx,total),...(withCheck?[cover(opx,total)]:[])]),cover(total-covered,total)]);
        }else if(type==='count'){
          const {groups,uncertain,nearby,total}=groupCrops(r);
          add(['ok',...[...cropNames,'Unidentified'].map(label=>groups.get(label)?.length||0),uncertain.length,total,...(withOverlap?[nearby.length,r.previousCrops,total-r.previousCrops]:[])]);
        }else if(type==='plant'){
          for(const p of r.plantList){
            const count=agn?p.leaves.length||'':p.weed||p.otherCrop?'':p.leaves.length;
            const names=agn?[]:p.weed?speciesValues(fieldIdentification(p)):speciesColumns.map(()=>'');
            const check=withCheck?[typeof p.priorWeed==='boolean'?(p.priorWeed?'weed':'sugar beet'):'',Number.isFinite(p.cropProbability)?p.cropProbability.toFixed(6):'']:[];
            const nearby=withOverlap?[...(p.weed?['','']:[!!p.overlapModel,!!p.nearbyCrop]),!!p.weed&&Detail.edge(p.box)<30,!!p.potatoReview]:[];
            add([p.id,agn?'plant':className(p).toLowerCase(),p.score.toFixed(5),p.px,cover(p.px,total),count,p.leaves.join('|'),...p.box,...names,...check,...(withCheck?cropValues(p.weed?null:cropIdentification(p)):[]),...(withDetector?[!!p.cropDetector]:[]),...nearby]);
          }
        }else{
          for(const l of r.leafList){
            add([l.id,l.parent||'',l.score.toFixed(5),l.px,l.parent?cover(l.px,r.plantList[l.parent-1].px):'',...l.box]);
          }
        }
        if(i+1<batch.length)await delay();
      }
      save(new Blob(['\ufeff'+lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'}),'field-scout-'+type+(agn?'-agnostic':'')+'.csv');
    }catch(error){console.error(error);notice('Could not export the table. Try a smaller batch.')}
    finally{saving=false;update()}
  }
  for(const name of ['summary','count','plant','leaf'])$(name+'CSV').onclick=()=>exportData(name);
  // Single-plant analysis runs independently of the field totals.
  const wd=$('weedDialog'),wc=$('weedScene'),wg=wc.getContext('2d');
  const weedNotice=$('speciesNote').textContent,weedDownloadNote=$('closeupNote').textContent,weedAria=wc.getAttribute('aria-label');
  const cropNotice='The model compares eight crops. Other plants may be misidentified even with a high score.';
  let weedRun=0,ws=null;
  const weedMinimum=()=>Number($('weedLC').value)/100;
  const weedWarning=t=>{$('weedWarning').textContent=t;$('weedWarning').hidden=!t};
  function weedControls(enabled){
    for(const key of ['weedLC','weedChoice','weedRaw','weedPNG','weedMask','weedCSV','speciesCSV'])$(key).disabled=!enabled;
  }
  function speciesResult(raw,tiny){
    const data=raw?.species;
    const valid=s=>s&&s.common&&s.latin&&Number.isFinite(s.score)&&s.score>=0&&s.score<=1;
    const unavailable=!!data?.unavailable||!Array.isArray(data?.top)||!valid(data.top[0])||!data.top[0].score;
    const uncertain=unavailable||tiny||!!data.uncertain;
    const top=unavailable?[]:data.top.slice(0,3).filter(valid);
    const reason=String(data?.reason||'').trim()||(unavailable?'No usable species result. Try a clear photo of one whole weed.':
      tiny?'The weed is too small for a reliable identification.':uncertain?'The model could not clearly distinguish a species.':'');
    return {top,uncertain,unavailable,reason};
  }
  const speciesColumns=['species_common','species_latin','species_score','species_uncertain','species_unavailable','species_reason'];
  const candidate=s=>s?[s.common,s.latin,s.score.toFixed(6)]:['','',''];
  const speciesValues=s=>[...candidate(s.top[0]),s.uncertain,s.unavailable,s.reason];
  const cropColumns=['crop_common','crop_latin','crop_score','crop_uncertain','crop_unavailable','crop_reason',
    'crop_2_common','crop_2_latin','crop_2_score','crop_3_common','crop_3_latin','crop_3_score'];
  const cropValues=s=>s?[...speciesValues(s),...candidate(s.top[1]),...candidate(s.top[2])]:cropColumns.map(()=>'');
  function cropIdentification(raw){
    const data=raw?.cropID;
    const valid=s=>s&&s.common&&s.latin&&Number.isFinite(s.score)&&s.score>0&&s.score<=1;
    const unavailable=!!data?.unavailable||!Array.isArray(data?.top)||!valid(data.top[0]);
    const uncertain=unavailable||!!data?.uncertain;
    const top=unavailable?[]:data.top.slice(0,3).filter(s=>s&&s.common&&s.latin&&Number.isFinite(s.score)&&s.score>=0&&s.score<=1);
    const reason=String(data?.reason||'').trim()||(unavailable?'Too little detail for crop ID. Try a closer photo.':
      uncertain?'The crop suggestion is uncertain. Check the alternatives.':'');
    return {top,uncertain,unavailable,reason};
  }
  const scoreText=s=>(100*s.score).toFixed(1)+'%';
  function candidateRow(s){
    const row=document.createElement('div'),names=document.createElement('div');
    const common=document.createElement('strong'),latin=document.createElement('em'),score=document.createElement('span');
    row.className='candidate';common.textContent=s.common;latin.textContent=s.latin;
    score.textContent=scoreText(s);score.setAttribute('aria-label','Model score '+score.textContent);
    names.append(common,latin);row.append(names,score);
    return row;
  }
  let inspectedCrop=null;
  function showFieldCrop(p){
    const result=p?cropIdentification(p):null,top=result?.top||[];
    const panel=$('fieldCrop');
    panel.hidden=!p;
    panel.dataset.state=!p?'':result.unavailable?'Unavailable':result.uncertain?'Uncertain':'Suggested';
    $('cropStatus').textContent=!p?'':result.unavailable?'Crop ID unavailable':result.uncertain?'Crop ID · uncertain':'Crop ID · suggestion';
    $('cropLead').hidden=!top.length;
    $('cropCommon').textContent=top[0]?.common||'';
    $('cropLatin').textContent=top[0]?.latin||'';
    $('cropScore').textContent=top.length?scoreText(top[0]):'';
    $('cropReason').textContent=result?.reason||'';
    $('cropReason').hidden=!result?.reason;
    if(inspectedCrop!==p)$('cropMore').open=false;
    inspectedCrop=p;
    $('cropMore').hidden=top.length<2;
    $('cropAlternatives').replaceChildren(...top.slice(1).map(candidateRow));
  }
  function fieldIdentification(p){
    const [x,y,a,b]=p.box,tiny=Math.min(a-x,b-y)<100;
    const result=speciesResult(p,tiny);
    if(result.unavailable&&tiny&&!p.species?.reason)result.reason='Too small for ID. Use a close-up.';
    return {...result,tiny};
  }
  function showFieldSpecies(p){
    const result=p?fieldIdentification(p):null;
    const top=result?.top[0];
    $('fieldSpecies').hidden=!p;
    $('fieldSpecies').dataset.state=!p?'':result.unavailable?'Unavailable':result.uncertain?'Uncertain':'Suggested';
    $('fieldSpeciesStatus').textContent=!p?'':result.unavailable?(result.tiny?'Too small for ID · use a close-up':'ID unavailable · use a close-up'):
      result.uncertain?'Uncertain · best guess':'Species suggestion';
    $('fieldSpeciesMatch').hidden=!top;
    $('fieldCommon').textContent=top?.common||'';
    $('fieldLatin').textContent=top?.latin||'';
    $('fieldScore').textContent=top?(100*top.score).toFixed(1)+'%':'';
  }
  function showSpecies(species){
    const {top,uncertain,unavailable,reason}=species||{top:[],reason:''};
    const status=!species?'Analyzing':unavailable?'Unavailable':uncertain?'Uncertain':'Suggested';
    $('speciesPanel').dataset.state=status;
    $('speciesStatus').textContent=status;
    $('speciesHeading').textContent=top.length&&uncertain?'Species · best guess':'Species';
    $('speciesLead').hidden=!top.length;
    $('speciesCommon').textContent=top[0]?.common||'';
    $('speciesLatin').textContent=top[0]?.latin||'';
    $('speciesScore').textContent=top.length?scoreText(top[0]):'';
    $('speciesReason').hidden=!reason;
    $('speciesReason').textContent=reason;
    $('speciesAlternatives').replaceChildren(...top.slice(1).map(candidateRow));
  }
  function weedColor(id){
    if(id<=colors.length)return colors[(id*4+11)%colors.length];
    return 'hsl('+Math.round(id*137.508%360)+' 85% '+(58+id%3*8)+'%)';
  }
  function weedDraw(ctx,original){
    const {pic,r,focus}=ws;
    const {width:w,height:h,leaves,leafList}=r;
    ctx.drawImage(pic,0,0);
    if(original||!leafList.length)return;
    const layer=document.createElement('canvas');layer.width=w;layer.height=h;
    const g=layer.getContext('2d'),out=g.createImageData(w,h),d=out.data;
    const palette=[null,...leafList.map(l=>{
      g.fillStyle=weedColor(l.id);g.fillRect(0,0,1,1);
      return g.getImageData(0,0,1,1).data;
    })];
    const step=Math.max(1,Math.round(Math.max(w,h)/520));
    for(let i=0;i<leaves.length;i++){
      const id=leaves[i];
      if(!id)continue;
      const k=i*4,active=id===focus;
      const edge=i%w<step||i%w>=w-step||leaves[i-step]!==id||leaves[i+step]!==id||leaves[i-w*step]!==id||leaves[i+w*step]!==id;
      for(let c=0;c<3;c++)d[k+c]=edge?(active?255:palette[id][c]*.32):palette[id][c];
      d[k+3]=edge?240:active?209:focus?80:168;
    }
    g.putImageData(out,0,0);
    ctx.drawImage(layer,0,0);
  }
  function weedSelect(id){
    if(!ws||ws.raw.cropRejected)return;
    const l=ws.r.leafList[id-1];
    ws.focus=l?id:0;
    $('weedChoice').value=ws.focus;
    for(const btn of $('weedPicks').children)btn.setAttribute('aria-pressed',String(Number(btn.value)===ws.focus));
    $('weedRead').innerHTML=l?report('Confidence',(l.score*100).toFixed(1)+'%')+report('Visible area',l.px.toLocaleString('en-US')+' px²'):
      ws.r.leafList.length?'Tap a leaf or its number to check the area and confidence.':'No leaves found. Try a lower threshold or a clearer overhead close-up.';
    weedDraw(wg,$('weedRaw').checked);
  }
  function weedRefresh(){
    if(ws.raw.cropRejected)return;
    $('weedLevel').textContent=$('weedLC').value+'%';
    const r=Pro.decodeWeed(ws.raw,weedMinimum());
    if(r.width!==wc.width||r.height!==wc.height)throw Error('Incorrect weed mask size');
    ws.r=r;
    $('weedCount').textContent=r.leafList.length;
    $('weedChoice').replaceChildren(new Option('All leaves',0),...r.leafList.map(l=>new Option('Leaf #'+l.id,l.id)));
    $('weedChoice').disabled=!r.leafList.length;
    $('weedPicks').replaceChildren(...r.leafList.map(l=>{
      const btn=document.createElement('button'),dot=document.createElement('i');
      dot.style.backgroundColor=weedColor(l.id);btn.value=l.id;
      btn.append(dot,String(l.id));btn.setAttribute('aria-label','Leaf '+l.id);
      btn.onclick=()=>{$('weedRaw').checked=false;weedSelect(l.id===ws.focus?0:l.id)};
      return btn;
    }));
    weedSelect(0);
  }
  function weedDialogOpen(){
    if(cropping)setCrop(false);
    if(!wd.open)wd.showModal();
    wd.scrollTop=0;
  }
  function setCloseupType(crop){
    if(crop)wd.dataset.cropRejected='1';
    else delete wd.dataset.cropRejected;
    $('speciesNote').textContent=crop?cropNotice:weedNotice;
    $('closeupNote').textContent=crop?'Crop photos give a species suggestion only. The field totals stay unchanged.':weedDownloadNote;
    wc.setAttribute('aria-label',crop?'Selected crop photo':weedAria);
    if(crop)$('speciesHeading').textContent='Crop ID';
  }
  async function analyzeWeed(item){
    const serial=++weedRun;
    weedDialogOpen();ws=null;delete wd.dataset.ready;delete wd.dataset.cropRejected;
    wd.dataset.source=item.source;
    weedControls(false);weedWarning('');showSpecies(null);$('speciesNote').hidden=false;
    const cropPhoto=item.source==='crop',checkSelection=!!item.checked&&item.source==='manual';
    setCloseupType(cropPhoto);
    $('weedCount').textContent='—';$('weedRead').textContent='';
    $('weedPicks').replaceChildren();$('weedChoice').replaceChildren();
    $('weedSource').textContent=item.id?'Weed #'+item.id+' · '+item.name:item.source==='manual'?'Selection · '+item.name:item.name;
    $('weedSize').textContent='';
    $('weedRaw').checked=false;
    $('weedLC').value=Math.round((Pro.weedLC??.3)*100);
    $('weedLevel').textContent=$('weedLC').value+'%';
    wg.clearRect(0,0,wc.width,wc.height);
    const status=msg=>{if(serial===weedRun){$('weedStatus').hidden=!msg;$('weedStatus').textContent=msg}};
    status('Opening close-up…');
    let decoded=false;
    try{
      const pic=item.pic||await picture(item);
      if(serial!==weedRun)return;
      decoded=true;
      wc.width=pic.width;wc.height=pic.height;
      wc.parentElement.style.setProperty('--ratio',String(pic.width/pic.height));
      wg.drawImage(pic,0,0);
      $('weedSize').textContent=pic.width+' × '+pic.height+' px';
      const tiny=(item.smallest??Math.min(pic.width,pic.height))<100;
      if(tiny){
        weedWarning('Under 100 pixels on one side. Estimates may be unreliable. Try a closer photo of the whole plant.');
      }
      status(cropPhoto?'Identifying crop…':checkSelection?'Checking plant type…':'Checking species and leaves…');await delay();
      if(serial!==weedRun)return;
      const raw=cropPhoto?await Pro.inferCrop(pic,status):await Pro.inferWeed(pic,status,!!item.enhanced,checkSelection);
      if(serial!==weedRun)return;
      ws={item,pic,raw,focus:0,species:speciesResult(raw,tiny)};
      if(raw.cropRejected){
        ws.r={width:pic.width,height:pic.height,leafList:[]};
        ws.crop=cropIdentification(raw);
        showSpecies(ws.crop);setCloseupType(true);
        $('weedLevel').textContent='—';
        $('speciesCSV').disabled=false;
      }else{
        weedControls(true);weedRefresh();showSpecies(ws.species);
      }
      status('');wd.dataset.ready='1';
    }catch(error){
      if(serial!==weedRun)return;
      ws=null;weedControls(false);showSpecies(cropPhoto?cropIdentification(null):speciesResult(null,false));
      setCloseupType(cropPhoto);
      status(decoded?'Analysis failed. Try another photo.':'Could not open this photo. Try a JPEG, PNG or WebP file.');
    }
  }
  function openWeedFile(file){analyzeWeed({source:'upload',name:file.name,file})}
  function openCropFile(file){analyzeWeed({source:'crop',name:file.name,file})}
  $('weedTool').onclick=()=>{
    if(!ws){
      weedControls(false);
      $('weedStatus').hidden=false;
      $('weedStatus').textContent='Open a close-up of one crop or weed';
      $('weedLC').value=Math.round(Pro.weedLC*100);
      $('weedLevel').textContent=$('weedLC').value+'%';
    }
    weedDialogOpen();
  };
  $('weedOpen').onclick=()=>$('weedFile').click();
  $('cropOpen').onclick=()=>$('cropFile').click();
  $('cropFile').onchange=e=>{
    const file=e.target.files[0];e.target.value='';
    if(file)openCropFile(file);
  };
  $('weedFile').onchange=e=>{
    const file=e.target.files[0];e.target.value='';
    if(file)openWeedFile(file);
  };
  $('weedClose').onclick=()=>wd.close();
  wd.onclose=()=>{if(!wd.open){weedRun++;wd.classList.remove('drag')}};
  $('inspectWeed').onclick=()=>{
    if(!state)return;
    const p=state.r.plantList[state.selected-1];
    if(!p?.weed||noClass())return;
    const [x,y,a,b]=p.box,pad=state.item.enhanced ? .08 : .10,dx=Math.ceil(pad*(a-x)),dy=Math.ceil(pad*(b-y));
    const x0=Math.max(0,x-dx),y0=Math.max(0,y-dy);
    const pic=document.createElement('canvas');
    pic.width=Math.min(state.pic.width,a+dx)-x0;pic.height=Math.min(state.pic.height,b+dy)-y0;
    pic.getContext('2d').drawImage(state.pic,-x0,-y0);
    analyzeWeed({source:'field',name:state.item.name,id:p.id,pic,x0,y0,smallest:Math.min(a-x,b-y),enhanced:state.item.enhanced,checked:state.item.checked});
  };
  $('weedLC').oninput=()=>{if(ws)weedRefresh()};
  $('weedRaw').onchange=()=>{if(ws)weedDraw(wg,$('weedRaw').checked)};
  $('weedChoice').onchange=()=>{$('weedRaw').checked=false;weedSelect(Number($('weedChoice').value))};
  wc.onclick=e=>{
    if(!ws||ws.raw.cropRejected)return;
    const rect=wc.getBoundingClientRect(),{width:w,height:h}=wc,s=Math.min(rect.width/w,rect.height/h);
    const x=Math.floor((e.clientX-rect.left-(rect.width-w*s)/2)/s);
    const y=Math.floor((e.clientY-rect.top-(rect.height-h*s)/2)/s);
    if(x<0||x>=w||y<0||y>=h)return;
    const id=ws.r.leaves[y*w+x];
    $('weedRaw').checked=false;weedSelect(id===ws.focus?0:id);
  };
  function weedBase(item){
    return item.name.replace(/\.[^.]*$/,'')+(ws?.raw.cropRejected?'-crop':'-weed')+(item.id?'-'+item.id:'');
  }
  $('weedPNG').onclick=()=>{
    if(!ws)return;
    const file=weedBase(ws.item)+'-overlay.png';
    const out=document.createElement('canvas');
    out.width=wc.width;out.height=wc.height;weedDraw(out.getContext('2d'),false);
    out.toBlob(blob=>blob?save(blob,file):weedWarning('Could not export this image.'),'image/png');
  };
  $('weedMask').onclick=async()=>{
    if(!ws)return;
    const {r,item}=ws;
    try{save(await maskPNG(r,'leaf',true),weedBase(item)+'-ids.png')}
    catch(e){weedWarning('Could not export the raw mask. Try a current version of Chrome or Edge.')}
  };
  function weedTable(summary){
    if(!ws)return;
    const {r,item,species,raw}=ws;
    if(raw.cropRejected&&!summary)return;
    const base=['image','source','plant_id','width','height','crop_x','crop_y','leaf_threshold'];
    const source=[item.name,item.source,item.id||'',r.width,r.height,item.x0||0,item.y0||0,raw.cropRejected?'':weedMinimum()];
    const withCheck=item.source==='crop'||(item.checked&&item.source==='manual');
    if(withCheck){
      base.push('crop_check_label');source.push(raw.cropRejected?raw.cropLabel:'');
    }
    const ids=speciesColumns,result=raw.cropRejected?ids.map(()=>''):speciesValues(species);
    const rows=[];
    if(summary){
      rows.push([...base,'leaf_count',...ids,'alternative_2_common','alternative_2_latin','alternative_2_score','alternative_3_common','alternative_3_latin','alternative_3_score',...(withCheck?cropColumns:[])]);
      rows.push([...source,raw.cropRejected?'':r.leafList.length,...result,...candidate(raw.cropRejected?null:species.top[1]),...candidate(raw.cropRejected?null:species.top[2]),...(withCheck?cropValues(ws.crop):[])]);
    }else{
      rows.push([...base,'leaf_id','confidence','visible_pixels','x1','y1','x2','y2',...ids]);
      for(const l of r.leafList)rows.push([...source,l.id,l.score.toFixed(5),l.px,...l.box,...result]);
    }
    const safe=v=>field(typeof v==='string'&&/^\s*[=+@\-\t\r\n]/.test(v)?"'"+v:v);
    const contents=rows.map((row,i)=>[...row,i?scanMode(item):'scan_mode'].map(safe).join(',')).join('\r\n');
    save(new Blob(['\ufeff'+contents+'\r\n'],{type:'text/csv;charset=utf-8'}),weedBase(item)+(summary?'-species.csv':'-leaves.csv'));
  }
  $('weedCSV').onclick=()=>weedTable(false);
  $('speciesCSV').onclick=()=>weedTable(true);
  reset();
  viewLabels();
  update();
  // A large local build can paint the controls before its scripts have loaded.
  for(const id of ['choosePhotos','open','weedTool']) $(id).disabled=false;
  $('displayStatus').textContent='Ready on device';
  if($('files').files.length) $('files').dispatchEvent(new Event('change'));
})();
