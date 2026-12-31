// Public, saved outputs only. Photo coordinates belong to the separate PhenoBench illustration.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const {example, models, cases} = FieldStudy;
  const titles = {old:'v1.0 Detail', standard:'v1.1 Standard', strict:'Fewer alerts', wide:'Wider search'};
  const captions = {
    old: 'Detail marked two of the five tiny weeds. Inspect the first location and switch to Standard to see the difference.',
    standard: 'Standard marked one tiny weed. Select Wider search to see which additional location it marked.',
    strict: 'Fewer alerts gave the same boxes as Standard on this photo. See how their totals differ across 224 test photos below.',
    wide: 'Wider search marked the same two tiny weeds as v1.0 here. Neither version marked the other three.'
  };
  const presets = [...document.querySelectorAll('button[data-preset]')];
  let mode = 'standard';
  let focus = -1;
  const targets = example.ref.tiny;
  function rect([x, y, right, bottom], reference) {
    const coords = 'x="'+x+'" y="'+y+'" width="'+(right-x)+'" height="'+(bottom-y)+'"';
    const common = coords+' fill="none" vector-effect="non-scaling-stroke"'+(reference?' stroke-dasharray="5 3"':'');
    return '<rect '+common+' stroke="#082d25" stroke-width="4"/><rect '+common+' stroke="'+
      (reference?'white':'#88f6dc')+'" stroke-width="2.4"/>';
  }
  function draw() {
    const out = example[mode];
    const labels = byId('sampleLabels').checked;
    const boxes = byId('sampleBoxes');
    const side = focus < 0 ? 1024 : 144;
    const [x0,y0,x1,y1] = focus < 0 ? [0,0,1024,1024] : targets[focus];
    const start = center => Math.min(1024-side, Math.max(0,center-side/2));
    const x = start((x0+x1)/2), y = start((y0+y1)/2);
    byId('sampleRGB').style.transform = 'translate('+(-100*x/side)+'%,'+(-100*y/side)+'%) scale('+(1024/side)+')';
    boxes.setAttribute('viewBox', [x,y,side,side].join(' '));
    boxes.innerHTML = out.tiny.map(b => rect(b,false)).join('') +
      (labels ? targets.map(b => rect(b,true)).join('') : '');
    const location = focus < 0 ? '' : ' · '+(focus+1)+' of '+targets.length;
    byId('sampleBadge').textContent = titles[mode]+location;
    byId('sampleReset').disabled = focus < 0;
    byId('sampleZoom').textContent = focus < 0 ? 'Inspect a weed ↗' : 'Next weed →';
    byId('sampleNote').textContent = captions[mode];
    byId('sampleTiny').textContent = out.tiny.length;
    byId('sampleWeeds').textContent = out.weeds;
    byId('sampleCrops').textContent = out.crops;
    boxes.setAttribute('aria-label',titles[mode]+location+'. '+captions[mode]+(labels?' Labels visible.':' Labels hidden.'));
    presets.forEach(b => b.setAttribute('aria-pressed',String(b.dataset.preset === mode)));
  }
  byId('sampleZoom').onclick = () => {focus = (focus+1)%targets.length; draw();};
  byId('sampleReset').onclick = () => {focus = -1; draw();};
  byId('sampleLabels').onchange = draw;

  const choice = byId('system11'), record = byId('case11');
  const short = {B:'Standard', strict:'Fewer alerts', wide:'Wider search', control:'Retuned'};
  const name = () => short[choice.value] || 'Model '+choice.value;
  const pct = n => (n*100).toFixed(2)+'%';
  function bars(title, key) {
    const bar = (label, score, style) => '<div class="bar11 '+style+'"><span>'+label+'</span>'+
      '<span class="rail11"><i style="width:'+(100*score)+'%"></i></span><b>'+pct(score)+'</b></div>';
    return '<h3>'+title+'</h3>'+bar('v1.0',models.old[key],'base11')+bar(name(),models[choice.value][key],'');
  }
  function table(first, rows) {
    return '<table><thead><tr><th scope="col">'+first+'</th><th scope="col">v1.0</th><th scope="col">'+name()+
      '</th></tr></thead><tbody>'+rows.map(([label,a,b]) => '<tr><th scope="row">'+label+'</th><td>'+a+
        '</td><td>'+b+'</td></tr>').join('')+'</tbody></table>';
  }
  function showTotals() {
    const old = models.old, current = models[choice.value];
    byId('testTotals').innerHTML = bars('Tiny weed recall','tiny_recall') + bars('Tiny weed precision','tiny_precision') +
      table('224 photos',[
        ['Tiny weeds found / 432',old.tiny_hit,current.tiny_hit],
        ['Unmatched tiny boxes',old.tiny_fp,current.tiny_fp],
        ['Tiny weed F1',pct(old.tiny_f1),pct(current.tiny_f1)],
        ['Tiny count error¹',old.tiny_mae.toFixed(2),current.tiny_mae.toFixed(2)],
        ['All weed count error¹',old.weed_mae.toFixed(2),current.weed_mae.toFixed(2)]
      ])+'<div class="note">¹ Mean absolute error in plants per photo. Lower is better.</div>';
    showRecord();
  }
  function showRecord() {
    const row = cases[record.selectedIndex];
    const [,session,tiny,all,old] = row;
    const current = row[4+Object.keys(models).indexOf(choice.value)];
    const unmatched = item => item[1]-item[2];
    byId('caseNumbers').innerHTML = table('This photo',[
      ['Tiny weeds found',old[0],current[0]],
      ['Tiny boxes predicted',old[1],current[1]],
      ['Unmatched tiny boxes',unmatched(old),unmatched(current)],
      ['All weeds predicted',old[3],current[3]],
      ['All weed count error',Math.abs(old[3]-all),Math.abs(current[3]-all)]
    ]);
    const change = current[0]-old[0];
    byId('caseSummary').textContent = 'Session '+session+' · '+all+' labeled weed'+(all===1?'':'s')+
      ', including '+tiny+' under 30 pixels. '+name()+' found '+(change===0?'the same number of':Math.abs(change)+
      (change>0?' more':' fewer'))+' tiny weed'+(Math.abs(change)===1?'':'s')+' '+(change===0?'as':'than')+' v1.0.';
  }
  cases.forEach(row => record.add(new Option('Photo '+String(row[0]).padStart(3,'0'),row[0])));
  record.value = '29';
  record.onchange = showRecord;
  function move(amount) {
    record.selectedIndex = (record.selectedIndex+amount+cases.length)%cases.length;
    showRecord();
  }
  byId('prev11').onclick = () => move(-1);
  byId('next11').onclick = () => move(1);
  choice.onchange = showTotals;
  presets.forEach(b => b.onclick = () => {
    mode = b.dataset.preset;
    if (mode !== 'old') {choice.value = mode === 'standard' ? 'B' : mode; showTotals();}
    draw();
  });
  draw();
  showTotals();
})();
