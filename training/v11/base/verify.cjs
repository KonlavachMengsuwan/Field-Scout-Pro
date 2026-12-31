// Rerun the sealed v1.0 thresholds. No training, calibration or candidate selection.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {isDeepStrictEqual:same} = require('node:util');
const {load,file} = require('./load.cjs');
const {list,score,aggregate} = require('../score/index.cjs');

const W = path.resolve(process.env.FSP_KIT || path.join(__dirname,'../kit'),'work');
global.Overlap = require(path.join(W,'overlap/overlap.js'));
global.ScoutMix = require(path.join(W,'cropcount/mix.js'));
const detail = require(path.join(W,'detail/detail.js'));
const frozen = JSON.parse(fs.readFileSync(path.join(W,'detail/validation.json'),'utf8').replace(/^\uFEFF/,'')).chosen;

function checkRows(name,items,source,bad) {
  function discrepancy(key,actual,expected) {
    if (!same(actual,expected)) {
      if (!(key in bad)) bad[key] = [];
      bad[key].push(name);
    }
  }
  discrepancy('box',items.map(p=>[p.id,p.weed,p.box]),
    source.map(p=>[+p.plant_id,p.weed,p.box]));
  discrepancy('class',items.map(p=>p.weed?'weed':p.otherCrop?'other crop':'sugar beet'),
    source.map(p=>p.class));
  discrepancy('visiblePixels',items.map(p=>p.px),source.map(p=>+p.visible_pixels));
  discrepancy('confidence',items.map(p=>p.score.toFixed(5)),source.map(p=>p.confidence));
  discrepancy('crop',items.map(p=>p.weed?'':(p.cropID?.top?.[0]?.common||'')),
    source.map(p=>p.crop_common));
  discrepancy('weed',items.map(p=>!p.weed?'':(p.species?.top?.[0]?.common||'')),
    source.map(p=>p.species_common));
}

function verify(split='val',partial=false) {
  const names = list(split);
  const available = names.filter(n=>fs.existsSync(file(n)));
  if (!partial) assert.equal(available.length,names.length,split+' cache incomplete');
  if (!available.length) throw Error(split+' cache empty');
  const archive = split==='val'?null:require('../score/archive.cjs').predictions('detail');
  const bad = {};
  const rows = available.map(name=>{
    const {field,raw} = load(name);
    assert.deepEqual(raw.detailConfig,frozen);
    const {items} = detail.apply(field,raw,.40,.32);
    if (archive) checkRows(name,items,archive.get(name),bad);
    return score(name,items);
  });
  const a = aggregate(rows);
  const out = {split,aggregate:a,mismatch:bad,rows};
  if (!partial) {
    const target = path.join(__dirname,split+'-v1.json');
    fs.writeFileSync(target+'.tmp',JSON.stringify(out,null,2));
    fs.renameSync(target+'.tmp',target);
  }
  console.log(split,JSON.stringify(a),Object.fromEntries(Object.entries(bad).map(([k,v])=>[k,v.length])));
  if (partial) return;
  if (archive) {
    assert.deepEqual(rows,require('../score/archive.cjs').rows(split,'detail'));
    assert.equal(bad.box,undefined);
    assert.equal(bad.class,undefined);
    assert.equal(bad.visiblePixels,undefined);
  }
}
verify(process.argv[2],process.argv[3]==='--partial');
