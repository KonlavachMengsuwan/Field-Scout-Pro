/* External leaf separation with the supplied foreground as one parent.
   node seven/overlap/rosettes.cjs run/overlap
   node seven/overlap/rosettes.cjs --self-test */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {array} = require('../evaluate.cjs');
const {create} = require('../net.js');

function frame(raw, w, h) {
  const n = w*h;
  assert.equal(raw.length, 5*n);
  const rgb = new Uint8Array(3*n), truth = new Uint8Array(n);
  const ids = new Uint16Array(n), box = [w,h,0,0];
  let area = 0;
  for (let i=0; i<n; i++) {
    for (let k=0; k<3; k++) rgb[3*i+k] = raw[5*i+k];
    truth[i] = raw[5*i+4];
    if (!raw[5*i+3]) continue;
    ids[i] = 1;
    area++;
    const x = i%w, y = Math.floor(i/w);
    box[0] = Math.min(box[0],x);
    box[1] = Math.min(box[1],y);
    box[2] = Math.max(box[2],x+1);
    box[3] = y+1;
  }
  // The decoder carries a class number through to its output. Scoring uses
  // only instance IDs. The leaf labels play no role in the parent geometry.
  const list = area ? [{id:1, cls:2, area, box}] : [];
  return {rgb, truth, field:{ids,list}};
}

function match(truth, predicted) {
  assert.equal(truth.length, predicted.length);
  const ref = new Map(), pred = new Map(), intersections = new Map();
  const add = (map, id) => map.set(id, (map.get(id) || 0)+1);
  for (let i=0; i<truth.length; i++) {
    const a=truth[i], b=predicted[i];
    if (a) add(ref,a);
    if (b) add(pred,b);
    if (a && b) {
      if (!intersections.has(a)) intersections.set(a,new Map());
      add(intersections.get(a),b);
    }
  }
  const candidates = [];
  for (const [a, overlaps] of intersections) {
    for (const [b, hit] of overlaps) {
      const iou = hit/(ref.get(a)+pred.get(b)-hit);
      if (iou >= 0.5) candidates.push({a,b,iou});
    }
  }
  candidates.sort((u,v) => v.iou-u.iou || u.a-v.a || u.b-v.b);
  const seen = new Set(), used = new Set();
  let matchedIoU = 0;
  for (const {a,b,iou} of candidates) {
    if (seen.has(a) || used.has(b)) continue;
    seen.add(a);
    used.add(b);
    matchedIoU += iou;
  }
  return {hits:seen.size, nPred:pred.size, nTrue:ref.size, matchedIoU};
}

function totals(rows) {
  const sum = {hits:0, nPred:0, nTrue:0, matchedIoU:0};
  for (const r of rows) for (const k of Object.keys(sum)) sum[k] += r[k];
  const n = sum.nPred+sum.nTrue;
  return {...sum, f1:n ? 2*sum.hits/n : null, pq:n ? 2*sum.matchedIoU/n : null,
          recall:sum.nTrue ? sum.hits/sum.nTrue : null};
}

function evaluate({photos,width:w,height:h,data}, configs, predict) {
  const rows = Object.fromEntries(Object.keys(configs).map(label => [label,[]]));
  const stride = 5*w*h;
  for (let j=0; j<photos; j++) {
    const {rgb,truth,field} = frame(data.subarray(j*stride,(j+1)*stride),w,h);
    for (const [label,cfg] of Object.entries(configs)) {
      const leaves = predict(rgb,w,h,field,cfg);
      rows[label].push({frame:j,...match(truth,leaves.ids)});
    }
  }
  const scores = Object.fromEntries(Object.entries(rows).map(([k,v]) => [k,totals(v)]));
  return {photos,width:w,height:h,configs,scores,rows};
}

async function main(root) {
  if (root === '--self-test') return test();
  assert(root,'Provide a directory containing selection.json and june.npy');
  const {configs} = JSON.parse(fs.readFileSync(path.join(root,'selection.json'),'utf8'));
  assert(configs.baseline && configs.selected,'Expected locked baseline and selected settings');
  const detail = require('../detail/infer.js');
  const {separate} = require('./infer.js');
  const wasm = fs.readFileSync(path.join(__dirname,'../engine.wasm'));
  const nets = new Map();
  for (const {name} of Object.values(configs)) {
    assert(typeof name === 'string' && /^[a-zA-Z0-9_-]+$/.test(name),'Expected one leaf model per configuration');
    if (nets.has(name)) continue;
    const base = name === 'mixed' ? path.join(__dirname,'../crowd') : root;
    const weights = fs.readFileSync(path.join(base,name,'leaf.f16'));
    nets.set(name,await create(wasm,weights,7));
  }
  const input = array(fs.readFileSync(path.join(root,'june.npy')));
  assert.deepEqual([input.photos,input.height,input.width],[78,128,128]);
  const report = evaluate(input,configs,(rgb,w,h,field,cfg) => {
    const features = detail.predict(nets.get(cfg.name),rgb,w,h,field,cfg.passes,null,cfg.span);
    return separate(field,features,w,h,cfg);
  });
  fs.writeFileSync(path.join(root,'rosettes.json'),JSON.stringify(report,null,2)+'\n');
  console.table(report.scores);
}

function test() {
  // Label 255, a single pixel, a disconnected leaf, and an extra prediction.
  const a = match([255,0,255,1,0],[4,9,4,8,0]);
  assert.deepEqual(a,{hits:2,nPred:3,nTrue:2,matchedIoU:2});
  // Split and merged masks exactly at threshold can credit only one leaf.
  const b = match([5,5],[1,2]), c = match([2,3],[1,1]);
  assert.deepEqual(b,{hits:1,nPred:2,nTrue:1,matchedIoU:0.5});
  assert.deepEqual(c,{hits:1,nPred:1,nTrue:2,matchedIoU:0.5});
  assert.deepEqual(totals([a,b,c]),{hits:4,nPred:6,nTrue:5,matchedIoU:3,
                                    f1:8/11,pq:6/11,recall:4/5});
  assert.equal(match([1,0,0],[8,8,8]).hits,0);
  assert.equal(totals([match([1],[0])]).recall,0);
  assert.equal(totals([match([0],[0])]).pq,null);
  const im=frame([3,5,7,0,1, 0,1,2,255,0, 9,10,12,1,4, 0,0,0,0,0],2,2);
  assert.deepEqual(Array.from(im.field.ids),[0,1,1,0]);
  assert.deepEqual(im.field.list[0].box,[0,0,2,2]);
  assert.deepEqual(Array.from(im.truth),[1,0,4,0]);
  const fake = {photos:2,width:2,height:1,
                data:Uint8Array.of(1,2,3,1,1, 4,5,6,1,2, 1,2,3,1,9, 4,5,6,1,9)};
  const cfg = {name:'mixed',passes:1};
  const result = evaluate(fake,{baseline:cfg,other:{...cfg,passes:2},selected:cfg},
    (rgb,w,h,field,c) => {
      assert.deepEqual(Array.from(rgb),[1,2,3,4,5,6]);
      assert.equal(field.list.length,1);
      return {ids:c.passes===1 ? [1,2] : [1,1]};
    });
  assert.deepEqual(result.rows.baseline,result.rows.selected);
  assert.equal(result.scores.selected.nPred,4);
  assert.equal(result.scores.other.nPred,2);
  assert.equal(result.scores.other.nTrue,3);
  console.log('Synthetic rosette checks passed.');
}

if (require.main === module) main(process.argv[2]).catch(err => {
  console.error(err);
  process.exitCode = 1;
});
