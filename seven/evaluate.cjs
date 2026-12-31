#!/usr/bin/env node
// Evaluate the browser models and decoder on the prepared arrays, using Node alone.
// node seven/evaluate.cjs field|soy val|test DATADIR MODELDIR OUTFILE
// node seven/evaluate.cjs --self-test
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const read = (root, name) => fs.readFileSync(path.join(root, name));
const readJSON = (root, name) => JSON.parse(read(root, name).toString('utf8'));
const ratio = (x, y) => y ? x / y : null;
function mean(values) {
  const valid = values.filter(x => x !== null);
  return ratio(valid.reduce((s, x) => s + x, 0), valid.length);
}

function array(bytes) {
  assert.equal(bytes.toString('latin1', 0, 6), '\x93NUMPY');
  const version = bytes[6];
  assert([1, 2, 3].includes(version), 'Unsupported NPY version');
  const start = version === 1 ? 10 : 12;
  const offset = start + bytes.readUIntLE(8, start - 8);
  const header = bytes.toString('utf8', start, offset);
  assert(/['"]descr['"]\s*:\s*['"][|=<>]?u1['"]/.test(header), 'Expected uint8');
  assert(/['"]fortran_order['"]\s*:\s*False/.test(header), 'Expected C-order array');
  const shape = header.match(/['"]shape['"]\s*:\s*\(([\d,\s]+)\)/);
  assert(shape, 'Missing array dimensions');
  const dims = shape[1].split(',').map(d => d.trim()).filter(Boolean).map(Number);
  assert(dims.length === 4 && dims.every(x => Number.isSafeInteger(x) && x > 0) && dims[3] === 5);
  const [photos, height, width] = dims;
  assert.equal(bytes.length - offset, photos * height * width * 5, 'Wrong NPY data length');
  return {photos, height, width, data: bytes.subarray(offset)};
}

// Use the visible raster on both sides for areas and half-open bounding boxes.
// Reference ID 255 removes pixels from both instance maps, not from semantics.
function instances(raw, output, w, h) {
  const {ids, semantic} = output;
  assert.equal(ids.length, w * h);
  assert.equal(semantic.length, w * h);
  const gt = new Map(), pred = new Map(), intersections = new Map();
  const confusion = Array(9).fill(0);
  let ignored = 0;
  function add(store, id, cls, i) {
    let item = store.get(id);
    if (!item) {
      item = {id, cls, area:0, box:[w, h, 0, 0]};
      store.set(id, item);
    }
    if (!cls || item.cls !== cls) throw Error('Instance has inconsistent class');
    const b = item.box, x = i % w, y = Math.floor(i / w);
    b[0] = Math.min(b[0], x);
    b[1] = Math.min(b[1], y);
    b[2] = Math.max(b[2], x + 1);
    b[3] = y + 1; // row-major scan
    item.area++;
  }
  for (let i = 0; i < ids.length; ++i) {
    const c = raw[5*i+3], g = raw[5*i+4], p = ids[i], q = semantic[i];
    if (c > 2 || q > 2) throw Error('Expected three semantic classes');
    confusion[3*c + q]++;
    if (g === 255) { ignored++; continue; }
    if (g) add(gt, g, c, i);
    if (p) add(pred, p, q, i);
    if (g && p && c === q) {
      const key = g * 65536 + p;
      intersections.set(key, (intersections.get(key) || 0) + 1);
    }
  }
  return {gt:[...gt.values()], pred:[...pred.values()], confusion, ignored, intersections};
}

function boxArea(b) { return (b[2] - b[0]) * (b[3] - b[1]); }
function boxOverlap(a, b) {
  const dx = Math.min(a[2],b[2]) - Math.max(a[0],b[0]);
  const dy = Math.min(a[3],b[3]) - Math.max(a[1],b[1]);
  return Math.max(0,dx) * Math.max(0,dy);
}

// Independent assignment per photo and geometry. Include exact IoU ties at 0.5.
function match(scene, boxes) {
  const pairs = [];
  for (const g of scene.gt) for (const p of scene.pred) {
    if (g.cls !== p.cls) continue;
    const hit = boxes ? boxOverlap(g.box,p.box) : scene.intersections.get(g.id * 65536 + p.id);
    if (!hit) continue;
    const union = (boxes ? boxArea(g.box) + boxArea(p.box) : g.area + p.area) - hit;
    if (2 * hit >= union) pairs.push({g:g.id, p:p.id, cls:g.cls, iou:hit / union});
  }
  pairs.sort((a,b) => b.iou - a.iou || a.g - b.g || a.p - b.p);
  const parents = new Map(), used = new Set(), tp = [0,0], sum = [0,0];
  for (const pair of pairs) {
    if (parents.has(pair.g) || used.has(pair.p)) continue;
    parents.set(pair.g, pair.p);
    used.add(pair.p);
    tp[pair.cls - 1]++;
    sum[pair.cls - 1] += pair.iou;
  }
  return {parents, tp, sum};
}

function score(file, raw, output, w, h) {
  const s = instances(raw, output, w, h);
  const tally = list => [1,2].map(c => list.filter(x => x.cls === c).length);
  const masks = match(s, false), boxes = match(s, true);
  const row = {file, gt:tally(s.gt), pred:tally(s.pred), ignored:s.ignored, confusion:s.confusion,
    mask_tp:masks.tp, mask_sum_iou:masks.sum, box_tp:boxes.tp, box_sum_iou:boxes.sum};
  return {row, parents:masks.parents};
}

function summarize(counts, classes) {
  const pooled = Array(9).fill(0);
  for (const row of counts) row.confusion.forEach((v,i) => { pooled[i] += v; });
  const confusion = classes.map((_,c) => pooled.slice(3*c,3*c+3));
  const iou = {};
  classes.forEach((label,c) => {
    const correct = confusion[c][c];
    const union = confusion.reduce((s,r,k) => s + r[c] + confusion[c][k], 0) - correct;
    iou[label] = ratio(correct, union);
  });
  const semantic = {confusion, iou, miou:mean(Object.values(iou)),
    foreground_miou:mean(Object.values(iou).slice(1))};

  function byGroup(geometry) {
    const result = {};
    for (const [j,key] of ['all',...classes.slice(1)].entries()) {
      const value = pair => j === 0 ? pair[0] + pair[1] : pair[j-1];
      let gt = 0, pred = 0, tp = 0, sum_iou = 0, error = 0;
      for (const r of counts) {
        gt += value(r.gt);
        pred += value(r.pred);
        tp += value(r[geometry + '_tp']);
        sum_iou += value(r[geometry + '_sum_iou']);
        error += Math.abs(value(r.gt) - value(r.pred));
      }
      result[key] = {gt, pred, tp, fp:pred-tp, fn:gt-tp, sum_iou, precision:ratio(tp,pred),
        recall:ratio(tp,gt), f1:ratio(2*tp,gt+pred), pq:ratio(2*sum_iou,gt+pred), mae:error/counts.length};
    }
    return result;
  }
  return {semantic, mask:byGroup('mask'), box:byGroup('box')};
}

// These sparse, hand-picked AI landmarks are an illustration only. A parent is
// correct only when it is the prediction matched to that reference plant mask.
function inspect(plants, raw, leaves, parents, w, h) {
  const parentOf = new Map(leaves.list.map(leaf => [leaf.id, leaf.parent]));
  const stats = {plants:plants.length, points:0, on_leaf:0, correct_parent:0, pairs:0,
    pairs_both_hit:0, pairs_distinct:0, pairs_both_correct_parent:0, pairs_distinct_correct_parent:0};
  for (const plant of plants) {
    const matches = [];
    for (const [x,y] of plant.points) {
      assert(x >= 0 && x < w && y >= 0 && y < h);
      const i = y*w+x;
      assert.equal(raw[i*5+4], plant.id);
      assert.equal(raw[i*5+3], plant.class);
      const id = leaves.ids[i];
      if (id) assert(parentOf.has(id));
      const correct = id > 0 && parents.has(plant.id) && parentOf.get(id) === parents.get(plant.id);
      stats.points++;
      if (id) stats.on_leaf++;
      if (correct) stats.correct_parent++;
      for (const prev of matches) {
        stats.pairs++;
        if (!id || !prev.id) continue;
        stats.pairs_both_hit++;
        if (id !== prev.id) stats.pairs_distinct++;
        if (!correct || !prev.correct) continue;
        stats.pairs_both_correct_parent++;
        if (id !== prev.id) stats.pairs_distinct_correct_parent++;
      }
      matches.push({id,correct});
    }
  }
  return stats;
}

async function main(args) {
  if (args.length === 1 && args[0] === '--self-test') return selfTest();
  const [kind, split, dataDir, modelDir, output] = args;
  if (args.length !== 5 || !['field','soy'].includes(kind) || !['val','test'].includes(split)) {
    throw Error('Usage: node seven/evaluate.cjs field|soy val|test DATADIR MODELDIR OUTFILE');
  }
  const {create} = require('./net.js');
  const decoder = require('./decode.js');
  const classes = kind === 'field' ? ['background','maize','weed'] : ['background','soy','cotton'];
  const {photos, height, width, data} = array(read(dataDir,split + '.npy'));
  const files = readJSON(dataDir,'keys.json')[split];
  assert.equal(files.length, photos);
  assert.equal(new Set(files).size, photos);
  const wasm = read(__dirname,'engine.wasm');
  const net = await create(wasm,read(modelDir,kind + '.f16'),7);
  let blade, landmarks, points;
  if (kind === 'field' && split === 'test' && fs.existsSync(path.join(modelDir,'blade.f16'))) {
    blade = await create(wasm, read(modelDir,'blade.f16'),7);
    points = readJSON(__dirname,'landmarks.json').plants;
    assert(points.every(p => files.includes(p.file)), 'Missing a landmark image');
    landmarks = {description:'Qualitative check on AI-selected points only. Within-plant pairs compare distinct visible leaves. No expert leaf annotations or population estimates.', photos:0};
  }
  const counts = [], n = width*height, rgb = new Uint8Array(3*n);
  for (const [index,file] of files.entries()) {
    const raw = data.subarray(index*5*n, (index+1)*5*n);
    for (let i=0; i<n; i++) {
      rgb[3*i] = raw[5*i];
      rgb[3*i+1] = raw[5*i+1];
      rgb[3*i+2] = raw[5*i+2];
    }
    const result = decoder.decode(net.run(rgb,width,height),width,height,kind);
    const {row, parents} = score(file,raw,result,width,height);
    counts.push(row);
    const selected = points?.filter(p => p.file === file);
    if (selected?.length) {
      const leaves = decoder.link(result,blade.run(rgb,width,height),width,height);
      const details = inspect(selected,raw,leaves,parents,width,height);
      landmarks.photos++;
      for (const [k,v] of Object.entries(details)) landmarks[k] = (landmarks[k] || 0) + v;
    }
  }
  const report = {kind, split, photos, width, height, classes,
    protocol: 'Semantic IoU pools all pixels. Confusion rows are reference classes. Instance metrics drop reference ID 255 pixels on both sides and include every remaining nonempty object. Greedy one-to-one matches by class at IoU >= 0.5, descending IoU then ascending reference and prediction ID. All pools foreground objects. PQ = 2 * matched IoU sum / (gt + pred). Box PQ is a box analogue. MAE averages absolute per-photo count errors. Undefined ratios are null.',
    rows: 'Count pairs follow the two foreground classes in order. Confusion is flattened row-major. Ignored counts pixels with reference ID 255.',
    ...summarize(counts,classes), landmarks};
  fs.writeFileSync(output, JSON.stringify({...report,counts}, null, 2) + '\n');
  console.log(JSON.stringify(report, null, 2));
}

function selfTest() {
  // Two equal 0.5 overlaps compete for the same object. Class mismatches fail.
  const raw = Buffer.from([1,1,1,1,2,255,0,3].flatMap(id => [0,0,0,id===2?2:+!!id,id]));
  const result = {semantic:[1,1,1,1,1,1,0,1], ids:[8,8,7,7,9,10,0,11]};
  const {row, parents} = score('tiny',raw,result,8,1);
  assert.equal(parents.get(1),7);
  assert.deepEqual(row.gt,[2,1]);
  assert.deepEqual(row.pred,[4,0]);
  assert.deepEqual(row.mask_tp,[2,0]);
  assert.deepEqual(row.mask_tp,row.box_tp);
  assert.deepEqual(row.mask_sum_iou,[1.5,0]);
  const m = summarize([row],['background','maize','weed']);
  assert.equal(m.semantic.iou.maize,6/7);
  assert.equal(m.mask.all.f1,4/7);
  assert.equal(m.mask.all.pq,3/7);
  assert.equal(m.mask.all.mae,1);
  assert.equal(m.mask.weed.precision,null);
  const leaves = {ids:[1,1,2,3],list:[{id:1,parent:7},{id:2,parent:7},{id:3,parent:8}]};
  const check = inspect([{id:1,class:1,points:[[0,0],[1,0],[2,0],[3,0]]}],raw,leaves,parents,8,1);
  assert.equal(check.correct_parent,3);
  assert.equal(check.pairs,6);
  assert.equal(check.pairs_distinct,5);
  assert.equal(check.pairs_distinct_correct_parent,2);
  console.log('Synthetic checks passed.');
}

module.exports={array,score,summarize};
if(require.main===module)main(process.argv.slice(2)).catch(err => { console.error(err); process.exitCode = 1; });
