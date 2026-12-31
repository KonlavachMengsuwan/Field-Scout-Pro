/* Field Scout Pro v1.1 • local paired field evaluation.
   Input is the final, post-competition set of boxes in native image coordinates.
   Replicates work/detail/eval/score.py from the verified v1.0 training kit. */
'use strict';
const fs = require('node:fs');
const paths = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');

const W = paths.resolve(process.env.FSP_KIT || paths.join(__dirname, '../kit'), 'work');
const CROP = new Set([1,2,3,4,5,6,7,8,9,10,11,12,13,15,18,24,27,94]);
const WEED = new Set([22,29,30,31,32,33,34,35,36,37,38,39,41,42,44,45,47,48,49,50,
  51,52,54,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,
  79,80,81,83,84,85,86,87,88,89,91,96]);
const digest = a => createHash('sha256').update(a).digest('hex');
const dict = new Map(), strata = new Map(), seen = new Map();
const splits = {val:[], test:[], all:[]};

function addManifest(relative, partition, group, expected, stratum=0) {
  let manifest = paths.join(W, relative);
  if (!fs.existsSync(manifest)) manifest = manifest.replace('.csv','-expected.csv');
  const lines = fs.readFileSync(manifest,'utf8').replace(/^\uFEFF/,'').trim().split(/\r?\n/);
  const fields = lines.shift().split(',');
  let count = 0;
  for (const line of lines) {
    const cells = line.split(',');
    const {name,session,split,sha256} = Object.fromEntries(fields.map((k,i)=>[k,cells[i]]));
    if (split !== partition) continue;
    assert.ok(name.startsWith(session+'-') && name.endsWith('.jpg') && !dict.has(name), name);
    assert.ok(!seen.has(session) || seen.get(session) === split, session);
    seen.set(session, split);
    if (stratum) {
      assert.ok(!strata.has(session) || strata.get(session) === stratum);
      strata.set(session, stratum);
    }
    const block = strata.get(session) || (split === 'val' ? 0 : 3);
    const file = paths.join(paths.dirname(manifest),'frames',name);
    dict.set(name,{name,session,group,stratum:block,file,sha256});
    if (split === 'val') splits.val.push(name);
    else {
      splits.all.push(name);
      if (group !== 'unseen' && group !== 'newtest') {
        assert.ok(block === 1 || block === 2);
        splits.test.push(name);
      }
    }
    ++count;
  }
  assert.equal(count, expected, manifest);
}
addManifest('distance/frames.csv','val','original',61);
addManifest('balanced/data/extra.csv','val','fresh',84);
addManifest('overlap/supplement/val.csv','val','supplement',57);
addManifest('detail/potatoes/newval.csv','val','newval',2);
addManifest('balanced/data/extra.csv','test','fresh',108,2);
addManifest('distance/frames.csv','test','original',93,1);
addManifest('multi/extra/test.csv','test','extra',23);
addManifest('multi/extra/unseen/test.csv','test','unseen',4);
addManifest('detail/potatoes/newtest.csv','test','newtest',3);
for (const [k,total] of [['val',53],['test',58],['all',60]]) {
  assert.equal(new Set(splits[k].map(n=>dict.get(n).session)).size,total,k);
}

function list(split) {
  assert.ok(Object.hasOwn(splits,split), 'Use val, test or all');
  return splits[split].slice();
}
function info(name) {
  const d = dict.get(name);
  if (!d) throw new RangeError('Outside evaluation manifests: '+name);
  return d;
}
function path(name) {return info(name).file;}

// score.py rounds each x, y, width and height independently with Python round.
function round(x) {
  const n = Math.floor(x);
  return x - n === .5 && n % 2 === 0 ? n : Math.round(x);
}
let loaded = false;
function initialize() {
  const raw = fs.readFileSync(paths.join(W,'species/samples.json'));
  assert.equal(digest(raw),'141047084f45061e4db3a6e41ae17d9d9273fe2bb2eb2fe9cbb36fcc8c6254e2');
  const {samples} = JSON.parse(raw.toString('utf8').replace(/^\uFEFF/,''));
  for (const s of samples) {
    const d = dict.get(s.filepath.split(/[\\/]/).pop());
    if (!d) continue;
    assert.ok(!d.refs, d.name);
    const {width:w, height:h} = s.metadata;
    assert.equal(w,1920);
    assert.equal(h,1088);
    d.refs = [];
    for (const a of s.ground_truth?.detections || []) {
      const id = Number(a.label_id), weed = WEED.has(id);
      if (!(weed || CROP.has(id))) continue;
      const [x,y,b,c] = a.bounding_box.map((u,j)=>round(u*(j%2 ? h:w)));
      const hi=Math.max(b,c), lo=Math.min(b,c);
      const small = lo>=20 && hi>=30 && hi<160 && hi<=lo*3 && Math.min(x,y,w-x-b,h-y-c)>=2;
      d.refs.push(Object.freeze({id,weed,box:Object.freeze([x,y,x+b,y+c]),tiny:hi<30,small}));
    }
    Object.freeze(d.refs);
    d.weeds = d.refs.filter(a=>a.weed);
    d.crops = d.refs.filter(a=>!a.weed);
  }
  for (const d of dict.values()) assert.ok(d.refs,d.name);
  loaded = true;
}
function refs(name) {
  if (!loaded) initialize();
  return info(name).refs;
}

const area = b => (b[2]-b[0])*(b[3]-b[1]);
const tiny = b => Math.max(b[2]-b[0], b[3]-b[1]) < 30;
function iou(a,b) {
  const w=Math.min(a[2],b[2])-Math.max(a[0],b[0]);
  const h=Math.min(a[3],b[3])-Math.max(a[1],b[1]);
  if (w<=0 || h<=0) return 0;
  return w*h/(area(a)+area(b)-w*h);
}
function match(gt,preds) {
  // Resolve exact ties by decreasing reference, then prediction index as in score.py.
  const pairs=[];
  for(let i=0;i<gt.length;i++) for(let j=0;j<preds.length;j++) {
    const v=iou(gt[i].box,preds[j].box);
    if(v>=.50) pairs.push({i,j,v});
  }
  pairs.sort((a,b)=>b.v-a.v || b.i-a.i || b.j-a.j);
  const matched=new Map(),used=new Set();
  for(const {i,j} of pairs) if(!matched.has(i) && !used.has(j)) {
    matched.set(i,j);
    used.add(j);
  }
  return matched;
}

function score(name,items) {
  if(!loaded) initialize();
  const {weeds,crops,session,group,stratum}=info(name);
  const wp=[], cp=[];
  for(const p of items) {
    const b=p.box;
    if(!b || b.length!==4 || !b.every(Number.isFinite) || b[2]<=b[0] || b[3]<=b[1]) {
      throw new Error('Invalid box on '+name);
    }
    (p.weed ? wp:cp).push(p);
  }
  const wm=match(weeds,wp), cm=match(crops,cp);
  // Size strata are assigned AFTER global matching. Each rate uses its own numerator.
  let tiny_hit=0, tiny_pred_hit=0, small_hit=0, tiny_same=0;
  for(const [i,j] of wm) {
    const t=tiny(wp[j].box);
    tiny_hit += Number(weeds[i].tiny);
    tiny_pred_hit += Number(t);
    tiny_same += Number(t && weeds[i].tiny);
    small_hit += Number(weeds[i].small);
  }
  return {
    name,session,group,stratum,
    crop_ref:crops.length, crop_pred:cp.length, crop_hit:cm.size,
    weed_ref:weeds.length, weed_pred:wp.length, weed_hit:wm.size,
    tiny_ref:weeds.filter(v=>v.tiny).length, tiny_pred:wp.filter(v=>tiny(v.box)).length,
    tiny_hit,tiny_pred_hit,tiny_same,
    small_ref:weeds.filter(v=>v.small).length,small_hit
  };
}

function aggregate(rows) {
  assert.ok(Array.isArray(rows) && rows.length>0, 'No scored rows');
  const out={frames:rows.length,sessions:new Set(rows.map(r=>r.session)).size};
  const sum=f=>rows.reduce((n,r)=>n+f(r),0);
  const divide=(a,b)=>b ? a/b:null;
  for(const k of ['tiny','weed','crop']) {
    const r=k+'_ref',p=k+'_pred',h=k+'_hit',u=k==='tiny'?'tiny_pred_hit':h;
    for(const key of [r,p,h,u]) out[key]=sum(x=>x[key]);
    const recall=divide(out[h],out[r]),precision=divide(out[u],out[p]);
    out[k+'_recall']=recall;
    out[k+'_precision']=precision;
    out[k+'_f1']=precision===null || recall===null ? null :
      (precision+recall>0 ? 2*precision*recall/(precision+recall) : 0);
    out[k+'_fp']=out[p]-out[u];
    out[k+'_fn']=out[r]-out[h];
    out[k+'_mae']=sum(x=>Math.abs(x[p]-x[r]))/rows.length;
    out[k+'_bias']=(out[p]-out[r])/rows.length;
  }
  out.tiny_same=sum(x=>x.tiny_same);
  out.small_ref=sum(x=>x.small_ref);
  out.small_hit=sum(x=>x.small_hit);
  out.small_recall=divide(out.small_hit,out.small_ref);
  return out;
}

module.exports={list,path,refs,score,aggregate,match,iou};
if (require.main===module) {
  for(const split of ['val','test','all']) {
    const names=list(split);
    for(const n of names) assert.equal(digest(fs.readFileSync(path(n))),info(n).sha256,n);
    const empty=aggregate(names.map(n=>score(n,[])));
    console.log(split, empty.frames, empty.sessions, empty.crop_ref, empty.weed_ref, empty.tiny_ref, empty.small_ref);
  }
}
