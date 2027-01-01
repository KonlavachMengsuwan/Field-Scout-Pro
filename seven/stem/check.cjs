/* Offline checks. Run node seven/stem/check.cjs from the repository root.
   The optional --geometry-only flag skips release files during development. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {createHash,webcrypto} = require('node:crypto');
const vm = require('node:vm');
const {predict} = require('./predict.js');
const {trace,reunite} = require('./connect.js');
const read = file => fs.readFileSync(path.resolve(__dirname,file));
const json = file => JSON.parse(read(file).toString('utf8').replace(/^\uFEFF/,''));

// Two differently colored pixels are the targets of the two vector pairs.
// Find them afresh in each rotated raster, independently of predict's permutation.
function rotations(w,h,c) {
  const n = w*h;
  const image = Uint8Array.from({length:c*n},(_,i)=>(i*31+17)%251);
  image[c*(w-1)] = 255;
  image[c*(w*(h-1))+1] = 255;
  const calls = [];
  const net = {run(bytes,a,b) {
    calls.push([a,b]);
    assert.equal(bytes.length,c*a*b);
    const locate = ch => {
      const pos = bytes.findIndex((v,i)=>i%c===ch && v===255);
      assert(pos>=0);
      const j = (pos-ch)/c;
      return [j%a,Math.floor(j/a)];
    };
    const base=locate(0),hub=locate(1);
    const out = Array.from({length:7},()=>new Float32Array(a*b));
    for (let i=0;i<a*b;i++) {
      const x=i%a,y=Math.floor(i/a);
      out[0][i]=bytes[c*i];
      out[1][i]=bytes[c*i+1];
      out[2][i]=(base[0]-x)/64;
      out[3][i]=(base[1]-y)/64;
      out[4][i]=(hub[0]-x)/64;
      out[5][i]=(hub[1]-y)/64;
      out[6][i]=bytes[c*i+2]+(c===4?bytes[c*i+3]*256:0);
    }
    return out;
  }};
  const expected = net.run(image,w,h);
  const original = image.slice();
  for (const passes of [1,4]) {
    calls.length=0;
    const snapshots=[];
    const actual=predict(net,image,w,h,passes,(count,maps)=>{
      snapshots.push(count);
      assert.deepEqual(maps,expected);
    });
    assert.deepEqual(calls,[[w,h],[h,w],[w,h],[h,w]].slice(0,passes));
    assert.deepEqual(snapshots,passes===1?[1]:[1,4]);
    assert.deepEqual(actual,expected);
    assert.deepEqual(image,original);
  }
  assert.throws(()=>predict(net,image,w,h,2));
}

function projection() {
  const w=13,h=9,n=w*h;
  const maps=Array.from({length:7},()=>new Float32Array(n));
  maps[6].fill(-12);
  const plants={ids:new Uint16Array(n),list:[{id:1,cls:1},{id:2,cls:2}]};
  const leaves={ids:new Uint16Array(n),list:[{id:1,parent:1},{id:2,parent:1},{id:3,parent:2}]};
  for(let y=1;y<=7;y++) for(let x=0;x<w;x++){
    const i=y*w+x;
    if(x===6) continue;
    plants.ids[i]=x<6?1:2;
    // Two blades share a plant. The third is U-shaped with a hollow center.
    if (y>=2&&y<=6) {
      if(x<=2) leaves.ids[i]=1;
      if(x===4||x===5) leaves.ids[i]=2;
      if(x===8||x===12||(y===6&&x>=8)) leaves.ids[i]=3;
    }
    // All blade votes point to background. Projection must stay in the blade.
    maps[2][i]=(6-x)/64;
    maps[3][i]=(4-y)/64;
    maps[4][i]=((x<6?2:9)-x)/64;
    maps[5][i]=(4-y)/64;
  }
  maps[6][4*w+3]=8;
  maps[6][5*w+9]=8;
  maps[6][4*w+6]=20; // stronger background peak must be ignored
  const before=[plants.ids.slice(),leaves.ids.slice()];
  assert.equal(reunite(plants,maps,w,0),plants);
  trace(plants,leaves,w,maps,'vectors');
  assert.deepEqual(plants.list.map(p=>p.junction),[[2,4],[9,4]]);
  trace(plants,leaves,w,maps,'peak');
  assert.deepEqual(plants.list.map(p=>p.junction),[[3,4],[9,5]]);
  assert.deepEqual(leaves.list.map(l=>l.base),[[2,4],[5,4],[8,4]]);
  assert.deepEqual(leaves.list.map(l=>l.gapPx),[1,2,1.41]);
  const at=([x,y])=>y*w+x;
  for (const leaf of leaves.list) {
    assert.deepEqual(leaf.junction,plants.list[leaf.parent-1].junction);
    assert.equal(plants.ids[at(leaf.junction)],leaf.parent);
    for(const point of [leaf.interior,leaf.base]){
      assert.equal(leaves.ids[at(point)],leaf.id);
      assert.equal(plants.ids[at(point)],leaf.parent);
    }
  }
  assert.deepEqual([plants.ids,leaves.ids],before);
}

async function releaseCheck() {
  const worker=read('../worker.js').toString('utf8');
  // Use the actual worker constants and handler. The mock fetch only supplies
  // local manifest entries from the release. No network or browser is needed.
  const hashes=json('../models.json');
  const requests=[],replies=[],steps=[];
  const sandbox={
    onmessage:null, crypto:webcrypto,
    importScripts(...files) {
      assert.deepEqual(files,['net.js','decode.js','association/infer.js?v=7','stem/predict.js','stem/connect.js','detail/infer.js?v=6','crowd/infer.js?v=7','overlap/infer.js','parents/infer.js']);
    },
    SevenNet:require('../net.js'), SevenDecode:require('../decode.js'),
    SevenParent:require('../association/infer.js'),
    StemPredict:{predict(...args){steps.push(args[4]);return predict(...args);}},
    StemConnect:{
      reunite(...args){steps.push(args[3]);return reunite(...args);},
      trace(...args){steps.push(args[4]);return trace(...args);}
    },
    async fetch(file){
      if(/^models\.json(?:\?v=\d+)?$/.test(file)) return {ok:true,json:async()=>hashes};
      assert(Object.hasOwn(hashes,file)&&/^[A-Za-z0-9_/]+\.(?:wasm|f16)$/.test(file));
      requests.push(file);
      return {ok:true,arrayBuffer:async()=>Uint8Array.from(read('../'+file)).buffer};
    },
    postMessage(message){if(!message.status) replies.push(message);}
  };
  const configText=vm.runInNewContext(worker+'\nJSON.stringify({connected,stemConfig,release});',
    sandbox,{filename:'worker.js',timeout:2000});
  const {connected:profile,stemConfig:config,release}=JSON.parse(configText);
  const expected={localizer:'B/4/peak',strength:0};
  assert.deepEqual(config,expected);
  const validation=json('validation.json');
  assert.deepEqual(validation.selection,config);
  // Repeat both selection stages using validation data only.
  const loss=key=>{
    const m=validation.first[key].all;
    assert(Number.isFinite(m.normHub)&&Number.isFinite(m.normBase));
    return (m.normHub+m.normBase)/2;
  };
  const keys=Object.keys(validation.first).filter(k=>k!=='geometry');
  assert.equal(keys.length,12);
  assert.equal(keys.sort((a,b)=>loss(a)-loss(b))[0],config.localizer);
  const trials=validation.trials,baseline=trials.merge0.ownership;
  let strength=0;
  for(const s of [.8,1.3,1.8]){
    const row=trials['merge'+s],metrics=row.ownership;
    if(metrics.mask>=baseline.mask && metrics.tinyRecall>=baseline.tinyRecall-.01 &&
       metrics.pointRate>=baseline.pointRate && metrics.pairRate>=baseline.pairRate &&
       row.all.both>trials['merge'+strength].all.both) strength=s;
  }
  assert.equal(strength,config.strength);
  assert.deepEqual(json('selection.json'),config);
  assert.deepEqual(json('results.json').selection,config);
  const choice=json('../association/leaves.json').selected;
  assert.equal(choice,'B/4/broadJoin/D');
  assert.equal(profile.id,choice+'+stem-'+config.localizer);
  assert.equal(profile.passes,4);
  assert.equal(profile.method,'broadJoin');
  assert.deepEqual(profile.files,['association/B/parent.f16','association/D/leaves.f16','stem/B/stem.f16']);
  assert.equal(release.id,choice);
  assert.deepEqual(release.files,profile.files.slice(0,2));
  for(const name of ['engine.wasm',...profile.files]){
    const bytes=read('../'+name);
    if(name.endsWith('.f16')) assert.equal(bytes.length,2*(387568+9*7));
    assert.equal(createHash('sha256').update(bytes).digest('hex'),hashes[name],name);
  }
  const w=61,h=39,pixels=Uint8ClampedArray.from({length:4*w*h},(_,i)=>(i*31+17)%251);
  for(const name of ['updated','stem']){
    requests.length=0;
    await sandbox.onmessage({data:{kind:'field',w,h,pixels,profile:name}});
    const target=name==='stem'?profile:release;
    assert.deepEqual(requests,['engine.wasm',...target.files]);
    assert.equal(replies.at(-1)?.pipeline,target.id,'Worker failed for '+name);
  }
  assert.deepEqual(steps,[4,0,'peak']);
  assert.equal(replies.length,2);
  for(const field of ['result','leaves']){
    assert.equal(replies[1][field].ids.length,w*h);
    assert.deepEqual(replies[1][field].ids,replies[0][field].ids,'Changed '+field+' masks');
  }
  console.log('Verified validation selection, worker execution, unchanged masks and manifest hashes for '+profile.id+'.');
}

assert(process.argv.length===2 || (process.argv.length===3&&process.argv[2]==='--geometry-only'));
for(const [w,h] of [[17,8],[6,19],[1,11],[32,1],[305,173],[23,47]])
  for(const c of [3,4]) rotations(w,h,c);
projection();
console.log('Verified both vector pairs on 12 rectangular RGB/RGBA inputs and projected attachment points.');
if(process.argv.length===2) releaseCheck().catch(e=>{console.error(e);process.exitCode=1;});
