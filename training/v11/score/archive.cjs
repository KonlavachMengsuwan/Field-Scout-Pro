/* Replay the v1.0 browser exports against their archived, per-image scores. */
'use strict';
const fs = require('node:fs');
const paths = require('node:path');
const assert = require('node:assert/strict');
const { list,score,aggregate } = require('./index.cjs');
const E = paths.resolve(process.env.FSP_KIT || paths.join(__dirname,'../kit'),'work/detail/eval');
const read = f => fs.readFileSync(f,'utf8').replace(/^\uFEFF/,'');
const json = f => JSON.parse(read(f));
function csv(f) {
  // Browser exports have one record per line and can include quoted commas.
  const lines=read(f).trim().split(/\r?\n/);
  const fields=lines.shift().split(',');
  return lines.map(line=>{
    let cells=[], cell='', quoted=false;
    for(let i=0;i<line.length;i++) {
      if(line[i]==='"') {
        if(quoted && line[i+1]==='"') {cell+='"'; i++;}
        else quoted=!quoted;
      } else if(!quoted && line[i]===',') {cells.push(cell);cell='';}
      else cell+=line[i];
    }
    cells.push(cell);
    assert.ok(!quoted && cells.length===fields.length,f);
    return Object.fromEntries(fields.map((k,i)=>[k,cells[i]]));
  });
}
function predictions(mode='detail') {
  assert.ok(['detail','multi'].includes(mode));
  const photos=new Map();
  for (const g of ['fresh','original','extra','unseen','newtest']) {
    const file = f=>paths.join(E,mode+'-'+g+'-test',f);
    const run=json(file('batches.json'));
    assert.equal(run.split,'test');
    assert.equal(run.cohort,g);
    assert.ok(run.mode===mode || (mode==='multi' && g==='unseen' && run.mode==='overlap'));
    const before=photos.size;
    for(let i=0;i<run.batches;i++) {
      const checked=json(file('checked'+i+'.json'));
      assert.equal(checked.sha,run.app_sha256);
      const summary=csv(file('summary'+i+'.csv'));
      assert.deepEqual(checked.names,summary.map(r=>r.image));
      for(const row of summary) {
        assert.ok(!photos.has(row.image) && row.status==='ok' && row.scan_mode==='overlap');
        assert.deepEqual([+row.plant_threshold,+row.leaf_threshold,+row.weed_threshold],[.4,.4,.32]);
        if (mode==='detail') assert.equal(row.detail_scan,'true');
        photos.set(row.image,[]);
      }
      for(const row of csv(file('plant'+i+'.csv'))) {
        assert.ok(['weed','sugar beet','other crop'].includes(row.class));
        const plants=photos.get(row.image);
        assert.equal(plants.length+1,+row.plant_id);
        plants.push({...row,weed:row.class==='weed',box:[+row.x1,+row.y1,+row.x2,+row.y2]});
      }
      for(const row of summary) {
        const plants=photos.get(row.image);
        assert.equal(plants.length,+row.plants);
        assert.equal(plants.filter(p=>p.weed).length,+row.weeds);
      }
    }
    assert.equal(photos.size-before,run.images);
  }
  assert.deepEqual(new Set(photos.keys()),new Set(list('all')));
  return photos;
}
function rows(split='test',mode='detail') {
  assert.ok(['test','all'].includes(split),'Use test or all for archived predictions');
  const plants=predictions(mode);
  const archived=csv(paths.join(E,'per-photo.csv'));
  const keys={
    crop_ref:'total',crop_pred:'pred',crop_hit:'tp',
    weed_ref:'weed_total',weed_pred:'weed_pred',weed_hit:'weed_tp',
    tiny_ref:'under_30_gt',tiny_hit:'under_30_hit',tiny_pred:'under_30_pred',
    tiny_pred_hit:'under_30_pred_tp',small_ref:'weed_small',small_hit:'weed_small_tp'
  };
  const perPhoto=new Map(archived.map(r=>[r.photo,r]));
  const output=list(split).map(name=>{
    const row=score(name,plants.get(name));
    const a=perPhoto.get(name);
    assert.equal(row.session,a.session);
    assert.equal(row.group,a.group);
    for(const [k,v] of Object.entries(keys))
      assert.equal(row[k],+a[mode+'_'+v],name+' '+k);
    return row;
  });
  const a=aggregate(output);
  const saved=json(paths.join(E,'results.json'))[mode][split==='test'?'combined':'all'];
  assert.equal(a.tiny_same,saved.weed.by_long_edge_px.under_30.within_band_matches);
  assert.equal(a.tiny_mae,saved.weed.tiny_count_mae);
  assert.equal(a.weed_mae,saved.weed.count_mae);
  assert.equal(a.crop_mae,saved.count.mae);
  return output;
}
module.exports={predictions,rows};
if(require.main===module) console.log(JSON.stringify(rows(...process.argv.slice(2))));
