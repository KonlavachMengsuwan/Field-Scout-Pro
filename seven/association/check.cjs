/* Offline integrity and geometry checks. Run node seven/association/check.cjs. */
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const crypto=require('node:crypto');
const {predict}=require('./infer.js');
const {select,summary}=require('./compare.cjs');
const read=f=>fs.readFileSync(path.resolve(__dirname,f));
const json=f=>JSON.parse(read(f));
const val=json('val.json'),leaf=json('leaves.json'),test=json('test.json'),ci=json('paired.json');
const original='field/1/original';
const release=JSON.parse(read('../worker.js').toString('utf8').match(/const release=(.+);/)[1]);
assert.equal(Object.keys(val.scores).length,84);
assert.equal(select(val.scores),val.selected);
const old=leaf.scores[val.selected],d=leaf.scores[val.selected+'/D'];
assert.deepEqual(old,val.scores[val.selected]);
assert.equal(leaf.selected,d.objective>old.objective&&d.pointRate>=old.pointRate&&d.pairRate>=old.pairRate?
  val.selected+'/D':val.selected);
assert.equal(leaf.selected,test.selected);
assert.equal(ci.selected,test.selected);
assert.equal(release.id,test.selected);
const [parent,count,method,extra]=release.id.split('/');
assert.equal(release.method,method);
assert.equal(release.passes,Number(count));
assert.deepEqual(release.files,[parent==='field'?'field.f16':'association/'+parent+'/parent.f16',
  extra?'association/D/leaves.f16':'blade.f16']);
for(const [file,expected] of Object.entries(json('../models.json'))){
  assert.equal(crypto.createHash('sha256').update(read('../'+file)).digest('hex'),expected);
}
const before=json('../field-test.json');
assert.deepEqual(test.rows[original].map(x=>x.row.file),before.counts.map(r=>r.file));
for(const [i,x] of test.rows[original].entries()){
  for(const key of ['gt','pred','box_tp','mask_tp','confusion'])assert.deepEqual(x.row[key],before.counts[i][key]);
}
const agree=(a,b)=>assert(Math.abs(a-b)<2e-7,a+' and '+b+' differ');
for(const [id,rows] of Object.entries(test.rows)){
  assert.equal(rows.length,26);
  const s=summary(rows,'test'),reported=test.scores[id];
  for(const key of ['pointRate','pairRate','overlap','mask','box','mae','tinyRecall'])agree(s[key],reported[key]);
  for(const key of ['all','maize','weed','original','dense'])assert.deepEqual(s[key],reported[key]);
}
const coverage=json('coverage.json').overall,common=json('common.json');
assert.equal(coverage.both,common.points);
agree(common.before,coverage.correctBefore/coverage.both);
agree(common.after,coverage.correctAfter/coverage.both);
assert.equal(coverage.newCorrect+coverage.correctAfter,test.scores[test.selected].all.correct);
assert.equal(coverage.oldCorrect+coverage.correctBefore,test.scores[original].all.correct);
const initial=test.scores[original];
assert.equal(initial.original.correct,before.landmarks.correct_parent);
assert.equal(initial.original.success,before.landmarks.pairs_distinct_correct_parent);
assert.equal(initial.all.points,277);
assert.equal(initial.all.pairs,346);
for(const [name,value] of Object.entries(ci.metrics)){
  agree(value.baseline,initial[name]);agree(value.selected,test.scores[test.selected][name]);
}
for(const [w,h] of [[17,8],[1,11],[22,31],[32,32]])for(const channels of [3,4]){
  const n=w*h,image=Uint8Array.from({length:channels*n},(_,i)=>(i*31+17)%251);
  // A covariant vector field pointing from the center to each pixel. After
  // inverse rotation, all orientations must give the same field.
  const fake={run:(bytes,a,b)=>Array.from({length:7},(_,ch)=>
    Float32Array.from({length:n},(_,i)=>ch===4?i%a-(a-1)/2:
      ch===5?Math.floor(i/a)-(b-1)/2:bytes[channels*i]))};
  for(const passes of [1,2,4])assert.deepEqual(predict(fake,image,w,h,passes),fake.run(image,w,h));
}
console.log('Verified orientations, release files, model selection, original results and paired test summaries.');
