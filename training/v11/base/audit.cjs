// Check that the v1.0 browser, evaluation release and replay use the same code.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {jobs,W,hash} = require('./manifest.cjs');
const {list} = require('../score/index.cjs');

const app = fs.readFileSync(path.resolve(W,'../outputs/Field-Scout-Pro-Detail-Edition.html'));
const sha256 = hash(app);
assert.equal(sha256,'3dd829b664bdb814b781d8fd44c498cd58cfa87169a4a443101b606cd21a0858');
// The about dialog was updated after the original test. Preserve scan.cjs's exact byte boundaries.
const start = app.indexOf('<div id="aboutText">'), end = app.indexOf('</dialog>',start);
assert(start > 0 && end > start);
const runtime = createHash('sha256').update(app.subarray(0,start)).update(app.subarray(end+9)).digest('hex');
const groups = {};
for (const key of ['original','fresh','extra','unseen','newtest']) {
  const plan = JSON.parse(fs.readFileSync(path.join(W,'detail/eval/detail-'+key+'-test/batches.json'),'utf8'));
  assert.equal(plan.runtime_sha256,runtime,key);
  const items = jobs.test.filter(j=>j.cohort===key);
  assert.equal(plan.images,items.length);
  groups[key] = items.length;
}
const modules = {};
for (const [file,key] of [
  ['overlap/overlap.js','Overlap'],['cropcount/mix.js','ScoutMix'],['detail/detail.js','Detail']
]) {
  const text = fs.readFileSync(path.join(W,file),'utf8').replace(/\r/g,'').trim();
  const marker = 'const '+key+'=';
  const i = app.indexOf(marker);
  assert(i>0 && text.includes(marker));
  const embedded = app.subarray(i,app.indexOf('</script>',i)).toString('utf8').replace(/\r/g,'').trim();
  assert.equal(embedded,text.slice(text.indexOf(marker)));
  modules[key] = hash(embedded);
}
assert.deepEqual(new Set(jobs.val.map(r=>r.name)),new Set(list('val')));
assert.deepEqual(new Set(jobs.test.map(r=>r.name)),new Set(list('all')));
assert.deepEqual(new Set(jobs.test.slice(0,224).map(r=>r.name)),new Set(list('test')));
const audit = {sha256, runtime, modules, validation:jobs.val.length, test:groups};
fs.writeFileSync(path.join(__dirname,'audit.json'),JSON.stringify(audit,null,2));
console.log(JSON.stringify(audit));
