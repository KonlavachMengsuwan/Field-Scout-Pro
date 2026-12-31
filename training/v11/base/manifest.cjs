'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const W=path.resolve(process.env.FSP_KIT||path.join(__dirname,'../kit'),'work');
const hash=b=>createHash('sha256').update(b).digest('hex');
const jobs={val:[],test:[]};
for(const [folder,table,cohort]of [
 ['distance','frames','original'],['balanced/data','extra','fresh'],['overlap/supplement','val','overlap'],
 ['detail/potatoes','newval','newval'],['multi/extra','test','extra'],['multi/extra/unseen','test','unseen'],['detail/potatoes','newtest','newtest']
]){
 const p=path.join(W,folder,table);
 const lines=fs.readFileSync(fs.existsSync(p+'.csv')?p+'.csv':p+'-expected.csv','utf8').trim().replace(/^\uFEFF/,'').split(/\r?\n/);
 const fields=lines.shift().split(',');
 for(const line of lines){
  const values=line.split(',');
  const {name,split,session,sha256}=Object.fromEntries(fields.map((f,i)=>[f,values[i]]));
  if(!jobs[split])continue;
  const photo=folder+'/frames/'+name;
  assert.equal(hash(fs.readFileSync(path.join(W,photo))),sha256);
  jobs[split].push({name,session,cohort,photo,sha256});
 }
}
assert.equal(jobs.val.length,204);assert.equal(jobs.test.length,231);
assert.equal(hash(JSON.stringify(jobs.val)),'2fecf6874d027a0b3d5287f18fce504b95a3ae31b06ec665ecd076eade87230a');
assert.equal(hash(JSON.stringify(jobs.test)),'9574a3b38d6c74b36c92b78ae7a06d19c063bfb54080b36242f8da3cf963a66c');
assert.equal(new Set([...jobs.val,...jobs.test].map(r=>r.name)).size,435);
assert.equal(new Set([...jobs.val,...jobs.test].map(r=>r.sha256)).size,435);
const vs=new Set(jobs.val.map(r=>r.session)),ts=new Set(jobs.test.map(r=>r.session));
assert.equal(vs.size,53);assert.equal(ts.size,60);
for(const key of ts)assert(!vs.has(key));
if(require.main===module)for(const k of Object.keys(jobs))fs.writeFileSync(path.join(__dirname,k+'.json'),JSON.stringify(jobs[k],null,2));
module.exports={jobs,W,hash};
