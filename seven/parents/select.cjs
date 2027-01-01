/* Choose all operating points on validation only. Freeze before testing. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const [split,root]=process.argv.slice(2);
assert(['val','test'].includes(split)&&root);
const read=f=>JSON.parse(fs.readFileSync(path.join(root,f+'.json'),'utf8'));
const round=(k,x)=>typeof x==='number'?Number(x.toFixed(7)):x;
const write=(k,p)=>fs.writeFileSync(path.join(root,k+'.json'),JSON.stringify(p,round,2)+'\n');
const rate=a=>a.hits/a.n;
function select(){
  const scores={};
  for(const name of ['B','context','contact','B-context','B-contact'])for(const fix of ['repair','recovery'])
    Object.assign(scores,read('val/'+name+'_'+fix));
  const baseline='B_repair_0',r=scores[baseline],a=r.all;
  assert.equal(Object.keys(scores).length,40);
  assert.deepEqual([a.eligible,a.overlap.hits,a.all.hits,a.small.hits],[32,13,187,98]);
  for(const s of Object.values(scores)){
    const m=s.all,f=s.field;
    s.objective=.30*m.eligible/m.overlap.n+.20*rate(m.overlap)+.15*s.cover+.15*f.maskPQ+.10*f.tinyRecall+.10*rate(m.all);
    s.eligible=f.maskF1>=r.field.maskF1-.005&&f.maskPQ>=r.field.maskPQ-.005&&f.tinyRecall>=r.field.tinyRecall-.01&&
      rate(m.all)>=rate(a.all)-.015&&rate(m.small)>=rate(a.small)-.02&&m.overlap.hits>=a.overlap.hits&&m.eligible>=a.eligible;
  }
  const rank=Object.keys(scores).sort((x,y)=>scores[y].objective-scores[x].objective||x.localeCompare(y));
  const allowed=rank.filter(k=>scores[k].eligible);
  const preferred=allowed.filter(k=>scores[k].all.eligible>a.eligible&&scores[k].objective>r.objective);
  const best=preferred[0]||allowed[0];
  const comparison=pred=>[...allowed,...rank].find(k=>pred(scores[k].config));
  const ids={baseline,grouping:comparison(c=>c.source==='B'&&c.fix==='repair'&&c.post),
    context:comparison(c=>c.source==='context'&&c.fix==='repair'),
    contact:comparison(c=>c.source==='contact'&&c.fix==='repair'),
    blend:comparison(c=>c.source.includes('-')),
    recovery:comparison(c=>c.source==='B'&&c.fix==='recovery'),
    selected:best};
  const conf=scores[best].config;
  if(ids.grouping===ids.selected)delete ids.grouping;
  if(conf.post&&best.slice(0,-1)+'0'!==baseline)ids.beforeJoin=best.slice(0,-1)+'0';
  if(conf.source!=='B'||conf.fix!=='repair')ids.groupOnly='B_repair_'+best.slice(-1);
  const configs=Object.fromEntries(Object.entries(ids).map(([k,v])=>[k,scores[v].config]));
  const selection={id:best,passed:!!preferred.length,ids,configs};
  write('validation',{selection,scores});write('selection',selection);
  console.log(selection.id,selection.passed,allowed.length,preferred.length);
  for(const k of [...rank.slice(0,6),...new Set(Object.values(ids))]){
    const s=scores[k],m=s.all;
    console.log(k,s.eligible,s.objective.toFixed(4),m.eligible,s.covered,m.overlap.hits,m.all.hits,m.small.hits,s.field.maskF1.toFixed(4),s.field.tinyRecall.toFixed(4));
  }
}
function results(){
  const selection=read('selection'),scores={},rows={},fieldCounts={};
  for(const [id,c] of Object.entries(selection.configs)){
    const s=read('test/'+c.source+'_'+c.fix)[id];
    assert.deepEqual(c,s.config);
    if(s.rows){
      rows[id]=s.rows;fieldCounts[id]=s.counts;
      delete s.rows;delete s.counts;
    }
    scores[id]=s;
    console.log(id,s.all.eligible,s.covered,s.all.overlap.hits,s.all.all.hits,s.all.small.hits,s.field.maskF1.toFixed(4),s.field.maskPQ.toFixed(4),s.field.tinyRecall.toFixed(4));
  }
  assert.deepEqual(JSON.parse(JSON.stringify(rows.baseline,round)),require('../overlap/results.json').rows.selected);
  write('results',{selection,scores,rows,fieldCounts});
}
if(split==='val')select();else results();
