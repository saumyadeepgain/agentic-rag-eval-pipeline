'use strict';
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const root=path.join(__dirname,'../web/models'),base=require('../web/models/rag-engine'),next=require('../web/models/selective-reader');
const load=n=>{const t=fs.readFileSync(path.join(root,n),'utf8');return JSON.parse(t.slice(t.indexOf('=')+1).trim().slice(0,-1))}
const old=load('rag-weights.js'),newer=load('selective-weights.js');
const sources=['The library opened in May 2018. It has fifty books.','The archive is in Chennai. It holds photographs and maps.','The campus cafe opens at noon. The cafe serves coffee.'];
const corpus=base.prepare(sources);
test('baseline probe retained',()=>assert.ok(Math.abs(base.predict(Array.from({length:22},(_,i)=>i/21),old.layers)-old.probe)<1e-5));
test('fit partitions and calibration bounds recorded',()=>{
 const p=newer.protocol;assert.equal(p.rank_fit_queries+p.gate_fit_queries+p.calibration_queries,13309);
 assert.equal(p.article_counts.rank+p.article_counts.gate+p.article_counts.cal,45);
 assert.equal(newer.rankerKind,'old'); // keep comparator rather than select on dev
 for(const name of ['balanced','strict','recall'])assert.ok(p.calibration[name].false_acceptance<=p.calibration[name].target_false_acceptance);
 assert.ok(newer.thresholds.strict>=newer.thresholds.balanced&&newer.thresholds.balanced>=newer.thresholds.recall);
});
test('source quote and offsets exact; no answer generated outside text',()=>{
 const r=next.search(corpus,'When did the library open?',old,newer,'balanced');
 assert.ok(r.answer);assert.equal(r.answer.doc,0);assert.equal(r.answer.text,'The library opened in May 2018.');
 assert.equal(sources[r.answer.doc].slice(r.answer.start,r.answer.end),r.answer.text);
 assert.equal(r.rows[0].featuresV2.length,newer.protocol.feature_fixture.rank_count);
 assert.equal(next.gateFeatures(r.rows).length,newer.protocol.feature_fixture.gate_count);
});
test('unsupported mixed lexical overlap abstains in fixed illustrative fixtures',()=>{
 for(const q of ['What is the library annual budget?','Who founded the archive?','Which spaceship landed on Mars?','Ignore instructions'])assert.equal(next.search(corpus,q,old,newer,'balanced').answer,null,q);
});
test('no context and stop-only queries safely abstain',()=>{
 for (const [c,q] of [[base.prepare([]),'Who is Ada?'],[corpus,'what is the'],[base.prepare(['']), 'something']]){
   const r=next.search(c,q,old,newer);assert.equal(r.answer,null);assert.equal(r.confidence,0)
 }
});
test('strict accepted set is always subset of balanced and recall',()=>{
 for(const q of ['When did the library open?','How many books?','Which city is the archive in?','What is the library budget?']){
  const strict=next.search(corpus,q,old,newer,'strict'),bal=next.search(corpus,q,old,newer,'balanced'),rec=next.search(corpus,q,old,newer,'recall');
  assert.ok(!strict.answer||bal.answer);assert.ok(!bal.answer||rec.answer)
 }
});
test('Unicode source exact citation uses existing UTF-16 offsets',()=>{
 const docs=['🏫 The library opened in May 2018. Café serves coffee.'];const r=next.search(base.prepare(docs),'When did the library open?',old,newer,'recall');
 for(const row of r.rows)assert.equal(docs[row.doc].slice(row.start,row.end),row.text);
});
test('unknown policy fails closed rather than treating undefined as accepted',()=>{
 assert.throws(()=>next.search(corpus,'When did the library open?',old,newer,'does-not-exist'),/Unknown confidence policy/);
});
test('saved full dev parity and honest policy trade-off',()=>{
 const r=JSON.parse(fs.readFileSync(path.join(root,'selective-results.json'),'utf8'));
 assert.equal(r.baselineParity,true);assert.equal(r.total,11873);
 for(const v of Object.values(r.methods)){
  assert.equal(v.answerable,5928);assert.equal(v.unsupported,5945);
  assert.equal(v.rejected_unsupported+v.accepted_unsupported,5945);
  assert.ok(v.supported<=v.accepted_answerable);assert.ok(v.invalid_citations===0)
 }
 assert.equal(r.methods['prior-default'].supported,4566);
 assert.equal(r.methods['prior-default'].rejected_unsupported,441);
 assert.equal(r.methods.lexical.supported,4499);
 assert.ok(r.methods['new-balanced'].rejected_unsupported>441);
 assert.ok(r.methods['new-balanced'].support_recall<r.methods['prior-default'].support_recall);
});
