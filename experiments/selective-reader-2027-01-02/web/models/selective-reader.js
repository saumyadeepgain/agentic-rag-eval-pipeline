'use strict';
// Local confidence-fitted refinement of the existing sentence reranker.
// No external calls, no private text retained. "Supported" means a likely
// supporting sentence, not proven factual correctness. Browser and benchmark
// share these exact features and tree inference.
const SelectiveReader = (() => {
  const base = typeof module !== 'undefined' ? require('./rag-engine.js') : EvidenceReader;
  const tokens = s => (s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []);
  const stop = new Set('a an the as to of for from and or but with by it are am is be was were been that would should could can will at into in on which who whose what why when where how many much there did does do we i me my your you they these this those any about tell has have had give please'.split(' '));
  const stem = w => w.length>4 && !w.endsWith('ss') ? w.replace(/s$/, '') : w;
  const content = s => tokens(s).filter(x=>!stop.has(x)).map(stem);
  const fraction = (seq,set)=>seq.length ? seq.filter(x=>set.has(x)).length/seq.length : 0;
  function sigmoid(x){return 1/(1+Math.exp(-Math.max(-60,Math.min(60,x))));}
  function treeScore(features,model) {
    let x=model.bias;
    for(const tree of model.trees){
      let n=tree[0],i=0,steps=0;
      while(!n[0]){
        const v=features[n[1]];
        i=(Number.isFinite(v)?v<=n[2]:!!n[5])?n[3]:n[4];
        if(++steps>64)throw new Error('Invalid tree');
        n=tree[i];
      }
      x+=n[1];
    }
    return sigmoid(x);
  }
  function extraFeatures(r, index, question, allRows){
    const q=content(question),words=content(r.text),wset=new Set(words),qset=new Set(q);
    const dset=new Set(index.documents.entries[r.doc].words);
    const qRaw=tokens(question);
    const wordSet=new Set(tokens(r.text));
    const caps=(question.match(/\b[A-Z][\p{L}\p{N}'-]+/gu)||[]).slice(0,15).filter(t=>!stop.has(t.toLowerCase())).map(t=>stem(t.toLowerCase()));
    const nums=qRaw.filter(w=>/^\d/.test(w));
    const longer=q.filter(x=>x.length>=7);
    const qPairs=new Set(q.slice(1).map((w,i)=>q[i]+' '+w));
    const pairs=new Set(words.slice(1).map((w,i)=>words[i]+' '+w));
    const qTris=new Set(q.slice(2).map((w,i)=>q[i]+' '+q[i+1]+' '+w));
    const tris=new Set(words.slice(2).map((w,i)=>words[i]+' '+words[i+1]+' '+w));
    const prefix=q.slice(0,Math.min(q.length,3));
    const tail=q.slice(-Math.min(q.length,3));
    let questionType=0;
    for(const [i,p] of [/^when\b/i,/^where\b/i,/^(who|whose|whom)\b/i,/^how (many|much|long|old)\b/i,/^why\b/i,/^how\b/i,/^(what|which)\b/i].entries()) if(p.test(question)){questionType=i+1;break;}
    const unknown=words.filter(x=>!qset.has(x)), unknownN=unknown.length;
    const sameDocRows=allRows.filter(c=>c.doc===r.doc);
    const hasNeg=/\b(no|not|never|none|without|neither|except)\b/i;
    return [
      ...r.features, r.oldScore, Math.log1p(r.lexical),
      fraction(q,wset),fraction(q,dset),fraction(caps,wset),fraction(caps,dset),fraction(nums,wordSet),
      fraction(longer,wset),fraction(longer,dset),fraction(prefix,wset),fraction(tail,wset),
      fraction([...qPairs],pairs),fraction([...qTris],tris),
      Math.log1p(unknownN),unknownN/Math.max(1,words.length),Math.min(1,allRows.length/12),
      sameDocRows.length/Math.max(1,allRows.length), r.lexical/allRows[0].lexical,
      +hasNeg.test(question),+hasNeg.test(r.text),+(/\b(because|due to|since|therefore|as a result)\b/i.test(r.text)),
      +(/\b(in|at|near|within|located|from)\s+[A-Z][a-z]+/.test(r.text)),
      ...Array.from({length:7},(_,i)=>+(questionType===i+1)),
      Math.log1p(question.length)/7
    ];
  }
  function rankCandidates(corpus, question, old) {
    const result=base.candidates(corpus,question);
    for(const r of result.rows) r.oldScore=base.predict(r.features,old.layers);
    const primary=result.rows.map(r=>({...r,featuresV2:extraFeatures(r,corpus,question,result.rows)}));
    return {...result,rows:primary};
  }
  function ranked(result,model){
    return result.rows.map(r=>({...r,rankScore: model.rankerKind==='tree' ? treeScore(r.featuresV2,model.ranker) : r.oldScore}))
      .sort((a,b)=>b.rankScore-a.rankScore || b.lexical-a.lexical || a.doc-b.doc || a.start-b.start);
  }
  function gateFeatures(rows){
    const best=rows[0]; if(!best)return null;
    const second=rows[1]||best,lex=rows.slice().sort((a,b)=>b.lexical-a.lexical)[0];
    const old=rows.slice().sort((a,b)=>b.oldScore-a.oldScore)[0];
    const denom=rows.reduce((n,r)=>n+Math.exp(Math.min(50,r.oldScore)),1);
    const probs=rows.map(r=>r.rankScore);
    return [...best.featuresV2,best.rankScore,best.rankScore-second.rankScore,
      Math.exp(Math.min(50,best.oldScore))/denom, best.oldScore-second.oldScore,
      +(best.doc===lex.doc&&best.start===lex.start),+(best.doc===old.doc&&best.start===old.start),
      best.doc===second.doc?1:0,
      probs[0]-probs.reduce((a,b)=>a+b,0)/rows.length,
      best.lexical/lex.lexical,
      rows.filter(r=>r.doc===best.doc).length/rows.length];
  }
  function search(corpus,question,old,model,policy='balanced'){
    const ret=rankCandidates(corpus,question,old),rows=ranked(ret,model);
    if(!rows.length)return {...ret,rows,answer:null,confidence:0,reason:'no-candidate'};
    const features=gateFeatures(rows),confidence=treeScore(features,model.gate);
    const threshold=model.thresholds[policy];
    if(!Number.isFinite(threshold))throw new Error('Unknown confidence policy');
    return {...ret, rows, answer: confidence>=threshold ? rows[0]:null, confidence, reason: confidence>=threshold?'candidate-accepted':'below-calibrated-threshold'};
  }
  return {rankCandidates,ranked,gateFeatures,treeScore,search};
})();
if(typeof module !== 'undefined')module.exports=SelectiveReader;
