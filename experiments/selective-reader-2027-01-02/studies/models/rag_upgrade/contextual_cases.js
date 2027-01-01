'use strict';
// Build a fixed, stratified dev calibration/test sample from separate articles.
// Sample/partition determined only by article title, question ID, and label.
// Never ship the corpus or case-level source text in the release.
const fs=require('node:fs'),path=require('node:path'),{createHash}=require('node:crypto');
const base=require('../../../web/models/rag-engine');
const wf=fs.readFileSync(path.join(__dirname,'../../../web/models/rag-weights.js'),'utf8');
const old=JSON.parse(wf.slice(wf.indexOf('=')+1).trim().slice(0,-1));
const hash=s=>createHash('sha256').update(s).digest('hex');
const raw=fs.readFileSync(process.argv[2]);
if(hash(raw)!=='80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8')throw Error('Unexpected dev source');
const all=JSON.parse(raw).data;
const groups={calibration:{answerable:[],impossible:[]},test:{answerable:[],impossible:[]}};
all.forEach((a,ai)=>{
 const split=parseInt(hash('partition-20270102:'+a.title).slice(0,8),16)%3===0?'calibration':'test';
 a.paragraphs.forEach((p,pi)=>p.qas.forEach(qa=>{
  groups[split][qa.is_impossible?'impossible':'answerable'].push({ai,pi,qa,k:hash('question-20270102:'+qa.id)});
 }));
});
const out=[];
for(const [split,obj] of Object.entries(groups)){
 for(const [label,arr] of Object.entries(obj)){
  arr.sort((a,b)=>a.k.localeCompare(b.k));
  const n=split==='calibration'?60:100;
  if(arr.length<n)throw Error('Insufficient sampled questions');
  for(const {ai,pi,qa,k} of arr.slice(0,n)){
   const start=12*Math.floor(pi/12), ps=all[ai].paragraphs.slice(start,start+12), docs=ps.map(p=>p.context);
   const goldDoc=pi-start,idx=base.prepare(docs),ret=base.search(idx,qa.question,old);
   const neural=ret.rows[0],lex=ret.rows.slice().sort((a,b)=>b.lexical-a.lexical)[0];
   const top=[...new Set([...ret.rows.map(r=>r.doc),...ret.documents])].slice(0,3);
   const support=r=>!!r&&r.doc===goldDoc&&qa.answers.some(ans=>{
    const a=/[\uD800-\uDBFF]/.test(docs[goldDoc])?Array.from(docs[goldDoc]).slice(0,ans.answer_start).join('').length:ans.answer_start;
    return r.start<=a&&a+ans.text.length<=r.end;
   });
   const oldResult=r=>r?{doc:r.doc,text:r.text,support:support(r)}:null;
   out.push({split,article:ai,question:qa.question,impossible:qa.is_impossible,goldDoc,
    refs:qa.answers.map(a=>a.text),questionDigest:k,contexts:top.map(doc=>({doc,text:docs[doc]})),
    prior_default:oldResult(ret.answer),prior_strict:oldResult(neural&&neural.score>=old.strict?neural:null),lexical:oldResult(lex)});
  }
 }
}
fs.writeFileSync(process.argv[3],JSON.stringify(out));
console.log(JSON.stringify({counts:Object.fromEntries(Object.keys(groups).map(s=>[s,out.filter(r=>r.split===s).length])),
 calibrationArticles:[...new Set(out.filter(r=>r.split==='calibration').map(x=>x.article))].sort((a,b)=>a-b),
 testArticles:[...new Set(out.filter(r=>r.split==='test').map(x=>x.article))].sort((a,b)=>a-b)}));
