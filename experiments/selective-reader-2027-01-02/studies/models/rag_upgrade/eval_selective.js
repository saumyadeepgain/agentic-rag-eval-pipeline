'use strict';
// One fixed holdout evaluation on the complete official SQuAD v2 dev.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const run=require('./prepare'),base=require('../../../web/models/rag-engine'),v2=require('../../../web/models/selective-reader');
const root=path.join(__dirname,'../../../web/models');
const load=p=>{const t=fs.readFileSync(path.join(root,p),'utf8');return JSON.parse(t.slice(t.indexOf('=')+1).trim().slice(0,-1));};
const old=load('rag-weights.js'),model=load('selective-weights.js');
const methods=['lexical','prior-default','prior-strict','new-balanced','new-strict','new-recall','new-rank-only'];
const fresh=()=>({answerable:0,unsupported:0,supported:0,accepted_answerable:0,rejected_unsupported:0,accepted_unsupported:0,extract_exact_match:0,extract_token_f1_sum:0,citation_checks:0,invalid_citations:0});
const metrics=Object.fromEntries(methods.map(k=>[k,fresh()]));
const articles=new Map();
const normalize=s=>s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu,' ').replace(/\b(a|an|the)\b/g,' ').trim().split(/\s+/).filter(Boolean);
function f1(a,b){
 const x=normalize(a), y=normalize(b);
 if(!x.length||!y.length)return Number(!x.length&&!y.length);
 const c=new Map();for(const t of y)c.set(t,(c.get(t)||0)+1);
 let same=0;for(const t of x){if(c.get(t)>0){same++;c.set(t,c.get(t)-1)}}
 return 2*same/(x.length+y.length);
}
function add(stat,qa,row,hit){
 if(qa.is_impossible){
  stat.unsupported++; if(row)stat.accepted_unsupported++;else stat.rejected_unsupported++;
 }else{
  stat.answerable++;
  if(row){
   stat.accepted_answerable++;
   stat.supported+=+!!hit(row);
   stat.extract_exact_match+=+qa.answers.some(a=>normalize(a.text).join(' ')===normalize(row.text).join(' '));
   stat.extract_token_f1_sum+=Math.max(...qa.answers.map(a=>f1(row.text,a.text)));
  }
 }
 if(row){stat.citation_checks++;if(!Number.isInteger(row.doc)||!Number.isInteger(row.start)||!Number.isInteger(row.end)||row.end-row.start!==row.text.length||row.start<0||row.end<row.start)stat.invalid_citations++;}
}
let records=0,confidenceBins=Array.from({length:10},()=>({n:0,correct:0})),skippedCandidates=0;
run(process.argv[2],'dev',(index,qa,hit,article)=>{
 const top=v2.rankCandidates(index,qa.question,old);
 const legacy=top.rows.slice().sort((a,b)=>b.oldScore-a.oldScore || b.lexical-a.lexical);
 const l=legacy.slice().sort((a,b)=>b.lexical-a.lexical)[0], n=legacy[0],rank=v2.ranked(top,model); // previous evaluator used lexical sort after neural sort; ties retain neural order
 const conf=rank.length?v2.treeScore(v2.gateFeatures(rank),model.gate):0;
 if(rank.length){const ix=Math.min(9,Math.floor(conf*10));confidenceBins[ix].n++;confidenceBins[ix].correct+=+!!hit(rank[0]);}else skippedCandidates++;
 const answers={
  lexical:l,
  'prior-default':n&&n.oldScore>=old.threshold?n:null,
  'prior-strict':n&&n.oldScore>=old.strict?n:null,
  'new-balanced':rank[0]&&conf>=model.thresholds.balanced?rank[0]:null,
  'new-strict':rank[0]&&conf>=model.thresholds.strict?rank[0]:null,
  'new-recall':rank[0]&&conf>=model.thresholds.recall?rank[0]:null,
  'new-rank-only':rank[0]
 };
 if(!articles.has(article))articles.set(article,Object.fromEntries(methods.map(k=>[k,fresh()])));
 for(const k of methods){
  add(metrics[k],qa,answers[k],hit);add(articles.get(article)[k],qa,answers[k],hit);
 }
 records++;
});
function derived(m){
 return {...m,support_recall:m.supported/m.answerable,
  answerable_coverage:m.accepted_answerable/m.answerable,unsupported_rejection:m.rejected_unsupported/m.unsupported,
  unsupported_false_acceptance:m.accepted_unsupported/m.unsupported,
  accepted_precision:m.supported/Math.max(1,m.accepted_answerable+m.accepted_unsupported),
  answerable_sentence_token_f1:m.extract_token_f1_sum/m.answerable,
  answerable_sentence_exact_match:m.extract_exact_match/m.answerable,
  overall_selective_accuracy:(m.supported+m.rejected_unsupported)/(m.answerable+m.unsupported)};
}
const report=Object.fromEntries(methods.map(k=>[k,derived(metrics[k])]));
if(records!==11873)throw Error('Unexpected dev count '+records);
for(const k of methods){if(metrics[k].answerable!==5928||metrics[k].unsupported!==5945||metrics[k].invalid_citations!==0)throw Error('Bad dev accounting '+k);}
const historical=JSON.parse(fs.readFileSync(path.join(root,'rag-upgrade.json'),'utf8')).squad;
console.log('Parity before assert', {new:[report['prior-default'].supported,report['prior-strict'].supported,report['prior-default'].rejected_unsupported,report.lexical.supported,report['prior-strict'].accepted_unsupported],old:[historical.neural,historical.strictHit,historical.abstain,historical.lexical,historical.strictFalse]});
if(report['prior-default'].supported!==historical.neural||report['prior-strict'].supported!==historical.strictHit||report['prior-default'].rejected_unsupported!==historical.abstain||report.lexical.supported!==historical.lexical||report['prior-strict'].accepted_unsupported!==historical.strictFalse)throw Error('Baseline parity failure');
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}}
const rand=rng(20270102),grouped=[...articles.values()],deltas={};
function ci(a,b,field){
 const samples=[];
 for(let j=0;j<2000;j++){
  let s1=fresh(),s2=fresh();
  for(let i=0;i<grouped.length;i++){const g=grouped[Math.floor(rand()*grouped.length)];for(const key of Object.keys(s1)){s1[key]+=g[a][key];s2[key]+=g[b][key];}}
  samples.push(derived(s1)[field]-derived(s2)[field]);
 }
 samples.sort((x,y)=>x-y);
 return [samples[49],samples[1949]];
}
for(const [a,b] of [['new-balanced','prior-default'],['new-strict','prior-strict'],['new-recall','prior-default'],['new-rank-only','lexical']]){
 const out={};
 for(const field of ['support_recall','unsupported_rejection','accepted_precision','overall_selective_accuracy','answerable_sentence_token_f1']){
  out[field]={delta:report[a][field]-report[b][field],paired_article_bootstrap95:ci(a,b,field)};
 }
 deltas[a+' vs '+b]=out;
}
const result={version:2,evaluation:'SQuAD 2.0 official dev; unchanged 12 paragraph article batches and baseline candidate shortlist; no tuning on dev',
 source_sha256:'80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8',
 total:records,articles:articles.size,skippedCandidates,baselineParity:true,protocol:model.protocol,
 methods:report,confidenceBins,pairedComparisons:deltas,note:'Hit = selected exact sentence and source paragraph encloses any annotated gold span. This is evidence retrieval, not generative or exact-span QA. Sentence token F1 ignores refusals on answerable items (counted as zero) and is not comparable to previous RAGBench span reader. Unsupported acceptance = any returned sentence. Confidence score not truth probability. Bootstraps resample whole dev articles to preserve clustering.'};
fs.writeFileSync(process.argv[3],JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(Object.fromEntries(methods.map(k=>[k,{supported:metrics[k].supported,rejected:metrics[k].rejected_unsupported,precision:report[k].accepted_precision,selective:report[k].overall_selective_accuracy,f1:report[k].answerable_sentence_token_f1}])),null,2));
