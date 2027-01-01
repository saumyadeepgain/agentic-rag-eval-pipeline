'use strict';
const fs=require('node:fs'),{createHash}=require('node:crypto');
const reader=require('../../../web/models/rag-engine'),v2=require('../../../web/models/selective-reader');
const old=JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../../../web/models/rag-weights.js'),'utf8').split('=')[1].trim().slice(0,-1));
const split=process.argv[2],path=process.argv[3],out=process.argv[4];
const expected={train:'68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002',dev:'80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8'};
const raw=fs.readFileSync(path);
if(createHash('sha256').update(raw).digest('hex')!==expected[split])throw Error('Checksum mismatch');
const data=JSON.parse(raw.toString()).data, fd=fs.openSync(out,'w');
let total=0, eligible=0, articles=0;
for(let a=0;a<data.length;a++){
 if(split==='train'&&a%10!==0)continue; // never use original reranker fitting articles
 articles++;
 for(let start=0;start<data[a].paragraphs.length;start+=12){
  const ps=data[a].paragraphs.slice(start,start+12), idx=reader.prepare(ps.map(p=>p.context));
  for(const [doc,p] of ps.entries())for(const qa of p.qas){
   const offsetConvert=o=>/[\uD800-\uDBFF]/.test(p.context)?Array.from(p.context).slice(0,o).join('').length:o;
   const spans=qa.answers.map(x=>{
    const n=offsetConvert(x.answer_start);
    if(!p.context.startsWith(x.text,n))throw Error('Bad SQuAD offset '+qa.id);
    return [n,n+x.text.length];
   });
   const result=v2.rankCandidates(idx,qa.question,old);
   const rows=result.rows.map(r=>({doc:r.doc,start:r.start,end:r.end,lexical:r.lexical,oldScore:r.oldScore,featuresV2:r.featuresV2,
      hit:r.doc===doc&&spans.some(([x,y])=>r.start<=x&&y<=r.end)}));
   if(rows.some(r=>r.hit))eligible++;
   if(rows.some(r=>!r.featuresV2.every(Number.isFinite)))throw Error('Bad feature');
   fs.writeSync(fd,JSON.stringify({a,impossible:qa.is_impossible,rows})+'\n');
   total++;
  }
 }
}
fs.closeSync(fd);
console.log(JSON.stringify({split,articles,total,answerableWithGoldInCandidates:eligible}));
