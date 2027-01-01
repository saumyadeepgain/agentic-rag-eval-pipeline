// Run with dev-v2.0.json and the original three *_10.json RAGBench subsets.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert')
const engine=require('../../../web/models/rag-engine.js'),run=require('./prepare.js')
const root=path.join(__dirname,'../../../web/models/')
const weights=JSON.parse(fs.readFileSync(root+'rag-weights.js','utf8').split('=')[1].trim().slice(0,-1))
assert(Math.abs(engine.predict(Array.from({length:22},(_,i)=>i/21),weights.layers)-weights.probe)<.00001)
let s={strictHit:0,strictAccept:0,strictFalse:0,answerable:0,unanswerable:0,lexical:0,neural:0,answered:0,abstain:0}
run(process.argv[2],'dev',(index,qa,hit)=>{
 const {rows,answer}=engine.search(index,qa.question,weights)
 if(rows.length&&rows[0].score>=weights.strict){if(qa.is_impossible)s.strictFalse++;else {s.strictAccept++;s.strictHit+=+!!hit(rows[0])}}
 if(qa.is_impossible){s.unanswerable++;s.abstain+=+!answer;return}
 s.answerable++;s.lexical+=+!!hit(rows.slice().sort((a,b)=>b.lexical-a.lexical)[0]);s.neural+=+!!hit(answer);s.answered+=+!!answer
})
const words=s=>s.toLowerCase().match(/[a-z0-9]+/g)||[]
function score(a,b){
 let x=words(a),y=words(b),n=x.length+y.length,k=0
 for(let token of x){let i=y.indexOf(token);if(i>=0){k++;y.splice(i,1)}}
 return 2*k/Math.max(1,n)
}
const all=['finance','legal','biomedical'].flatMap(d=>JSON.parse(fs.readFileSync(path.join(process.argv[3],d+'_10.json'))))
const docs=all.flatMap(d=>d.documents)
const index=engine.prepare(docs)
const tests=all.map((d,i)=>{
 const {rows,answer}=engine.search(index,d.question,weights)
 const lex=rows.slice().sort((a,b)=>b.lexical-a.lexical)[0]
 const calc=r=>({f1:score(r?.text||'',d.ground_truth),paired:!!r&&d.documents.includes(docs[r.doc]),answered:!!r})
 return {id:i,lex:calc(lex),neural:calc(answer)}
})
const result={squad:s,documents:docs.length}
for(const key of ['lex','neural'])result[key]=Object.fromEntries(['f1','paired','answered'].map(field=>[field,tests.reduce((t,r)=>t+Number(r[key][field]),0)/tests.length]))
console.log(result)
fs.writeFileSync(root+'rag-upgrade.json',JSON.stringify({...result,tests},null,2)+'\n')
