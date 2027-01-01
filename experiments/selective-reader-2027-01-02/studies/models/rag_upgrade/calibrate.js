// Use only held-out training articles for the stricter operating point.
const fs=require('node:fs'),path=require('node:path'),engine=require('../../../web/models/rag-engine')
const dest=path.join(__dirname,'../../../web/models/rag-weights.js')
const model=JSON.parse(fs.readFileSync(dest,'utf8').split('=')[1].trim().slice(0,-1))
const data=fs.readFileSync(process.argv[2]),n=data.length/(268*4),scores=[]
for(let i=0;i<n;i++){
 const f=new Float32Array(data.buffer,data.byteOffset+i*1072,268)
 if(f[0]%10!==0||!f[1])continue
 let top=-Infinity
 for(let j=0;j<f[2];j++)top=Math.max(top,engine.predict(f.subarray(4+22*j,26+22*j),model.layers))
 scores.push(top)
}
scores.sort((a,b)=>b-a)
model.strict=scores[Math.floor(scores.length*.1)]+1e-7
model.negativeCount=scores.length
console.log(model.strict,scores.length)
fs.writeFileSync(dest,'const ragWeights='+JSON.stringify(model)+';\n')
