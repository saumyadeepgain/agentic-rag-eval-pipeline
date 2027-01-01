'use strict';
const fs=require('fs'),path=require('path'),base=require('../../../web/models/rag-engine');
const f=fs.readFileSync(path.join(__dirname,'../../../web/models/rag-weights.js'),'utf8');
const old=JSON.parse(f.slice(f.indexOf('=')+1).trim().slice(0,-1));
const {question,sources}=JSON.parse(fs.readFileSync(0,'utf8'));
const ret=base.search(base.prepare(sources),question,old);
console.log(JSON.stringify({indices:[...new Set([...ret.rows.map(r=>r.doc),...ret.documents])].slice(0,3)}));
