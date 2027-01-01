'use strict';
const fs=require('node:fs'),path=require('node:path');
const root=path.join(__dirname,'../../../web/models');
const r=JSON.parse(fs.readFileSync(path.join(root,'selective-results.json'),'utf8'));
const small={methods:r.methods};
let out='const selectiveStudy='+JSON.stringify(small)+';\n';
if(fs.existsSync(path.join(root,'contextual-results.json'))){
 const c=JSON.parse(fs.readFileSync(path.join(root,'contextual-results.json'),'utf8'));
 out+='const contextualStudy='+JSON.stringify({test:c.test,protocol:c.protocol})+';\n';
}
fs.writeFileSync(path.join(root,'selective-data.js'),out);
