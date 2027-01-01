'use strict';
const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),test=require('node:test');
const root=path.join(__dirname,'../web/models');
class El{
 constructor(tag='div'){this.tag=tag;this.children=[];this.value='';this._text='';this._html='';this.className=''}
 append(...a){this.children.push(...a)}
 replaceChildren(...a){this.children=a;this._text='';this._html=''}
 set textContent(v){this._text=String(v);this.children=[];this._html=''}
 get textContent(){return this._text+this.children.map(c=>typeof c==='object'?c.textContent:String(c)).join('')}
 set innerHTML(v){this._html=String(v)}
 get innerHTML(){return this._html}
}
test('browser script wiring in deterministic DOM stub; not a real-browser test',()=>{
 const html=fs.readFileSync(path.join(root,'rag.html'),'utf8');
 const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);assert.equal(ids.length,new Set(ids).size);
 assert.match(html,/aria-live="polite"/);assert.match(html,/aria-label="Question about the projects"/);assert.match(html,/aria-label="Source notes"/);
 const elements=Object.fromEntries(ids.map(id=>[id,new El()]));
 elements.q.value='How many speakers were tested?';elements.method.value='balanced';elements.domain.value='';
 const document={getElementById:id=>elements[id],createElement:tag=>new El(tag),querySelectorAll:()=>[]};
 const ctx=vm.createContext({document,console});
 for(const f of [...html.matchAll(/<script src="([^"]+)"/g)].map(m=>m[1]))vm.runInContext(fs.readFileSync(path.join(root,f),'utf8'),ctx,{filename:f});
 elements.sources.value='The library opened in May 2018. It has fifty books.\n\nThe archive is in Chennai.';
 elements.q.value='When did the library open?';elements.query.onsubmit({preventDefault(){}});
 assert.match(elements.answer.textContent,/May 2018/);assert.match(elements.citations.textContent,/SELECTED/);
 assert.match(elements.decisionDetail.textContent,/Gate score/);
 elements.q.value='Which spaceship landed on Mars?';elements.query.onsubmit({preventDefault(){}});
 assert.match(elements.outcome.textContent,/Abstained/);assert.doesNotMatch(elements.citations.textContent,/SELECTED/);
 for(const v of ['v2strict','recall','net','strict','lex']){
   elements.method.value=v;elements.q.value='When did the library open?';elements.method.onchange();
   assert.ok(elements.answer.textContent);assert.ok(elements.outcome.textContent);
 }
 elements.sources.value='<script>alert(1)</script> The library opened in May 2018.';
 elements.method.value='lex';elements.method.onchange();
 assert.ok(!elements.citations.children.some(c=>c.tag==='script'));
 assert.equal(elements.answer.innerHTML,'');
 elements.sources.value='a'.repeat(30001);elements.method.onchange();assert.match(elements.answer.textContent,/30,000/);
 assert.ok(elements.selectiveMetrics.innerHTML.includes('New balanced'));
});
