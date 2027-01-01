'use strict';
const $ = id => document.getElementById(id);
const pct = x => (100*x).toFixed(1)+'%';
const num = x => x.toFixed(3);
const avg = xs => xs.reduce((a,b)=>a+b,0)/xs.length;
const table = (heads, rows) => '<table><thead><tr>'+heads.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const figures = rows => '<div class="results">'+rows.map(([a,b])=>'<div><strong class="value">'+a+'</strong><span>'+b+'</span></div>').join('')+'</div>';
const matrix = rows => '<div class="matrix">'+rows.map(([n,t],i)=>'<div class="'+(i===0||i===3?'good':'')+'"><strong>'+n+'</strong>'+t+'</div>').join('')+'</div>';
function buttons(el,names,selected,action){
  el.replaceChildren(...names.map((name,i)=>{
    const b=document.createElement('button');b.textContent=name;b.setAttribute('aria-pressed',String(i===selected));
    b.onclick=()=>{Array.from(el.children).forEach((c,j)=>c.setAttribute('aria-pressed',String(j===i)));action(i);};
    return b;
  }));
}
const {metrics:m,cases}=data;
if(data.history){
  $('more').innerHTML='<details><summary>Training history · epoch '+data.epoch+' selected</summary><p class="fine">Selection used the lowest validation loss. Each row shows cross-entropy loss.</p>'+table(['Epoch','Train','Validation'],data.history.map(([e,t,v])=>[e===data.epoch?e+' ✓':e,num(t),num(v)]))+'</details>';
}
