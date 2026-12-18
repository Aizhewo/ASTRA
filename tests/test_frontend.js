// Optional development test: Node's built-in modules only; ASTRA itself needs no Node.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

class Element {
  constructor(tag) { this.tagName=tag.toUpperCase(); this.children=[]; this.textContent=''; this.listeners={}; }
  append(...children){this.children.push(...children);}
  replaceChildren(...children){this.children=children;}
  addEventListener(event,callback){this.listeners[event]=callback;}
}
const elements = new Map();
const doc = {
  getElementById(id){if(!elements.has(id))elements.set(id,new Element(id));return elements.get(id);},
  createElement(tag){return new Element(tag)}, querySelectorAll(){return []},body:{scrollHeight:0}
};
const calls=[];
let response = {status:'insufficient',answer:'资料不足',sources:[]};
let failNetwork = false;
const sandbox={document:doc,window:{scrollTo(){}},fetch:async(p,opts)=>{
  if(p==='/api/status')return {json:async()=>({documents:13,chunks:85})};
  calls.push(JSON.parse(opts.body));
  if(failNetwork)throw new Error('simulated outage');
  return {json:async()=>response};
},console};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(__dirname,'../static/app.js'),'utf8'),sandbox);
const current = ()=>doc.getElementById('messages').children.at(-1);
const flatten = x=>[x.textContent,...x.children.flatMap(flatten)].join(' ');
const tags = x=>[x.tagName,...x.children.flatMap(tags)];
const send = q=>vm.runInContext('send('+JSON.stringify(q)+')',sandbox);
(async()=>{
  await send('光为什么逃不出黑洞');
  response={status:'answered',basis:'mixed',answer:'### 说明\n**事件视界**\n- 光无法逃逸\n<img src=x onerror=alert(1)>',
    supplement:'**模型知识**',query:'为什么光逃不出黑洞的引力',
    sources:[{title:'黑洞',section:'定义',path:'黑洞.md',excerpt:'事件视界'}]};
  await send('为什么逃不出黑洞的引力');
  assert.equal(calls.at(-1).history[0].question,'光为什么逃不出黑洞');
  assert.equal(calls.at(-1).history[0].status,'insufficient');
  assert.equal(calls.at(-1).history[0].answer,'');
  assert.ok(tags(current()).includes('STRONG'));
  assert.ok(tags(current()).includes('UL'));
  assert.ok(tags(current()).includes('H3'));
  assert.ok(!tags(current()).includes('IMG'));
  assert.match(flatten(current()),/<img src=x onerror=alert/);
  assert.match(flatten(current()),/模型知识补充 · 未经本地知识库核验/);
  assert.match(flatten(current()),/知识库引用/);
  failNetwork=true;
  await send('地球为什么会有生命');
  failNetwork=false;
  response={status:'answered',basis:'local',answer:'我是 ASTRA · 星知',sources:[]};
  await send('你是谁');
  assert.equal(calls.at(-1).history.at(-1).status,'error');
  assert.equal(calls.at(-1).history[1].query,'为什么光逃不出黑洞的引力');
  assert.equal(calls.at(-1).history.at(-1).answer,'');
  assert.match(flatten(current()),/功能介绍/);
  await send('你有什么用');
  await send('你是什么');
  assert.equal(calls.at(-1).history.length,5);
  // Simulate a long conversation; retain the resolved questions under the
  // character budget even when earlier answers must be dropped.
  for(let i=0;i<12;i++){
    response={status:'answered',basis:'model',answer:'星'.repeat(1500),query:'地球的问题'+i};
    await send('问题'+i);
  }
  response={status:'clarify',answer:'请补充对象',sources:[]};
  await send('比木星大吗');
  const h=calls.at(-1).history;
  assert.equal(h.length,10);
  assert.equal(h[0].question,'问题2');
  assert.equal(h[0].query,'地球的问题2');
  assert.equal(h[0].answer,'');
  assert.equal(h.at(-1).query,'地球的问题11');
  assert.equal(h.at(-1).answer.length,1500);
  assert.ok(h.reduce((n,t)=>n+t.question.length+t.answer.length+(t.query||'').length,0)<=8000);
  assert.match(flatten(current()),/需要补充/);
  await send('它呢');
  assert.equal(calls.at(-1).history.at(-1).status,'clarify');
  assert.equal(calls.at(-1).history.at(-1).answer,'');
  doc.getElementById('reset').listeners.click();
  await send('地球');
  assert.equal(calls.at(-1).history.length,0);
  console.log('Frontend regression passed: resolved queries, 10-turn budget, clarification, failed turns, reset, safe Markdown and separate provenance.');
})().catch(e=>{console.error(e);process.exitCode=1;});
