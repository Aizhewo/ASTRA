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
let pending = false;
const delayed = [], timers = new Set();
const sandbox={AbortController,
  setTimeout(fn,ms){assert.equal(ms,150000); timers.add(fn); return fn;},
  clearTimeout(fn){timers.delete(fn);},
  document:doc,window:{scrollTo(){}},fetch:async(p,opts)=>{
  if(p==='/api/status')return {json:async()=>({documents:30,chunks:155})};
  calls.push(JSON.parse(opts.body));
  if(pending) return new Promise(resolve=>delayed.push({
    signal:opts.signal, finish:answer=>resolve({json:async()=>({status:'answered',basis:'model',answer})})
  }));
  if(failNetwork)throw new Error('simulated outage');
  return {ok:!response.error,json:async()=>response};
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
  assert.match(doc.getElementById('status').textContent,/30 份文档 · 155 个知识片段/);
  const click=id=>doc.getElementById(id).listeners.click();
  pending=true;
  const old=send('过期请求');
  const before=calls.length;
  await send('重复发送');
  assert.equal(calls.length,before);
  click('reset');
  assert.ok(delayed[0].signal.aborted);
  const fresh=send('新对话的问题');
  delayed[0].finish('不应出现的旧回复');
  await old;
  assert.equal(doc.getElementById('send').disabled,true);
  assert.doesNotMatch(flatten(doc.getElementById('messages')),/旧回复/);
  assert.equal(calls.at(-1).history.length,0);
  delayed[1].finish('仅保留此回答');
  await fresh;
  const stopped=send('取消的问题');
  click('stop');
  assert.ok(delayed[2].signal.aborted);
  assert.equal(doc.getElementById('question').value,'取消的问题');
  delayed[2].finish('取消后到达');
  await stopped;
  assert.match(flatten(current()),/已停止等待/);
  const timed=send('慢请求');
  assert.equal(timers.size,1);
  [...timers][0]();
  assert.equal(timers.size,0);
  assert.ok(delayed[3].signal.aborted);
  delayed[3].finish('迟到');
  await timed;
  assert.match(flatten(current()),/等待超时/);
  pending=false;
  await send('继续');
  assert.deepEqual(calls.at(-1).history.map(t=>t.answer),['仅保留此回答']);
  assert.equal(timers.size,0);
  response={status:'answered',basis:'model',answer:'星'.repeat(1499)+'🌙'};
  await send('边界');
  await send('下一轮');
  assert.equal(calls.at(-1).history.at(-1).answer,'星'.repeat(1499));
  response={status:'answered',basis:'extract',answer:'比邻星是一颗红矮星。',diagnostic:'JSON',
    sources:[{title:'比邻星',section:'比邻星',path:'比邻星.md',excerpt:'比邻星是一颗红矮星。'}]};
  await send('比邻星是什么');
  assert.match(flatten(current()),/知识库原文/);
  assert.match(flatten(current()),/模型回答未通过校验/);
  assert.doesNotMatch(flatten(current()),/模型选择的本地资料/);
  await send('它有行星吗');
  assert.equal(calls.at(-1).history.at(-1).basis,'extract');
  assert.equal(calls.at(-1).history.at(-1).answer,'比邻星是一颗红矮星。');
  for (const error of ['服务繁忙','请求格式错误']) {
    response={error};
    await send('被拒收');
    assert.match(flatten(current()),new RegExp(error));
    response={status:'answered',basis:'model',answer:'继续'};
    await send('继续');
    assert.ok(!calls.at(-1).history.some(t=>t.question==='被拒收'));
  }
  console.log('Frontend regression passed: history, rendering, cancellation, timeouts, reset and stale replies.');
})().catch(e=>{console.error(e);process.exitCode=1;});
