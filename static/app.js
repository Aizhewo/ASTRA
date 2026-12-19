'use strict';
const $ = id => document.getElementById(id);
const messages = $('messages'), welcome = $('welcome'), input = $('question');
let conversationHistory = [], active = null;
const WAIT_LIMIT_MS = 150000;
const MAX_HISTORY_TURNS = 10, MAX_HISTORY_ANSWER = 1500, MAX_HISTORY_CHARS = 8000;
const stateNames = {answered:'已回答', refused:'超出领域', insufficient:'资料不足', error:'请求异常', invalid:'无效输入', clarify:'需要补充'};
const basisNames = {knowledge_base:'知识库回答',reasoning:'综合推理',mixed:'知识库＋模型补充',model:'模型知识',local:'功能介绍',extract:'知识库原文'};
function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}
// Limited Markdown, built only from text and allow-listed DOM elements.
// No innerHTML, arbitrary URLs, raw HTML or executable content.
function appendInline(parent, text) {
  const pattern = /\*\*([^*\n]+)\*\*|__([^_\n]+)__|`([^`\n]+)`/g;
  let pos = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > pos) parent.append(node('span','',text.slice(pos,match.index)));
    parent.append(node(match[3] !== undefined ? 'code' : 'strong','',match[1] ?? match[2] ?? match[3]));
    pos = match.index + match[0].length;
  }
  if (pos < text.length) parent.append(node('span','',text.slice(pos)));
}
function markdown(text) {
  const root = node('div','answer markdown');
  const lines = String(text || '').replace(/\r\n?/g,'\n').split('\n');
  let paragraph = [], list = null, fenced = null;
  function flush() {
    if (paragraph.length) {
      const el = node('p','');
      appendInline(el,paragraph.join('\n'));
      root.append(el); paragraph = [];
    }
  }
  for (const line of lines) {
    if (fenced !== null) {
      if (/^\s*```\s*$/.test(line)) { root.append(node('pre','',fenced.join('\n'))); fenced = null; }
      else fenced.push(line);
      continue;
    }
    if (/^\s*```[^`]*$/.test(line)) { flush(); list=null; fenced=[]; continue; }
    const heading = /^\s*#{1,6}\s+(.+)$/.exec(line);
    const item = /^\s*([-+*]|\d+[.)、])\s+(.+)$/.exec(line);
    if (heading) {
      flush(); list=null;
      const el=node('h3',''); appendInline(el,heading[1]); root.append(el);
    } else if (item) {
      flush();
      const tag = /^\d/.test(item[1]) ? 'ol' : 'ul';
      if (!list || list.tagName.toLowerCase() !== tag) { list=node(tag,'');root.append(list); }
      const li=node('li','');appendInline(li,item[2]);list.append(li);
    } else if (!line.trim()) {
      flush(); list=null;
    } else {
      list=null; paragraph.push(line);
    }
  }
  if (fenced !== null) root.append(node('pre','',fenced.join('\n')));
  flush();
  return root;
}
function scrollEnd(){ window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'}); }
function renderAnswer(data, target, question = '') {
  target.replaceChildren();
  const meta = node('div','meta','✦ ASTRA · 星知 ');
  if (data.status) {
    const kind = data.status === 'answered' ? data.basis : data.status;
    meta.append(node('span','tag '+(kind || data.status),basisNames[kind] || stateNames[data.status] || '响应'));
  }
  target.append(meta);
  const comparable = value => value.normalize('NFKC').trim().replace(/[?!。！？，、]+$/g,'');
  if (typeof data.query === 'string' && data.query && question && comparable(data.query) !== comparable(question)) {
    target.append(node('p','interpretation','理解为：'+data.query));
  }
  if (data.basis === 'extract') {
    target.append(node('p','muted','模型回答未通过校验，以下摘自本地知识库。'));
  }
  if (data.basis === 'model') target.append(node('p','unverified','以下为模型知识，未经本地知识库核验。'));
  target.append(markdown(data.answer || '未收到回答。'));
  if (data.basis === 'mixed' && data.supplement) {
    const supplement = node('section','supplement');
    supplement.append(node('h3','','模型知识补充 · 未经本地知识库核验'),markdown(data.supplement));
    target.append(supplement);
  }
  if (data.sources?.length) {
    const details = node('details','sources');
    details.append(node('summary','', '知识库引用 · '+data.sources.length+' 个片段'),node('p','muted',
      data.basis === 'extract' ? '本地摘录来源' : '模型选择的本地资料，引用与答案的事实对应仍需核验。'));
    for (const s of data.sources) {
      const item = node('div','source');
      if (typeof s.url === 'string' && s.url.startsWith('https://')) {
        const link = node('a','',s.title+' · '+s.section);
        link.href=s.url; link.target='_blank'; link.rel='noopener noreferrer'; item.append(link);
      } else item.append(node('strong','',s.title+' · '+s.section));
      item.append(node('p','',s.path),node('p','',s.excerpt)); details.append(item);
    }
    target.append(details);
  }
}
// Keep resolved subject chains, even when long answers exhaust the budget.
function clip(text, limit) {
  // Avoid leaving half an emoji at a UTF-16 history boundary.
  return text.slice(0,limit).replace(/[\uD800-\uDBFF]$/, '');
}
function trimHistory(turns) {
  const kept=[]; let remaining=MAX_HISTORY_CHARS;
  for (const turn of turns.slice(-MAX_HISTORY_TURNS).reverse()) {
    const cost=turn.question.length+(turn.query || '').length;
    if (cost>remaining) break;
    remaining-=cost; kept.push({...turn});
  }
  for (const turn of kept) {
    turn.answer=clip(turn.answer,remaining); remaining-=turn.answer.length;
  }
  return kept.reverse();
}
function release(job) {
  clearTimeout(job.timer);
  active = null;
  $('send').disabled = false;
  $('send').hidden = false;
  $('stop').hidden = true;
}
function stopWaiting(job, message) {
  if (!job || job !== active) return;
  release(job);
  job.controller.abort();
  if (message) {
    renderAnswer({answer:message},job.target);
    if (!input.value) input.value=job.question;
    scrollEnd();
  }
}
$('stop').addEventListener('click',()=>stopWaiting(active,'已停止等待，本轮未加入对话记忆。'));
async function send(question) {
  question = question.trim();
  if (!question || active) return;
  $('send').disabled = true; $('send').hidden = true; $('stop').hidden = false; input.value='';
  welcome.hidden=true; messages.append(node('article','message user',question));
  const target = node('article','message assistant');
  renderAnswer({answer:'正在判断问题领域并检索知识库…'},target); messages.append(target); scrollEnd();
  const job = {controller:new AbortController(), target, question};
  active = job;
  job.timer = setTimeout(()=>stopWaiting(job,'等待超时，本轮未加入对话记忆。请检查网络或稍后重试。'), WAIT_LIMIT_MS);
  let record = true;
  let turn = {question:clip(question,1000), status:'error', answer:'', basis:'unknown'};
  try {
    const response = await fetch('/api/chat',{method:'POST',signal:job.controller.signal,headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,history:conversationHistory})});
    record = response.ok !== false;
    const data = await response.json();
    if (job !== active) return;
    renderAnswer(data.answer ? data : {status:'error',answer:data.error || '请求失败。'},target,question);
    if (data.status==='answered' && typeof data.answer==='string') {
      const answer = data.answer + (data.supplement ? '\n模型知识补充（未经核验）：'+data.supplement : '');
      turn = {...turn,status:'answered',answer:clip(answer,MAX_HISTORY_ANSWER),basis:data.basis};
    } else if (['refused','insufficient','invalid','clarify'].includes(data.status)) {
      turn.status = data.status;
    }
    if (['answered','insufficient','error'].includes(turn.status) && typeof data.query==='string'
        && data.query.trim() && data.query.length<=1000 && data.query!==turn.question) turn.query=data.query;
  } catch {
    if (job === active) renderAnswer({status:'error',answer:'无法连接本地服务，请确认 Termux 中 ASTRA 正在运行。'},target);
  } finally {
    // Cancellation, reset and late replies must not mutate the next request.
    if (job === active) {
      if (record) conversationHistory.push(turn);
      conversationHistory = trimHistory(conversationHistory);
      release(job);
      scrollEnd();
    }
  }
}
$('composer').addEventListener('submit',e=>{e.preventDefault();send(input.value);});
document.querySelectorAll('[data-question]').forEach(btn=>btn.addEventListener('click',()=>send(btn.dataset.question)));
$('reset').addEventListener('click',()=>{stopWaiting(active);conversationHistory=[];messages.replaceChildren();welcome.hidden=false;input.value='';window.scrollTo(0,0);});
fetch('/api/status').then(r=>r.json()).then(s=>{$('status').textContent=s.documents+' 份文档 · '+s.chunks+' 个知识片段';})
.catch(()=>{$('status').textContent='知识库状态不可用';});
