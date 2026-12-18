'use strict';
const $ = id => document.getElementById(id);
const messages = $('messages'), welcome = $('welcome'), input = $('question');
let previous = '', busy = false;
const stateNames = {answered:'知识库回答', refused:'超出领域', insufficient:'资料不足', error:'请求异常', invalid:'无效输入'};
function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}
function scrollEnd(){ window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'}); }
function renderAnswer(data, target) {
  target.replaceChildren();
  const meta = node('div','meta','✦ ASTRA · 星知 ');
  if (data.status) meta.append(node('span','tag '+data.status,stateNames[data.status] || '响应'));
  target.append(meta,node('div','answer',data.answer || '未收到回答。'));
  if (data.sources?.length) {
    const details = node('details','sources');
    details.append(node('summary','', '知识库引用 · '+data.sources.length+' 个片段'));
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
async function send(question) {
  question = question.trim();
  if (!question || busy) return;
  busy = true; $('send').disabled = true; $('reset').disabled = true; input.value='';
  welcome.hidden=true; messages.append(node('article','message user',question));
  const target = node('article','message assistant');
  renderAnswer({answer:'正在判断问题领域并检索知识库…'},target); messages.append(target); scrollEnd();
  try {
    const response = await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,previous})});
    const data = await response.json();
    renderAnswer(data.answer ? data : {status:'error',answer:data.error || '请求失败。'},target);
    if (data.status==='answered') previous=question;
  } catch { renderAnswer({status:'error',answer:'无法连接本地服务，请确认 Termux 中 ASTRA 正在运行。'},target); }
  finally { busy=false; $('send').disabled=false; $('reset').disabled=false; scrollEnd(); }
}
$('composer').addEventListener('submit',e=>{e.preventDefault();send(input.value);});
document.querySelectorAll('[data-question]').forEach(btn=>btn.addEventListener('click',()=>send(btn.dataset.question)));
$('reset').addEventListener('click',()=>{if(busy)return;previous='';messages.replaceChildren();welcome.hidden=false;input.value='';window.scrollTo(0,0);});
fetch('/api/status').then(r=>r.json()).then(s=>{$('status').textContent=s.documents+' 份文档 · '+s.chunks+' 个知识片段';})
.catch(()=>{$('status').textContent='知识库状态不可用';});
