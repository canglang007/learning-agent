const pendingRunStates=['queued','running','cancelling','interrupted'];
const runStateNames={queued:'等待执行',running:'正在处理',cancelling:'正在停止当前操作',interrupted:'本轮已中断',completed:'讲解已完成',budget_exhausted:'已在预算限制下交付',failed:'本轮未完成',cancelled:'本轮已停止'};
const toolNames={list_materials:'查看资料目录',search_materials:'搜索资料',material_outline:'查看资料导航',read_context:'补读前后文',read_passage:'读取文字',read_page:'读取PDF文字',inspect_page:'查看PDF图像',inspect_media:'查阅音视频片段',recall_learning_context:'核对历史原话',web_search:'联网搜索',deliver_explanation:'交付讲解'};
let runtimeBinding=0, runtimeSource=null, runtimeTimer=null, selectedRun=null, runtimeCursor=0;
let draftGap=false;
function paintDraft(){
  const draft=selectedRun?.draft,show=draft&&draft.status!=='committed'&&!['completed','budget_exhausted'].includes(selectedRun.state);
  $('runtime-draft').hidden=!show;
  $('runtime-draft-text').textContent=show?draft.text:'';
  $('runtime-draft-label').textContent=draft?.status==='revoked'?'未完成草稿 · 已撤销，不能作为答案或反馈对象':draft?.status==='validating'?'讲解草稿 · 正在校验并保存':'讲解草稿 · 正在生成，尚未提交';
}
function applyDraftEvent(event){
  if(!selectedRun)return;
  const p=event.payload||{},old=selectedRun.draft;
  if(old&&p.epoch<old.epoch)return;
  if(event.type==='answer.delta'){
    let draft=old;
    if(!draft||p.epoch>draft.epoch)draft={epoch:p.epoch,offset:0,text:'',status:'generating'};
    const size=Array.from(p.text).length;
    if(p.offset>draft.offset){draftGap=true;return;}
    if(p.offset===draft.offset){draft={...draft,text:draft.text+p.text,offset:draft.offset+size};selectedRun.draft=draft;}
    // Replayed events already included in a snapshot are harmless.
  }else if(old&&p.epoch===old.epoch){
    selectedRun.draft={...old,status:event.type==='draft.revoked'?'revoked':'validating'};
  }
  paintDraft();
}
const submissionKey=cid=>'learning-submit:'+cid;
function savedSubmission(cid){try{return JSON.parse(localStorage.getItem(submissionKey(cid))||'null');}catch{return null;}}
function stopRunSubscription(){if(runtimeSource)runtimeSource.close();runtimeSource=null;clearTimeout(runtimeTimer);runtimeTimer=null;}
function runEventLabel(event){
  const p=event.payload||{};
  if(event.type==='tool.started')return '正在'+(toolNames[p.name]||'执行资料工具');
  if(event.type==='tool.finished')return (toolNames[p.name]||'资料工具')+(p.error?'：未取得所需结果':'：已返回')+(p.page?' · 第'+p.page+'页':'');
  if(event.type==='model.started')return p.purpose==='summary'?'正在整理历史摘要':'正在理解问题并组织讲解';
  if(event.type==='model.finished')return p.purpose==='summary'?'摘要请求已返回':'模型已返回，正在处理结果';
  return {'run.accepted':'问题已保存','run.started':'开始处理','run.resumed':'已接续本轮执行','asset.restored':'已重新生成缺失图像','run.cancel_requested':'已收到停止请求','run.interrupted':'执行已中断，已有记录保留','run.completed':'本轮讲解已保存','run.failed':'本轮未完成','run.cancelled':'本轮已停止','context.reduced':'已按预算选择历史与图像','summary.finished':'历史整理已结束'}[event.type]||'任务状态已更新';
}
function appendRunEvents(events){
  for(const event of events){if(event.seq<=runtimeCursor)continue;runtimeCursor=event.seq;
    if(event.type==='answer.delta'||event.type.startsWith('draft.')){applyDraftEvent(event);continue;}
    const li=document.createElement('li');li.textContent=event.type==='stream.mode'?(event.payload.mode==='json_fallback'?'网关返回完整响应，正在校验':'已连接正文流'):runEventLabel(event);$('runtime-progress').append(li);}
  while($('runtime-progress').children.length>8)$('runtime-progress').firstChild.remove();
}
function paintRun(run){
  if(!selectedRun||selectedRun.id!==run.id||selectedRun.revision!==run.revision)$('runtime-retry-ack').checked=false;
  const prevState=selectedRun?.state;
  selectedRun=run;$('runtime-panel').hidden=false;
  const stepCount=$('runtime-progress').children.length;
  const label=runStateNames[run.state]||run.state;
  $('runtime-state').textContent=stepCount&&!pendingRunStates.includes(run.state)?`${label}（共 ${stepCount} 步）`:label;
  const details=$('runtime-details');
  if(details){
    if(pendingRunStates.includes(run.state)||run.state==='failed')details.open=true;
    else if(prevState!==run.state)details.open=false;
  }
  paintDraft();
  busy=pendingRunStates.includes(run.state);availability();
  $('runtime-cancel').hidden=!run.allowed_actions.includes('cancel');$('runtime-cancel').disabled=run.state==='cancelling';
  $('runtime-cancel').textContent=run.state==='interrupted'?'结束此轮，重新提问':run.state==='queued'?'取消排队':'停止本轮';
  const retry=run.state==='interrupted'&&run.allowed_actions.includes('retry_model'),resume=run.state==='interrupted'&&run.allowed_actions.includes('resume');
  $('runtime-resume').hidden=!retry&&!resume;$('runtime-resume').textContent=retry?'确认后重试模型请求':'继续本轮';
  $('runtime-retry-warning').hidden=!retry;$('runtime-resume').disabled=retry&&!$('runtime-retry-ack').checked;
  $('runtime-hint').textContent=run.state==='interrupted'?(retry?'先前主模型请求结果未知，当前不会自动重发；可以确认后重试，或结束此轮。':resume?'已保存执行位置，可继续本轮。':'上下文、资料版本或恢复预算不允许继续，请结束此轮后重新提问。'):run.state==='cancelling'?'正在结束已开始的操作；已发出的远端请求可能仍会计费。':busy?'刷新或关闭页面不会取消任务。':'';
}
async function refreshRuntime(binding,cid,runId){
  try{
    const events=await api(`/runs/${runId}/events?after=${runtimeCursor}`);
    const run=await api(`/runs/${runId}`);if(binding!==runtimeBinding||cid!==conversation)return;
    appendRunEvents(events);draftGap=false;const wasPending=selectedRun&&pendingRunStates.includes(selectedRun.state);paintRun(run);
    if(!pendingRunStates.includes(run.state)){
      stopRunSubscription();if(wasPending)await loadChat();return;
    }
    runtimeTimer=setTimeout(()=>refreshRuntime(binding,cid,runId),1500);
  }catch(error){if(binding!==runtimeBinding)return;$('runtime-hint').textContent='连接中断，正在重新查询任务；后台状态以服务端为准。';runtimeTimer=setTimeout(()=>refreshRuntime(binding,cid,runId),2000);}
}
function subscribeRun(binding,cid,run){
  if(!window.EventSource||run.state==='interrupted'){runtimeTimer=setTimeout(()=>refreshRuntime(binding,cid,run.id),1500);return;}
  const source=new EventSource(`/api/runs/${run.id}/events?after=${runtimeCursor}`);runtimeSource=source;
  source.addEventListener('progress',async message=>{
    if(binding!==runtimeBinding||cid!==conversation)return;
    try{
      const event=JSON.parse(message.data);appendRunEvents([event]);
      if(draftGap){stopRunSubscription();await refreshRuntime(binding,cid,run.id);return;}
      if(['run.completed','run.failed','run.cancelled','run.interrupted'].includes(event.type)){
        source.close();await refreshRuntime(binding,cid,run.id);
      }else if(event.type==='run.started')paintRun({...selectedRun,state:'running'});
      else if(event.type==='run.cancel_requested')paintRun({...selectedRun,state:'cancelling',allowed_actions:[]});
    }catch(error){notice(error.message,true);}
  });
  source.onerror=()=>{source.close();if(binding!==runtimeBinding)return;$('runtime-hint').textContent='进度连接中断，正在重新查询；任务继续运行。';runtimeTimer=setTimeout(()=>refreshRuntime(binding,cid,run.id),1000);};
}
async function bindRuntime(){
  const binding=++runtimeBinding,cid=conversation;stopRunSubscription();selectedRun=null;runtimeCursor=0;draftGap=false;paintDraft();$('runtime-progress').replaceChildren();
  $('runtime-panel').hidden=!cid;$('runtime-retry-submit').hidden=!savedSubmission(cid);if(!cid){busy=false;availability();return;}
  busy=true;availability();
  try{
    const runs=await api(`/conversations/${cid}/runs?limit=1`);if(binding!==runtimeBinding||cid!==conversation)return;
    if(!runs.length){busy=false;$('runtime-panel').hidden=!savedSubmission(cid);$('runtime-state').textContent=savedSubmission(cid)?'上次提交尚未确认，请重试确认。':'';$('runtime-cancel').hidden=true;availability();return;}
    const run=runs[0];paintRun(run);
    // The message GET can precede commit while this status GET observes completion.
    if(!pendingRunStates.includes(run.state)&&run.answer&&!$('answer-'+run.id)){await loadChat();return;}
    const events=await api(`/runs/${run.id}/events?after=${Math.max(0,run.last_event_seq-8)}`);if(binding!==runtimeBinding||cid!==conversation)return;
    runtimeCursor=Math.max(0,run.last_event_seq-8);appendRunEvents(events);
    if(pendingRunStates.includes(run.state))subscribeRun(binding,cid,run);
  }catch(error){if(binding!==runtimeBinding)return;$('runtime-state').textContent='无法确认当前任务，请稍后重试';$('runtime-hint').textContent=error.message;runtimeTimer=setTimeout(bindRuntime,2000);}
}
async function sendRuntimePayload(cid,payload){
  const response=await api(`/conversations/${cid}/runs`,jsonOptions('POST',payload));
  if(savedSubmission(cid)?.client_request_id===payload.client_request_id)localStorage.removeItem(submissionKey(cid));
  if(cid!==conversation)return;
  if($('question').value.trim()===payload.content)$('question').value='';clearFeedback();
  await loadChat();notice('问题已保存，可查看进度或停止本轮。');return response;
}
async function submitRuntimeQuestion(){
  if(busy||!conversation)return;const cid=conversation;
  const body={content:$('question').value.trim(),focus,feedback:feedbackDraft?{...feedbackDraft,focus_text:$('feedback-focus').value}:null,web_search:Boolean($('web-search-toggle')?.checked)};
  const old=savedSubmission(cid), identity=JSON.stringify(body);
  const payload=old&&JSON.stringify({content:old.content,focus:old.focus,feedback:old.feedback,web_search:Boolean(old.web_search)})===identity?old:{...body,client_request_id:crypto.randomUUID()};
  localStorage.setItem(submissionKey(cid),JSON.stringify(payload));busy=true;availability();notice('正在提交问题…');
  try{await sendRuntimePayload(cid,payload);}catch(error){if(cid!==conversation)return;notice(error.message+'；已保留问题，可重试确认上次提交。',true);await bindRuntime();}
}
$('runtime-cancel').onclick=guarded(async()=>{
  const cid=conversation,run=selectedRun;if(!run)return;const result=await api(`/runs/${run.id}/cancel`,{method:'POST'});
  if(cid!==conversation)return;paintRun(result);if(!pendingRunStates.includes(result.state))await loadChat();
});
$('runtime-retry-submit').onclick=guarded(async()=>{
  const cid=conversation,payload=savedSubmission(cid);if(!payload)return;
  await sendRuntimePayload(cid,payload);
});

$('runtime-retry-ack').onchange=()=>{if(selectedRun)paintRun(selectedRun);};
const recoveryActionKey=rid=>'learning-recovery:'+rid;
$('runtime-resume').onclick=guarded(async()=>{
  const cid=conversation,run=selectedRun;if(!run)return;
  const ack=run.allowed_actions.includes('retry_model');if(ack&&!$('runtime-retry-ack').checked)return;
  let action;try{action=JSON.parse(localStorage.getItem(recoveryActionKey(run.id))||'null');}catch{}
  if(!action||action.expected_revision!==run.revision)action={action_id:crypto.randomUUID(),expected_revision:run.revision,acknowledge_unknown_request:ack};
  localStorage.setItem(recoveryActionKey(run.id),JSON.stringify(action));$('runtime-resume').disabled=true;
  try{await api(`/runs/${run.id}/resume`,jsonOptions('POST',action));localStorage.removeItem(recoveryActionKey(run.id));}
  finally{if(cid===conversation){$('runtime-retry-ack').checked=false;await loadChat();}}
});
