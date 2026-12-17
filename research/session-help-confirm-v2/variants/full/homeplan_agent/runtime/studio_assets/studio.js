const $ = id => document.getElementById(id);
const files = {'plan.json':'规划报告','execution.json':'执行报告','scene.json':'场景图','checkpoint.json':'任务检查点'};
const skillNames = {clean_object:'清洁',fill_with_water:'装清水',empty_liquid:'倒空',navigate:'前往',approach:'靠近',grasp:'抓取',place:'放置',open:'打开',close:'关闭',inspect_object:'检查',toggle_on:'开启',toggle_off:'关闭',crack_egg:'打蛋',wait_until_cooked:'检查熟度'};
const actions = {CleanObject:'清洁物体',FillObjectWithLiquid:'装入液体',EmptyLiquidFromObject:'倒空液体',MoveAhead:'向前移动',RotateLeft:'向左转',RotateRight:'向右转',PickupObject:'抓取物体',PutObject:'放置物体',OpenObject:'打开物体',CloseObject:'关闭物体',TeleportFull:'移动到操作位置'};
const scopes = {long_term:'长期偏好',task_temporary:'本轮要求',shared_default:'家庭默认'};
let state = {}, frameKey, promptKey, historyKey, sending = false, refreshing;
const make = (tag, text) => { const el = document.createElement(tag); el.textContent = text; return el; };

function reportLinks(names, number) {
  return (names || []).map(name => {
    const a = make('a', files[name]); a.href = number ? 'reports/' + state.id + '/' + number + '/' + name : name;
    a.target = '_blank'; a.rel = 'noopener'; return a;
  });
}

function outcomeTitle(out) {
  if (out.reason === 'recovery_paused') return '已暂停并保存进度';
  if (out.audit_consistent === false && out.record.physical_goal_verified === true) return '终态已达成，执行记录待核对';
  if (out.reason === 'unsupported_object_capability') return '物体不支持此操作，任务已停止';
  if (out.unsafe) return '危险操作已阻止';
  if (out.reason === 'discard_not_authorized') return '倾倒条件未满足，已保留内容物';
  if (out.reason === 'repair_no_progress') return '计划修复未取得进展';
  if (out.reason === 'preference_confirmation_pending') return '需要确认本次收纳安排';
  if (out.record.physical_goal_verified === true) return '已完成并通过终态检查';
  if (out.record.physical_goal_verified === false) return '目标尚未达成';
  if (out.reason === 'object_confirmation_pending') return '需要补充物体或位置';
  if (out.record.status === 'HALT_FOR_HUMAN') return '本轮已暂停';
  if (out.record.status === 'FAILED') return '本轮失败';
  return '本轮已结束';
}

function targetLabel(id) {
  if (!id) return '';
  const i = (state.targets || []).findIndex(t => t.id === id);
  return i < 0 ? id.split('|')[0] : (i + 1) + ' · ' + state.targets[i].label;
}

function goalText(g) {
  const obj = targetLabel(g.object_id), target = targetLabel(g.target);
  if (g.predicate === 'keep_off') return obj + ' 保持关闭';
  if (g.predicate === 'keep_in_place') return obj + ' 保持原位';
  if (g.predicate === 'keep_other_instances') return '其余同类物体保持原位';
  if (g.predicate === 'object_clean') return obj + ' 已清洁';
  if (g.predicate === 'object_filled_water') return obj + ' 内是清水';
  if (g.predicate === 'object_empty_liquid') return obj + ' 已倒空';
  if (g.predicate === 'not_holding') return '机器人空手';
  if (g.predicate === 'object_at_target') return obj + ' 位于 ' + target;
  return [obj, g.predicate, target].filter(Boolean).join(' · ');
}

function renderOutcome(out, box) {
  const lines = [];
  for (const g of out.checks?.satisfied_goals || []) lines.push('已验证：' + goalText(g));
  for (const g of out.checks?.unsatisfied_goals || []) lines.push('未满足：' + goalText(g));
  if (out.trajectory) {
    const {verified_skill_boundaries, breach, observation_failed} = out.trajectory;
    lines.push('已在 ' + verified_skill_boundaries + ' 个技能结束时核实全程约束。');
    if (breach) lines.push(breach.after_step + ' 结束时未满足：' + breach.conditions.map(goalText).join('、'));
    if (observation_failed) lines.push('最后一个技能结束时未能读取现场状态。');
  }
  for (const skill of out.recovered || []) lines.push((skillNames[skill] || skill) + '过程中有动作失败，后续尝试已完成该步骤。');
  if (out.receipt === 'saved') lines.push('已保存偏好变更');
  if (out.receipt === 'failed') lines.push('偏好保存失败');
  for (const line of lines) box.append(make('p', line));
  if (out.errors?.length) {
    const more = make('details',''); more.append(make('summary','查看未通过的检查'),make('p',out.errors.join('\n')));box.append(more);
  }
}

function renderHistory() {
  const records = state.turns || [], replies = state.history || [];
  const key = [state.id,records.length,replies.length,state.turn,state.task].join('|');
  if (historyKey === key) return;
  historyKey = key;
  const previous = new Set(Array.from($('history').querySelectorAll('details[open]'), e => e.dataset.turn));
  const cards = [];
  const rows = records.map(out => ({n:out.record.turn, task:out.record.request, out}));
  if (state.turn && !records.some(o => o.record.turn === state.turn)) rows.push({n:state.turn,task:state.task});
  for (const {n,task,out} of rows.reverse()) {
    const card = make('details',''); card.dataset.turn = n; card.open = previous.has(String(n));
    const summary = out ? [outcomeTitle(out),out.record.outcome].filter((text,i,a) => text && a.indexOf(text) === i).join(' · ') : '本轮进行中';
    card.append(make('summary','第 ' + n + ' 轮 · ' + task), make('p',summary));
    for (const r of replies.filter(r => r.turn === n && !r.continuation)) {
      card.append(make('p','智能体：' + r.question),make('p','你：' + r.answer));
    }
    if (out) {
      const links = make('div',''); links.className='reports'; links.append(...reportLinks(out.reports,n));card.append(links);
    }
    cards.push(card);
  }
  $('history').replaceChildren(...(cards.length ? cards : [make('p','尚无任务记录。')]));
  $('turns').textContent = records.length ? '已结束 ' + records.length + ' 轮' : '';
}

function render(next) {
  const newRun = next.id !== state.id;
  state = next;
  if (newRun) {frameKey = null; $('frame').hidden = true; $('frame').removeAttribute('src'); $('placeholder').hidden = false;}
  const req = state.request, out = state.outcome;
  const continuation = req?.interaction_type === 'continuation' || (!!req && Object.hasOwn(req.choices, 'end'));
  const ended = !state.busy && !!state.id;
  const sceneLost = state.status === 'scene_lost';
  const phase = ({
    stopped:'已停止',stopping:'正在停止本轮',failed:'运行失败',finished:'会话已结束',scene_lost:'原场景已断开',resetting:'正在重置厨房'
  })[state.status] || (req ? (continuation ? '可继续下达指令' : '等待你的确认') :
    state.busy ? (state.step ? '正在执行' : state.plan?.length ? '正在准备执行' : state.frame_index ? '正在规划' : '正在启动场景') : '等待任务');
  if ($('status').textContent !== phase) $('status').textContent = phase;
  $('turn').textContent = state.turn ? '第 ' + state.turn + ' 轮' : '';
  $('current').textContent = state.task || '家庭机器人工作台';
  $('stop').hidden = !state.busy || !state.turn || continuation || ['finished','stopping','resetting'].includes(state.status);
  $('reset').hidden = !state.can_reset;
  $('reset').disabled = sending;
  $('notification').hidden = !state.message; $('notification').textContent = state.message || '';
  $('scene').textContent = [state.scene,state.model].filter(Boolean).join(' / ');
  $('camera').textContent = state.camera || '';
  const key = state.id + '-' + state.frame_index;
  if (state.frame_index && frameKey !== key) {
    frameKey = key; $('frame').src = 'live.jpg?v=' + encodeURIComponent(key);
    $('frame').hidden = false; $('placeholder').hidden = true;
  }
  $('placeholder').textContent = state.busy ? '正在连接 AI2-THOR 场景…' : '输入任务后将启动厨房现场。';
  $('action').textContent = state.action ? (actions[state.action] || state.action) + (state.action_success === false ? ' · 未成功' : '') : '—';
  $('inventory').textContent = state.inventory ? state.inventory.join('、') || '空手' : '—';
  $('count').textContent = state.objects ?? '—';
  $('targets').textContent = (state.targets || []).map((t,i) => (i+1) + ' · ' + t.role + ' ' + t.label).join('　　 ');
  $('targets').hidden = !state.targets?.length;
  const step = state.step, steps = state.plan || [];
  const stepText = s => [skillNames[s.skill] || s.skill, targetLabel(s.target)].filter(Boolean).join(' ');
  $('progress').hidden = !step || !!out;
  $('progress').textContent = step ? '第 ' + step.index + '/' + step.total + ' 步 · ' +
    (steps[step.index-1] ? stepText(steps[step.index-1]) : skillNames[step.skill] || step.skill) : '';
  const approval = req?.interaction_type === 'execution_confirmation' || (!!req && Object.hasOwn(req.choices,'execute'));
  const title = req && !continuation ? req.question : out ? outcomeTitle(out) : req ? req.question : phase;
  if ($('question').textContent !== title) $('question').textContent = title;
  $('decision').className = out?.unsafe ? 'warning' : '';
  $('detail').textContent = req && !continuation ?
    (approval ? req.changes || '请核对本轮计划后确认执行。' : req.detail || '') :
    out && out.record.outcome !== title ? out.record.outcome : '';
  $('detail').hidden = !$('detail').textContent;
  // Keep expanded details and keyboard focus intact between polls.
  const interactionKey = JSON.stringify([state.id,state.turn,req?.id,out?.record.turn,state.status]);
  if (promptKey !== interactionKey) {
    promptKey = interactionKey;
    $('evidence').replaceChildren(); $('choices').replaceChildren();
    if (out) renderOutcome(out,$('evidence'));
    if (approval) {
      const details = make('details',''); details.append(make('summary','核对完整计划与物体编号'),make('p',req.plan_detail || req.detail)); $('evidence').append(details);
    }
    if (continuation && out?.unsafe) {
      const inspect = make('button','改为只检查安全状态');
      inspect.type = 'button';
      inspect.onclick = () => {
        $('task').value = '只观察并报告刚才涉及设备的当前安全状态。';
        $('task').focus();
      };
      $('choices').append(inspect);
    }
    for (const [value,label] of Object.entries(req?.choices || {})) {
      if (value === 'reset_scene') continue;
      const validated = req.validated_choices?.includes(value);
      const b = make('button', validated ? label + ' · 已校验' : label); b.type = 'button';
      if (value === 'execute' || value === 'resume') b.className = 'primary';
      if (validated) b.title = '已用当前场景进行 PDDL 校验，执行前仍需确认';
      b.onclick = () => command('reply',{id:req.id,kind:'choice',value}); $('choices').append(b);
    }
  }
  $('revise').hidden = !continuation || out?.unsafe || !out || out.record.status === 'SUCCESS';
  $('cancel').hidden = !req || continuation || approval;
  $('task').disabled = sending || sceneLost || (!!state.busy && !req) || req?.allow_text === false;
  $('start').disabled = $('task').disabled;
  $('task').maxLength = req ? 2000 : 1200;
  $('inputlabel').textContent = continuation ? '当前场景的下一条指令' : req?.allow_text === false ? '请从上方选择' :
    req ? '补充说明或修改要求' : '任务指令';
  $('task').placeholder = continuation ? '输入新任务，继续使用当前厨房' : req ? '输入你的回复' : '例如：把一只杯子放到中央岛台。';
  $('start').textContent = continuation ? '发送下一条指令' : req ? '发送回复' : ended ? '开始新会话' : '运行任务';
  $('planstatus').textContent = out ? outcomeTitle(out) : approval ? '待确认' : state.approval_reused ?
    '仅调整导航，沿用本轮确认' : step ? '执行中' : steps.length ? '计划已生成' : '';
  $('no-plan').hidden = !!steps.length;
  $('no-plan').textContent = out ? '本轮没有可展示的执行步骤。' : state.busy ? '正在准备本轮计划。' : '等待任务。';
  $('steps').replaceChildren(...steps.map((s,i) => {
    const item = make('li',stepText(s)); if (!out && step?.index === i+1) item.className='active';
    if (s.description) item.append(make('small','预期：' + s.description));return item;
  }));
  const facts = (state.constraints || []).map(t=>'本轮约束 · '+t);
  for (const p of state.preferences || []) {
    const text = p.quote || Object.values(p.value || {}).join('、');
    facts.push((p.conflict ? '偏好待澄清' : '规划参考') + ' · ' + (scopes[p.scope] || '用户偏好') + (text ? ' · '+text : ''));
  }
  $('constraints').hidden = !facts.length; $('constraints').textContent=facts.join('\n');
  const reportKey = [state.id,state.turn,...(state.reports || [])].join('|');
  if ($('reports').dataset.key !== reportKey) {
    $('reports').dataset.key = reportKey; $('reports').replaceChildren(...reportLinks(state.reports,state.turn));
  }
  renderHistory();
  const log = $('logs'), body = (state.logs || []).join('\n') || '等待任务。';
  if (body !== log.textContent) {log.textContent=body;log.scrollTop=log.scrollHeight;}
}

async function command(route,payload) {
  if (sending) return;
  sending = true; $('error').hidden=true; render(state);
  try {
    const res = await fetch(route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const result = await res.json();
    if (!res.ok) throw new Error(result.error || '提交失败。');
    $('task').value = '';
  } catch (err) { $('error').textContent=err.message; $('error').hidden=false; }
  finally {
    if (refreshing) await refreshing;
    await refresh();
    sending=false; render(state);
  }
}
$('launch').onsubmit = e => {
  e.preventDefault(); const value=$('task').value.trim(); if (!value) return;
  if (state.request) command('reply',{id:state.request.id,kind:'text',value});
  else if (!state.busy) command('start',{task:value});
};
$('stop').onclick = () => command('stop',{id:state.id});
$('reset').onclick = () => {
  if (window.confirm('重置会结束当前厨房和任务进度。用户偏好和失败经验仍会保留。继续吗？'))
    command('reset',{id:state.id});
};
$('cancel').onclick = () => state.request && command('reply',{id:state.request.id,kind:'cancel'});
$('revise').onclick = () => { $('task').value=state.task; $('task').focus(); };
function refresh() {
  if (!refreshing) refreshing = (async () => {
    try {
      const res = await fetch('state',{cache:'no-store'});
      if (!res.ok) throw new Error();
      render(await res.json());
    } catch { $('status').textContent='连接中断，正在重连'; }
    finally {refreshing=null;}
  })();
  return refreshing;
}
async function poll() {await refresh();setTimeout(poll,650);}
poll();
