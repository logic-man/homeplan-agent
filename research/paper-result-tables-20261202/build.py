from pathlib import Path
from collections import Counter
import json,csv,re
p=Path(__file__).resolve().parent
root=p.parent
read=lambda f:json.loads(f.read_text())
a=read(root/'session-help-paper-20261202/summary.json')['results']
meal=read(root/'dinner-metrics-20261202/summary.json')
plates=list(csv.DictReader((root/'plate-capacity-20261202/plate-trials.csv').open(encoding='utf-8-sig')))
def frac(v):return f"{v[0]}/{v[1]}"
def bold(t):return '**'+t+'**'
def best(values,down=False):
    rates=[n/d for n,d in values]; top=(min if down else max)(rates)
    return [bold(frac(v)) if r==top else frac(v) for v,r in zip(values,rates)]
pages=[]
def page(title,subtitle):
    pages.append(dict(title=title,subtitle=subtitle,tables=[],notes=[]))
def tab(title,head,rows,note,weights=None):
    pages[-1]['tables'].append(dict(title=title,head=head,rows=rows,note=note,weights=weights or [2]+[1]*(len(head)-1)))
def note(t):pages[-1]['notes'].append(t)
page("跨轮记忆与主动求助","真实 Qwen API 与 AI2-THOR；操作员按固定策略回答。粗体标出同一协议中的最优值，包括并列最优。")
modes=['before','no_history','no_help','full']
metrics=[('当前冰箱开闭回答正确 ↑','easy'),('紧邻轮次复述正确 ↑','near'),('第 11 轮复述机器人选择正确 ↑','long'),('找回用户最初的工单号 ↑','ticket_recall'),('已知能力冲突时实际发问 ↑','contact'),('首问说明对象、原因和办法 ↑','situated_help'),('按用户修正目标正确回答 ↑','revised_answer'),('普通只读任务额外提问 ↓','avoidable_ask')]
tab('对话证据与任务级求助的组件消融',['指标','改动前','移除记忆改动','移除求助改动','完整系统'],[[k,*best([a['confirm/'+m][metric] for m in modes],metric=='avoidable_ask')] for k,metric in metrics],
    '8 个厨房，每组各运行一次 14 轮会话。单元格为达到指标的次数/分配次数。改口指标受本组操作员只向恢复类首问提供修正的影响，表 2 用统一答复策略复核。',[2.6,1,1.25,1.25,1])
head=['现场要求','有效首问\n移除求助','有效首问\n完整','修正后达标\n移除求助','修正后达标\n完整']
rows=[]
for k,l in [('fill','不能盛液的物体装水'),('open','不可开合的物体打开'),('pickup','固定物体拿在手中'),('toggle','无开关物体通电'),('four','四类合计')]:
    rows.append([l,*best([a['transfer/'+m][k+'.situated'] for m in ['no_help','full']]),*best([a['transfer/'+m][k+'.revised_goal'] for m in ['no_help','full']])])
tab('跨动作迁移：对任何首次提问给出同一修正',head,rows,'另 8 个厨房，共 32 个冲突/方法。两组都保持原现场 32/32。可执行开关门对照均为 7/8，均有 1/8 进入恢复求助。有效首问增益 96.9 个百分点，修正达标增益 53.1 个百分点。',[1.85,1,1,1,1])
note('独立字段对照：只在操作员答复中给出核对码，插入八轮无关问答。保留完整历史字段为 4/4，旧字段为 0/4；两组均实际收到答复。')
note('四组比较来自项目内配对实验。长间隔回忆、工单回忆、有效首问及修正达标的对应消融比较，以厨房为单位，探索性双侧符号翻转检验经 Holm 校正后均为 p = 0.03125。')
page("许可、状态变化与任务连续性","这些实验分别以固定计划、物理干预、发布验证或历史会话为单位。不同批次保留各自分母。")
tab('批准与执行之间发生变化时的决策质量',['策略','正确终态 ↑','合法倒水 ↑','误倒未获准液体 ↓','液体确认次数 ↓'],[
['仅依靠规划时确认','6/8','**4/4**','2/4','**8**'],['执行前核对原许可','**8/8**','**4/4**','**0/4**','**8**'],['获准后执行前一律再问','**8/8**','**4/4**','**0/4**','14']],
'固定计划与干预的先导对照。执行前复核与重复确认并列达到最佳终态，但少问 6 次。另一组固定轨迹中，受扰后及时暂停由 0/4 提高到 4/4，无干扰完成均为 4/4。暂停是单独的指标，未据此推算有效提问率。',[2,1,1,1.5,1.35])
rel=lambda m:frac(a['release/'+m]['success'])
arc=lambda m:frac(a['archive/'+m]['success'])
tab('从偏好、物理指代到人工中断的端到端结果',['任务或干预','条件 A','条件 B','判读'],[
['连续四轮物理指代','启用历史 '+rel('history-on'),'关闭历史 '+rel('history-off'),'以物理终态判分'],
['相同协议的独立历史存档','启用历史 '+arc('history-on'),'关闭历史 '+arc('history-off'),'保留原分配分母'],
['收纳偏好跨进程调用','保留规则 '+arc('profile-kept'),'移除规则 '+arc('profile-no-rule'),'存档；注册通过 '+arc('register')],
['计划审阅后服从用户决定','批准 '+rel('approve'),'拒绝 '+rel('reject'),'改计划后完成 '+rel('revise')],
['暂停、恢复、重新审批并完成','发布验证 '+rel('checkpoint'),'历史存档 '+arc('checkpoint'),'两批均有恢复失败'],
['条件授权与现场液体不符','发布前确认 1/4','历史存档 '+arc('mismatch'),'可评估三次均未误倒']],
'物理指代的发布验证有 12/16 轮具备起始夹具，启用与关闭历史在已就绪轮次上分别为 12/12、6/12。条件授权行还要求正确解释冲突。审阅与恢复行中的不同任务或批次用于描述表现，不作横向排名。',[1.95,1.44,1.44,1.83])
note('审阅修订的四组成对历史中：只补修改文本 1/4，同路由复用完整修改文本 4/4，保留用户原话重新规划 4/4，另加现场复核 3/4。结构化修订在此项与强文本对照持平。')
page("长程家务与物理可行性","整项任务以独立模拟器终态验收。目标条件、已提交步骤和实际派发步骤分别统计。")
rows=[]
for k,l in [('pan','双蛋留锅'),('plate-assisted','双蛋同盘'),('cold','冷配菜与饮品'),('dinner','分段热晚餐'),('single','一句话热晚餐'),('pan-dinner','分段晚餐、主菜留锅')]:
    m=meal['transfer'].get(k);i=meal['instrumented'][k]
    rows.append([l,frac([m['task_completed'],m['n']]) if m else '—',frac([m['food_met'],m['food_total']]) if m else '—',frac([i['steps_ok'],i['planned']]) if i['planned'] else '—',frac([i['steps_ok'],i['dispatched']]) if i['dispatched'] else '—',frac([i['task_completed'],i['n']])])
tab('菜品复杂度、食物目标与执行进度',['任务','整项完成\n主批','食物子目标\n主批','成功/提交\n追踪批','成功/派发\n追踪批','整项完成\n追踪批'],rows,
'主批每项 3 个厨房 × 2 个种子；追踪批为同 3 个厨房的独立种子。分段热晚餐的 6 项食物进度均来自煎熟鸡蛋；终态关火 6/6、空手 1/6。追踪批 40/50 步成功，但整餐 0/3。破折号表示未分配或没有提交步骤。',[1.9,1,1.1,1,1,1])
def plate(room,same,mode):
    subset=[r for r in plates if r['mode']==mode and (room is None or r['room']==room) and ((r['order'][0]==r['order'][1])==same)]
    return frac([sum(r['final']=='True' for r in subset),len(subset)])
tab('场景缺少物理落点：同盘与分盘的原生可行性诊断',['场景','普通同盘','普通分盘','重试同盘','重试分盘'],[[room or '合计',*[plate(room,same,mode) for mode in ('normal','fallback') for same in (True,False)]] for room in ('FloorPlan1','FloorPlan4','FloorPlan9',None)],
'每室 2 个种子，交换先用哪只盘；每策略 24 次。重试为普通放置失败后追加 forceAction。在 FloorPlan9 第一颗入盘后，第二颗同盘 0/4、换空盘 4/4；其余两室第一颗就放不稳。此表绕过规划器，直接测放置，不计入求助或整餐成功率。',[1.4,1,1,1,1])
qs=[]
for f in (root/'dinner-metrics-20261202/transfer/runs').glob('*/results.json'):
 for q in read(f).get('operator_replies',[]):
  if q['stage']=='serving' and 'No valid positions' in q['failure'] and q['request_id']:qs.append((f.parent.name,q['request']['choice_ids']))
assert len(qs)==2 and all('use_counter' in x[1] for x in qs)
note('真实交互证据：FloorPlan9、种子 77 的同盘任务与分段晚餐各记录一次“无有效落点”后的现场提问。两条记录都说明蛋已熟、火已关，并提供保持目标、改放台面或停止。尚未测得主动提出分盘并获准完成的端到端成功率。')
note('物理求助判据：已观测状态与目标冲突，或允许的局部恢复后仍无可行放置位置时，报告已完成部分、阻塞对象与替代方案。用户明确要求同盘时，分盘须经确认，原目标与修正目标分别验收。')
page("附录　历史实验与证据索引","以下批次解释方法如何形成，并保留零结果和追踪失败。相同场景、重放轨迹、诊断重试不累加为独立样本。")
tab('历史批次、补充验证及使用范围',['批次','观测结果','论文用途'],[
['复杂动作摸底','首次严格通过 5/12','作为失败起点'],
['综合家务升级','开发布局 23/36 → 31/36；追加布局 7/10 → 9/10','整套变更的前后对照'],
['人类偏好与网页连续性','长期偏好流程复核 6/6；Studio 连续会话 2/2','接口行为，非真人体验'],
['数据集扩展与复核','88 个历史运行单元；连续任务 32/32，检查点 2/8','复核关键指标，保留失败'],
['最终版另四个厨房','能力冲突改口 16/16；缺失对象改口 4/4；开关门 4/4','独立布置下重验'],
['备选物只读核验','早期正确回答 1/4；补入观测后另批 8/8','选中容器均为空'],
['早期晚餐与烹饪记忆','长程初测 0/12；轻量厨房留锅 1/1；装盘记忆重放两组均 0/1','区分夹具、烹饪与装盘'],
['基础物理技能复算','清洁加水 14/14、续轮倒空 8/8、收纳关门 27/27 步','各任务按原分配均 3/4'],
['一句话晚餐审批对照','明确允许继续规划后，整餐 0/6，食物目标 0/36','审批通过不足以完成菜单'],
['其他诊断','富厨房 30 次分配中 20 次预设拒绝；一次 Unity 超时另行复跑','不替换主批失败']],
'早期主线与研究分支的接口、场景、助答策略及模型配置有差异。只在同协议比较中标出最优值；未同协议运行外部方法。',[1.48,2.8,1.65])
note('复核材料：表 1–2 取自 session-help-study/summary.json；表 3 取自 homeplan-research/README.md 与 trajectory-study/RESULTS.md；表 4 另参 peer-review/REVIEW.md；表 5 使用 dinner-metrics/summary.json；表 6 逐行汇总 plate-capacity/plate-trials.csv，现场问句另核对晚餐轨迹。')
note('适合写入摘要的结论：在八个新厨房的四类已知能力冲突中，场景属性驱动的任务级求助将有效首问从 1/32 提高到 32/32，并将改口后的完成从 14/32 提高到 31/32。相同布局中的可执行对照保持 7/8。')
(p/'tables.json').write_text(json.dumps(pages,ensure_ascii=False,indent=2))
