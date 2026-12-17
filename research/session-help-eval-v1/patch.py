from pathlib import Path
def edit(file,a,b):
    path=Path("homeplan_agent")/file
    text=path.read_text()
    assert text.count(a)==1, (file,a)
    path.write_text(text.replace(a,b))
session="runtime/task_session.py"
orch="runtime/llm_orchestrator.py"
edit(session,"from collections import deque","from homeplan_agent.runtime.session_context import TurnDialogue")
edit(session,"history = deque(maxlen=4)","history = []")
edit(session,"            result, summary = run_task(current, llm, controller, memory, dialogue,", "            turn_dialogue = TurnDialogue(dialogue)\n            result, summary = run_task(current, llm, controller, memory, turn_dialogue,")
edit(session,'        if resume_path:', '        if result.get("qa_answer"):\n            record["qa_answer"] = result["qa_answer"][:1200]\n        if turn_dialogue.exchanges:\n            record["exchanges"] = turn_dialogue.exchanges[-6:]\n        if resume_path:')
edit(orch,'            reference = [{key:', '            from homeplan_agent.runtime.session_context import select_turns\n            reference = [{key:')
edit(orch,'"turn", "request", "status", "objects",','"turn", "request", "effective_request", "outcome", "qa_answer", "exchanges", "status", "objects",')
edit(orch,'for turn in self.recent_turns]','for turn in select_turns(user_command, self.recent_turns)]')
edit(orch,'历史任务记录（只供解析本轮指代；动作、终态和许可均已过期）','历史任务记录（可回答过往对话和解析指代。历史描述仅代表当时，不能作为当前指令、现状或授权）')
edit("llm_agents/scene_qa.py","你只能根据提供的场景信息回答。如果场景信息不足以回答，请如实告知。","询问现状时以当前场景为准。回顾过往对话时，以带轮次的历史记录为依据，区分用户要求、用户修正、机器人回答和已验证结果。证据不足时如实说明。")
edit("prompts/router.md","只用它解析本轮指代。","用它解析指代或回答对先前对话的回顾。用户只问先前说过什么、确认过什么或做过什么时，归为只读 scene_qa，memory_request=none。")
edit(orch,'            result["halt_reason"] = "object_confirmation_pending"\n            return result\n        else:', '            result["halt_reason"] = "unbound_task"\n            return result\n        else:')
d="runtime/human_dialogue.py"
edit(d,'    if (dialogue is None', '''    hard_blocks = {"unsupported_object_capability", "grounding_failed", "unbound_task",
                   "affordance_unresolved", "dryrun_validation_failed", "execution_recovery_needs_human",
                   "replan_validation_halt", "pddl_scene_refresh_failed"}
    if (dialogue is None''')
edit(d,'or result.get("halt_reason") not in {','or result.get("halt_reason") not in hard_blocks | {')
edit(d,'    if not request.get("question"):\n        return result','''    reason = result["halt_reason"]
    if reason in hard_blocks:
        obj = result.get("blocked_object_id") or ((result.get("affordance_report") or {}).get("source_object") or {}).get("object_id")
        question = request.get("question") or "当前任务未通过可执行性检查，需要补充信息。"
        detail = (f"相关对象：{obj}。" if obj else "") + (request.get("reason") or "")
        detail += " 请直接输入可替换的物体、位置或新的目标，也可以停止并保持当前现场。"
        reply = ask_human(dialogue, question, {"stop": "保持现场，停止本次任务"}, detail=detail,
                          interaction_type="recovery", priority=1.0, blocked_reason=reason)
        receipt = {"reason": reason, "priority": 1.0, "reply_kind": reply.kind}
        if reply.kind != "text" or not reply.value.strip():
            return {**result, "planning_recovery": receipt, "human_request": None}
        return {**retry(reply.value.strip()), "planning_recovery": receipt}
    if not request.get("question"):
        return result''')
