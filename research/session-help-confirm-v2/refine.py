from pathlib import Path
def edit(file,a,b):
    path=Path("homeplan_agent")/file
    raw=path.read_text()
    assert raw.count(a)==1,(file,a)
    path.write_text(raw.replace(a,b))
orch="runtime/llm_orchestrator.py"
edit(orch,'                if intent and intent.action == "apply":','''                if intent and intent.action == "none" and memory_request != "none":
                    # The second pass sees only this turn. A historical question is not a profile command.
                    memory_request = "none"
                if intent and intent.action == "apply":''')
edit(orch,'        if risk_level == "high" or task_type == "unsafe_task":\n            probe = self.router.stopped_capability(user_command) if self._ai2thor_mode else None','''        if self._ai2thor_mode:
            probe = self.router.stopped_capability(user_command)''')
edit(orch,'            approval = self.human.ask(\n','        if risk_level == "high" or task_type == "unsafe_task":\n            approval = self.human.ask(\n')
edit("llm_agents/router.py",'此请求已因风险停止。仅提取可以用场景属性独立核实的缺失能力，不改变安全决定。','仅提取本轮实际要求、可以用场景属性独立核实的必要能力。忽略被撤销、否定、只询问、假设或要求保持不变的动作。')
edit("llm_agents/router.py",'危险习惯、跳过许可、含糊或无关请求返回 none。','回顾谈话、临时口头编号或询问上次答案都返回 none。只有明确要求跨任务沿用才是 remember。危险习惯、跳过许可、含糊或无关请求返回 none。')
edit("prompts/router.md",'先读完整条指令','只需要口头选择、命名、说明或复述时也是 scene_qa；当次对话中的临时约定不是长期偏好。用户修改指令时，撤销的操作不再是当前目标。\n\n先读完整条指令')
q="llm_agents/scene_qa.py"
edit(q,'import json','from pydantic import BaseModel, Field\nimport json\n\n\nclass SceneAnswer(BaseModel):\n    answer: str = Field(min_length=1)\n    confidence: float = Field(default=0.8, ge=0, le=1)\n')
edit(q,'result = self._call_llm(system_prompt, user_prompt)','result = self._request_output(SceneAnswer, system_prompt, user_prompt).model_dump()')
edit(q,'{"answer": "你的中文回答", "confidence": 0.9, "reasoning": "推理过程"}','{"answer": "用户要求的简短回答", "confidence": 0.9}')
edit(q,'            "原则：','            "只给编号等格式要求仅限 answer 字段。允许根据用户提供的候选作口头选择。不要输出推理过程。\\n"\n            "原则：')
