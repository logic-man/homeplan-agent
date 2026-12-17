from pathlib import Path
def edit(f,a,b):
    p=Path("homeplan_agent")/f
    text=p.read_text()
    assert text.count(a)==1,(f,a)
    p.write_text(text.replace(a,b))
o="runtime/llm_orchestrator.py"
edit("schemas/llm_agent_outputs.py",'    _confirmed: dict[str, str] = PrivateAttr(default_factory=dict)','    _confirmed: dict[str, str] = PrivateAttr(default_factory=dict)\n    _no_candidates: bool = PrivateAttr(default=False)')
edit(o,'        current_request: str | None = None,\n    ) -> ObjectGroundingOutput','        current_request: str | None = None,\n        *, defer_empty: bool = False,\n    ) -> ObjectGroundingOutput')
edit(o,'        if self._human_dialogue is not None:\n            from homeplan_agent.runtime.grounding_dialogue', '''        if (defer_empty and not output.needs_prior_identity and not output.selected_source
                and not output.selected_target and not output.alternative_sources
                and not output.alternative_targets and not output.human_options):
            output._no_candidates = True
            return output
        if self._human_dialogue is not None:
            from homeplan_agent.runtime.grounding_dialogue''')
edit(o,'        grounding_output = self._run_llm_object_grounding(grounding_command, task_type, current_request=current_request)','''        grounding_output = self._run_llm_object_grounding(
            grounding_command, task_type, current_request=current_request,
            **({"defer_empty": True} if self._human_dialogue is not None and not _revision_task_id else {}),
        )
        if grounding_output and grounding_output._no_candidates:
            msg = self.human.ask("当前场景没有匹配到可用于本次操作的对象。请补充位置、指定其他物体，或修改目标。",
                                 reason="当前指令：" + user_command)
            result = self._build_result(task_id, user_command, msg, task_type, risk_level)
            result["halt_reason"] = "grounding_failed"
            return result''')
