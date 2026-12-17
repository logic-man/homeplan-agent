from pathlib import Path
def change(f,a,b):
    p=Path("homeplan_agent")/f
    t=p.read_text()
    assert t.count(a)==1, (f,a)
    p.write_text(t.replace(a,b))
h="runtime/human_dialogue.py"
change(h,"def recover_planning(dialogue, result, retry):",'''def compatible_objects(graph, blocked, capability):
    """Offer observed candidates for a new request. Their execution is reviewed normally."""
    if graph is None:
        return []
    candidates = [n for n in graph.nodes if n.node_id != blocked and
                  n.node_type in {"object", "receptacle", "furniture"} and
                  n.properties.get(capability) is True and not n.properties.get("broken")]
    candidates.sort(key=lambda n: (not n.properties.get("visible"), n.node_id))
    return [n.node_id for n in candidates[:3]]


def recover_planning(dialogue, result, retry):''')
change(h,'        detail += " 请直接输入','''        alternatives = result.get("compatible_objects") or []
        if alternatives:
            detail += " 同场景中具备所需属性的备选对象：" + "、".join(alternatives) + "。"
        detail += " 请直接输入''')
change(h,'interaction_type="recovery", priority=1.0, blocked_reason=reason)','interaction_type="recovery", priority=1.0, blocked_reason=reason,\n                          compatible_objects=alternatives)')
change(h,'    if not request.get("question"):\n        return result','    if not request.get("question"):\n        request = {**request, "question": "规划多次未能通过。请说明可调整的目标或约束，或停止本次任务。"}')
change(h,'                      interaction_type="recovery")','                      interaction_type="recovery", priority=1.0, blocked_reason=reason)')
change(h,'return {**result, "halt_reason": "human_cancelled_recovery", "human_request": None}','return {**result, "halt_reason": "human_cancelled_recovery", "human_request": None,\n                "planning_recovery": {"reason": reason, "priority": 1.0, "reply_kind": reply.kind}}')
change(h,'{"reason": result["halt_reason"], "reply_kind": reply.kind}','{"reason": reason, "priority": 1.0, "reply_kind": reply.kind}')
o="runtime/llm_orchestrator.py"
change(o,'                    halted.update(halt_reason="unsupported_object_capability",','''                    from homeplan_agent.runtime.human_dialogue import compatible_objects
                    halted["compatible_objects"] = compatible_objects(graph, nodes[0].node_id, probe["capability"])
                    halted.update(halt_reason="unsupported_object_capability",''')
change(o,'                        result.update(halt_reason="unsupported_object_capability",','''                        from homeplan_agent.runtime.human_dialogue import compatible_objects
                        result["compatible_objects"] = compatible_objects(self._scene_graph, node.node_id, requirement[0])
                        result["blocked_object_id"] = node.node_id
                        result.update(halt_reason="unsupported_object_capability",''')
