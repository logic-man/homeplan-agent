"""Construct and validate concrete alternatives without executing them."""

from homeplan_agent.runtime.goal_checker import requested_conditions


def scene_recovery_options(result, graph, remaining, validate):
    if not remaining:
        return {}

    options = {}
    task_graph = result["task_graph"]
    task_type = result.get("task_type", "unknown")
    affordance = result.get("affordance_report") or {}

    def offer(key, label, steps, conditions):
        proposed = {**task_graph, "steps": steps}
        validation = validate(proposed, requested_conditions(task_type, conditions))
        if validation.get("success"):
            bound = validation["bound_task_graph"]
            options[key] = {
                "label": label,
                "result": {
                    **result, "task_graph": bound, "affordance_report": conditions,
                    "final_skill_sequence": [step["skill"] for step in bound["steps"]],
                    "validation_report": {"success": True, "rule_validation": validation},
                    "is_replan": True,
                },
            }

    offer("retry_remaining", "从当前现场重试剩余步骤", remaining, affordance)
    step = remaining[0]
    args = step.get("args", {})
    source, target = args.get("object_id"), args.get("target")
    old_node = graph.get_node(target) if target else None
    robot = graph.get_robot_node()
    if (task_type != "pick_and_place" or result.get("risk_level") != "low"
            or step["skill"] != "place" or old_node is None or robot is None
            or robot.properties.get("holding") != source
            or (affordance.get("source_object") or {}).get("object_id") != source
            or (affordance.get("target_object") or {}).get("object_id") != target
            or any(target in other.get("args", {}).values() for other in remaining[1:])):
        return options

    category = old_node.properties.get("category")
    candidates = [node for node in graph.nodes if node.node_id != target and category
                  and node.properties.get("category") == category and node.properties.get("receptacle")]
    for node in candidates[:6]:
        new_target = node.node_id
        new_object = {**affordance["target_object"], "object_id": new_target, "name": node.name}
        conditions = [
            {**condition, "target": new_target}
            if condition.get("predicate") == "object_at_target" and condition.get("object_id") == source
            and condition.get("target") == target else condition
            for condition in affordance.get("requested_conditions") or []
        ]
        changed = {**affordance, "target_object": new_object, "requested_conditions": conditions}
        if grounding := affordance.get("grounding_selection"):
            changed["grounding_selection"] = {
                **grounding, "selected_target": {**(grounding.get("selected_target") or {}),
                                                  "object_id": new_target, "name": node.name},
            }
        changed["confirmed_bindings"] = {**(affordance.get("confirmed_bindings") or {}), "target": new_target}
        used_ids = {item["step_id"] for item in remaining}

        def extra(skill, args):
            step_id = f"recover-{skill}-{step['step_id']}"
            while step_id in used_ids:
                step_id = f"recover-{step_id}"
            used_ids.add(step_id)
            return {"step_id": step_id, "skill": skill, "args": args}

        steps = [extra("navigate", {"target": new_target})]
        placement = {**step, "args": {**args, "target": new_target}, "expected_result": ""}
        closed = node.properties.get("openable") and node.properties.get("opened") is False
        if closed:
            steps.extend([extra("open", {"object_id": new_target}), placement,
                          extra("close", {"object_id": new_target})])
        else:
            steps.append(placement)
        label = f"改放到 {node.name}（{new_target}）" + ("，放入后关好" if closed else "")
        offer(f"destination:{new_target}", label, [*steps, *remaining[1:]], changed)
        if sum(key.startswith("destination:") for key in options) == 2:
            break
    return options
