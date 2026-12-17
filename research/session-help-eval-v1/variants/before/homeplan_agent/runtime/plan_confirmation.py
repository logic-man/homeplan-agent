"""Ask for approval of the exact executable plan before an embodied action."""

from hashlib import sha256
import json

from homeplan_agent.runtime.goal_checker import requested_conditions
from homeplan_agent.runtime.human_dialogue import ask_human

_LABELS = {
    "navigate": "前往",
    "approach": "靠近",
    "grasp": "抓取",
    "clean_object": "清洁",
    "fill_with_water": "装清水",
    "empty_liquid": "倒空",
    "place": "放置",
    "open": "打开",
    "close": "关闭",
    "inspect_object": "检查",
    "crack_egg": "打蛋",
    "toggle_on": "开启",
    "toggle_off": "关闭",
    "wait_until_cooked": "等待并检查熟度",
}


def plan_fingerprint(task_graph):
    return sha256(
        json.dumps(task_graph, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def _step_key(step):
    return (step["skill"], json.dumps(step.get("args", {}), sort_keys=True),
            step.get("risk_level", "low"), tuple(step.get("preconditions", ())))


def _plan_scope(result):
    affordance = result.get("affordance_report") or {}
    task_type = result.get("task_type", "unknown")
    interpretation = (result.get("grounding_context") or {}).get("interpretation") or {}
    return (
        result.get("task_id"), result.get("user_command"), task_type, result.get("risk_level", "low"),
        requested_conditions(task_type, affordance), affordance.get("disposal_conditions") or [],
        interpretation.get("task_constraints") or [],
    )


def can_reuse_navigation_approval(previous, current, remaining_steps):
    """Allow only navigation changes within the same previously approved action boundaries."""
    if _plan_scope(previous) != _plan_scope(current) or current.get("risk_level", "low") != "low":
        return False

    def partition(steps):
        actions, waypoints = [], [set()]
        for step in steps:
            args = step.get("args", {})
            field = {"navigate": "target", "approach": "object_id"}.get(step["skill"])
            if (field and set(args) == {field} and isinstance(args[field], str)
                    and step.get("risk_level", "low") == "low"):
                waypoints[-1].add((args[field], tuple(step.get("preconditions", ()))))
            else:
                actions.append(_step_key(step))
                waypoints.append(set())
        return actions, waypoints

    old_actions, old_waypoints = partition(remaining_steps)
    steps = (current.get("task_graph") or {}).get("steps") or []
    new_actions, new_waypoints = partition(steps)
    return (bool(new_actions) and new_actions == old_actions
            and all(new <= old for new, old in zip(new_waypoints, old_waypoints)))


def confirm_plan(dialogue, result, graph, is_replan=False, previous_steps=None):
    task_graph = result.get("task_graph") or {}
    steps = task_graph.get("steps") or []
    fingerprint = plan_fingerprint(task_graph)

    def display(object_id):
        node = graph.get_node(object_id) if isinstance(object_id, str) else None
        category = node.properties.get("category") if node else None
        return f"{category or node.name}（{object_id}）" if node else str(object_id)

    def describe(step):
        skill, args = step["skill"], step.get("args", {})
        details = [
            display(args[key]) for key in ("object_id", "target") if args.get(key)
        ]
        details.extend(
            f"{key}={display(value)}"
            for key, value in args.items()
            if key not in {"object_id", "target"} and value is not None
        )
        return f"{_LABELS.get(skill, skill)} {' → '.join(details)}".rstrip()

    lines = [f"{i}. {describe(step)}" for i, step in enumerate(steps, 1)]
    task = result.get("user_command") or task_graph.get("goal") or ""
    title = (
        "已生成新的剩余计划。要执行下面的步骤吗？"
        if is_replan
        else "规划已完成。要执行下面的步骤吗？"
    )
    changes = ""
    if previous_steps is not None:
        from difflib import SequenceMatcher

        old = [_step_key(step) for step in previous_steps]
        new = [_step_key(step) for step in steps]
        edits = []
        for operation, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if operation == "equal":
                continue
            edits.extend(f"原步骤 {i + 1} · {describe(previous_steps[i])}" for i in range(a, b))
            edits.extend(f"新步骤 {i + 1} · {describe(steps[i])}" for i in range(c, d))
        changes = "\n".join(["本次变更", *edits] if edits else [
            "剩余动作未变。请核对当前场景和任务条件后决定是否继续。"
        ])
    plan_detail = "\n".join([f"任务：{task}", "", "完整剩余计划", *lines])
    body = f"{changes}\n\n{plan_detail}" if changes else plan_detail
    choices = {
        "execute": "确认执行这些步骤",
        "revise": "修改执行步骤",
        "stop": "不执行",
    }
    answer = ask_human(dialogue, title, choices, detail=body, interaction_type="execution_confirmation",
                       changes=changes, plan_detail=plan_detail, plan_sha256=fingerprint)
    if answer.kind == "choice" and answer.value == "execute":
        return "execute", fingerprint
    if answer.kind == "choice" and answer.value == "revise":
        answer = ask_human(dialogue, "请告诉我哪些步骤需要修改。", {}, detail=body,
                           interaction_type="recovery")
    if answer.kind == "text" and answer.value.strip():
        return "revise", answer.value.strip()
    return "stop", ""

def disposal_conflict(conditions, graph):
    labels = {"water": "清水", "coffee": "咖啡", "wine": "葡萄酒"}
    for condition in conditions:
        node = graph.get_node(condition["object_id"])
        props = node.properties if node else {}
        actual = props.get("fill_liquid")
        if props.get("contains_liquid") is False:
            actual = "empty"
        if actual != condition["liquid"]:
            observed = "空的" if actual == "empty" else labels.get(actual, "内容物不明")
            return (f"{node.name if node else condition['object_id']} 当前是{observed}，"
                    f"本轮只允许倒出{labels[condition['liquid']]}。已保留原状。"
                    "可以指定另一件物品，或重新说明希望怎样处理。")
    return ""


def confirm_liquid_disposals(dialogue, steps, graph, conditions=()):
    """Bind consent to the exact step, object and observed (or planned) contents."""
    conflict = disposal_conflict(conditions, graph)
    if conflict:
        return {}, conflict
    permissions, contents = {}, {}
    for step in steps:
        skill = step["skill"]
        if skill not in {"fill_with_water", "empty_liquid"}:
            continue
        obj = step["args"].get("object_id")
        if skill == "fill_with_water":
            contents[obj] = "water"
            continue
        node = graph.get_node(obj)
        if node is None:
            return {}, "无法核对容器身份，已保留原有内容物。"
        if obj not in contents:
            props = node.properties
            contents[obj] = None if props.get("contains_liquid") is False else props.get("fill_liquid") or "unknown"
        liquid = contents[obj]
        if any(c["object_id"] == obj and c["liquid"] != liquid for c in conditions):
            return {}, "计划中的中间步骤已改变内容物，不符合本轮倾倒条件。已暂停。"
        if liquid is None:
            continue
        if liquid == "unknown" or dialogue is None:
            return {}, "倒空前需在交互会话中核对液体类型并确认。已保留原液。"
        label = {"water": "清水", "coffee": "咖啡", "wine": "葡萄酒"}.get(liquid, liquid)
        key = f"discard:{liquid}"
        reply = ask_human(dialogue, f"允许倒掉{label}吗？",
                          {key: f"确认倒掉{label}", "keep": "保留原液"},
                          detail=f"容器：{obj}。倒空后无法还原原有饮品。",
                          interaction_type="action_permission", allow_text=False)
        if reply.kind != "choice" or reply.value != key:
            return {}, "未获准倒掉该液体，已保留原液并停止本轮。"
        permissions[step["step_id"]] = (obj, liquid)
        contents[obj] = None
    return permissions, None
