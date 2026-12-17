"""Build coherent clarification questions with explicit scene-object bindings."""

import re

from homeplan_agent.runtime.human_dialogue import ask_human


def ask_grounding(dialogue, output, graph, command):
    """Return the result, clarification, and any bindings the user already confirmed."""
    pools = {}
    for role in ("source", "target"):
        selected = getattr(output, f"selected_{role}")
        alternatives = getattr(output, f"alternative_{role}s")
        pools[role] = {
            item.object_id: item
            for item in [selected, *alternatives]
            if item is not None and graph.get_node(item.object_id) is not None
        }
    roles = {role for role, items in pools.items() if len(items) > 1}
    role_names = {"source": "操作对象", "target": "目的地"}

    def object_label(role, identity):
        node = graph.get_node(identity)
        names = [graph.get_node(item).name for item in pools[role]]
        name = node.name or identity
        if names.count(node.name) > 1:
            name = f"{name}（{identity}）"
        parents = node.properties.get("parent_receptacles") or []
        if parents and (parent := graph.get_node(parents[0])):
            name += f" · 位于 {parent.name}"
        return name

    bindings = {}
    labels = {}
    valid_model_prompt = bool(output.human_question and output.human_options)
    if valid_model_prompt:
        for index, option in enumerate(output.human_options):
            selection = {
                role: item
                for role in pools
                if (item := getattr(option, f"{role}_object_id"))
            }
            if (
                not selection
                or not roles.issubset(selection)
                or (bindings and set(selection) != set(next(iter(bindings.values()))))
                or any(item not in pools[role] for role, item in selection.items())
                or selection in bindings.values()
            ):
                valid_model_prompt = False
                break
            key = f"option:{index + 1}"
            bindings[key] = selection
            labels[key] = "；".join(f"{role_names[role]}：{object_label(role, identity)}"
                                    for role, identity in selection.items())
        valid_model_prompt = valid_model_prompt and len(labels) >= 2

    def apply(selection):
        selection = dict(selection)
        for role, items in pools.items():
            if role not in selection and getattr(output, f"selected_{role}") is None and len(items) == 1:
                selection[role] = next(iter(items))
        resolved = output.model_copy(
            update={
                **{
                    f"selected_{role}": pools[role][item]
                    for role, item in selection.items()
                },
                **{f"alternative_{role}s": [] for role in selection},
                "ambiguity_notes": [],
                "human_options": [],
                "human_question": "",
                "needs_human": False,
            }
        )
        resolved._confirmed = dict(selection)
        return resolved

    if valid_model_prompt:
        question = re.split(r"(?:选项|option)\s*[0-9一二三四五六七八九]+",
                            output.human_question, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        reply = ask_human(dialogue, question or "请确认要使用的场景物体。", labels, detail=command,
                          interaction_type="clarification")
        if reply.kind == "choice" and reply.value in bindings:
            return apply(bindings[reply.value]), "", {}
        return output, reply.value if reply.kind == "text" else "", {}

    if not roles:
        reply = ask_human(dialogue, "请说明你要操作的物体或目标位置。", {}, detail=command,
                          interaction_type="clarification")
        return output, reply.value if reply.kind == "text" else "", {}

    confirmed = {}
    for role, question in (
        ("source", "你要操作哪个物体？"),
        ("target", "物体要放到哪里？"),
    ):
        if role not in roles:
            continue
        choices = {f"{role}:{identity}": object_label(role, identity) for identity in pools[role]}
        context = command
        if confirmed:
            context += "\n已确认：" + "、".join(
                pools[k][v].name for k, v in confirmed.items()
            )
        reply = ask_human(dialogue, question, choices, detail=context, interaction_type="clarification")
        if reply.kind == "text":
            if confirmed:
                confirmed_text = "，".join(
                    f"{role}={item}" for role, item in confirmed.items()
                )
                return (
                    output,
                    f"已确认的对象：{confirmed_text}。补充说明：{reply.value}",
                    confirmed,
                )
            return output, reply.value, {}
        if reply.kind != "choice" or reply.value not in choices:
            return output, "", {}
        confirmed[role] = reply.value.split(":", 1)[1]
    return apply(confirmed), "", {}
