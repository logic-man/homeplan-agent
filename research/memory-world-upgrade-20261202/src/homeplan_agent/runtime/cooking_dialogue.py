"""Render cooking recovery prompts and interpret bounded conversational replies."""

import re

_CHOICES = {
    "use_counter": "这次放左侧台面",
    "stop": "停止任务",
    "confirm": "确认",
    "keep_current": "保持当前目标",
}


def recovery_prompt(checkpoint, stage, failure):
    stage = checkpoint.get("stage", stage)
    native_placement_failure = "No valid positions" in failure
    if stage == "serving":
        progress = "两颗蛋已经煎熟，炉灶已关闭。"
        blocker = (
            "模拟器找不到能把蛋放进这个盘子的位置。"
            if native_placement_failure
            else "装盘方案没能通过检查。"
        )
        mode = checkpoint.get("effective_goal_mode", "plate")
        active_goal = {"plate": "装盘", "counter": "放左侧台面", "pan": "留在锅里"}.get(
            mode, "装盘"
        )
        question = f"{progress}{blocker} 当前目标是{active_goal}。你想怎么处理？"
        choices = ["keep_current", "stop"]
        if mode == "plate" and checkpoint.get("roles", {}).get("serving_counter"):
            choices.insert(1, "use_counter")
    else:
        question = "烹饪阶段卡住了。你可以给我一条具体建议，或者先停止任务。"
        choices = ["stop"]
    return {
        "question": question,
        "options": [_CHOICES[key] for key in choices],
        "choice_ids": choices,
        "interaction_type": "recovery",
    }


def interpret_reply(text, proposal, choices):
    """Return a control or a clarification. Free text never grants goal permission."""
    reply = re.sub(r"[\s，。！？,.!？]+", "", text)
    if reply in choices and reply not in {"confirm", "keep_current"}:
        return reply, None
    if re.search(r"(别|不要|不能|不准)(放|搁|用|改).{0,8}(台面|锅|盘)", reply):
        return (
            None,
            "我听到你不希望采用其中一种摆法。请明确是保留当前目标，还是选另一个位置。",
        )
    if reply in {"keep_current", "保持当前目标", "算了还是按原来", "不要改"}:
        return "keep_current", None
    if reply in {
        "算了",
        "不弄了",
        "先别弄了",
        "停",
        "停止",
        "停止任务",
        "算了不弄了先停吧",
    }:
        return "stop", None
    if reply in {"confirm", "确认", "确认就这么办", "确认就放那儿"}:
        if proposal:
            return proposal, None
        return None, "你想确认哪一个选项？请告诉我具体做法。"
    if any(token in reply for token in ("为什么", "怎么回事", "我有点懵")):
        return None, "我可以先解释当前卡点。你想继续原目标，也可以给我一条具体建议。"
    if any(token in reply for token in ("台面", "台子", "留在锅", "留锅")):
        wants_counter = any(token in reply for token in ("台面", "台子"))
        wants_pan = any(token in reply for token in ("留在锅", "留锅"))
        if wants_counter != wants_pan and re.search(r"放|搁|留|改", reply):
            return ("propose_counter" if wants_counter else "propose_pan"), None
        return None, "你提到了摆放位置。请说清楚是继续当前目标，还是仅这次换个位置。"
    if re.search(r"快点|随便|就那[个儿]|再想想|急着", reply) and not re.search(
        r"按|先.*再|移|导航", reply
    ):
        return None, "我知道你想快一点。请告诉我选哪项，或者给我一条具体建议。"
    if re.search(r"先.{1,40}(再|然后)|重试|重新规划|^继续|保留装盘", reply):
        return "guidance", None
    return None, "我还没听清具体要怎么做。你可以选一个选项，或者说一句具体建议。"
