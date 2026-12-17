"""Run independent requests against one live controller and one user's memory."""
from argparse import Namespace
from homeplan_agent.runtime.session_context import TurnDialogue
import os
from uuid import uuid4

from homeplan_agent.llm_agents.base import ModelStageError
from homeplan_agent.runtime.human_dialogue import HumanReply, ask_human
from homeplan_agent.runtime.io_utils import save_json


class ConsoleDialogue:
    def ask(self, question, choices, detail=""):
        print(question, flush=True)
        if detail:
            print(detail)
        keys = list(choices)
        for number, key in enumerate(keys, 1):
            print(f"{number}. {choices[key]}")
        try:
            answer = input("> ").strip()
        except EOFError:
            return HumanReply("cancel")
        if answer in keys:
            return HumanReply("choice", answer)
        if answer.isdigit() and 0 < int(answer) <= len(keys):
            return HumanReply("choice", keys[int(answer) - 1])
        return HumanReply("text", answer) if answer else HumanReply("cancel")

    def finish(self, message):
        print(message)


def turn_record(number, command, result, summary):
    affordance = result.get("affordance_report") or {}
    execution = result.get("ai2thor_execution") or {}
    checks = execution.get("goal_check") or {}

    def goals(key):
        return [{k: goal[k] for k in ("predicate", "object_id", "target") if k in goal}
                for goal in checks.get(key, []) if isinstance(goal, dict)]

    return {"turn": number, "request": command, "effective_request": result.get("user_command") or command,
            "status": result["status"], "outcome": summary[:800],
            "objects": {role: (affordance.get(role) or {}).get("object_id")
                        for role in ("source_object", "target_object")},
            "physical_goal_verified": execution.get("goal_success"),
            "observed_progress": {"verified": goals("satisfied_goals"), "unmet": goals("unsatisfied_goals"),
                                  "assessed": bool(checks)},
            "halt_reason": result.get("halt_reason")}


def run_session(run_task, args, llm, controller, memory, dialogue, scene, skills, safety, output, root):
    dialogue = dialogue or ConsoleDialogue()
    directory = output.parent if os.getenv("HOMEPLAN_STUDIO_FRAME") else output.parent / f"session-{uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=True)
    print(f"[Session] {directory}", flush=True)
    history = []
    command = args.task
    resume_path = None
    number = 0
    while command:
        number += 1
        turn = directory / f"turn-{number:03d}"
        turn.mkdir()
        current = Namespace(**vars(args))
        current.task = command
        current.resume_checkpoint = resume_path
        current.ai2thor_report_output = str(turn / "execution.json")
        current.scene_graph_output = str(turn / "scene.json")
        if hasattr(dialogue, "begin_turn"):
            dialogue.begin_turn(number, command)
        elif hasattr(dialogue, "emit"):
            dialogue.emit("turn", number=number, task=command)
        try:
            turn_dialogue = TurnDialogue(dialogue)
            result, summary = run_task(current, llm, controller, memory, turn_dialogue, scene, skills, safety,
                                       turn / "plan.json", turn / "symbolic.json", root, recent_turns=list(history))
        except ModelStageError as exc:
            summary = f"本轮模型调用失败：{exc}"
            result = {"status": "FAILED", "user_command": command, "stage": exc.stage, "halt_reason": str(exc)}
            save_json(result, str(turn / "plan.json"))
        checkpoint = result.get("task_checkpoint")
        checkpoint_path = turn / "checkpoint.json"
        if checkpoint:
            staged = checkpoint_path.with_suffix(".tmp")
            save_json(checkpoint, staged)
            staged.replace(checkpoint_path)
        record = turn_record(number, command, result, summary)
        if result.get("qa_answer"):
            record["qa_answer"] = result["qa_answer"][:1200]
        if turn_dialogue.exchanges:
            record["exchanges"] = turn_dialogue.exchanges[-6:]
        if resume_path:
            record["resumed_from"] = f"{resume_path.parent.name}/{resume_path.name}"
            record["resume_context"] = result.get("resume_summary")
        save_json(record, str(turn / "turn.json"))
        if hasattr(dialogue, "turn_result"):
            dialogue.turn_result(result, record, turn)
        history.append(record)
        print(f"[Session] 第 {number} 轮：{summary}", flush=True)
        if getattr(dialogue, "session_stop_requested", False):
            break
        retained = getattr(dialogue, "retain_scene", False)
        choices = {"reset_scene": "重置厨房"} if retained else {"end": "结束会话"}
        if checkpoint:
            choices = {"resume": "从任务检查点继续", **choices}
        question = ("继续暂停的任务，或输入下一条指令。" if checkpoint
                    else "输入下一条指令，继续使用当前厨房。" if retained
                    else "继续在当前场景中输入下一条指令，或结束会话。")
        reply = ask_human(dialogue, question, choices, detail=summary, interaction_type="continuation")
        while retained and reply.kind == "text" and reply.value.strip() in {"退出", "/exit", "/quit"}:
            reply = ask_human(dialogue, question, choices, detail="当前场景已保留。", interaction_type="continuation")
        if checkpoint and reply.kind == "choice" and reply.value == "resume":
            command = checkpoint["task"]["user_command"]
            resume_path = checkpoint_path
            continue
        if reply.kind != "text" or reply.value.strip() in {"退出", "/exit", "/quit"}:
            break
        resume_path = None
        command = reply.value.strip()
    dialogue.finish("会话已结束。")

