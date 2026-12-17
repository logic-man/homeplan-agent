import json
import time
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from mock_client import MockLLMClient
from homeplan_agent.runtime.human_dialogue import BrowserDialogue
from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode


def load(url):
    with urlopen(url, timeout=3) as response:
        return json.load(response)


def send(dialogue, request, kind, value=""):
    body = json.dumps({"id": request["id"], "kind": kind, "value": value}).encode()
    with urlopen(Request(dialogue.url + "reply", data=body), timeout=3) as response:
        return json.load(response)


def wait_for_question(dialogue):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        request = load(dialogue.url + "state")["request"]
        if request:
            return request
        time.sleep(0.015)
    pytest.fail("Agent never presented a question")


@pytest.mark.parametrize(
    "kind,value,expected",
    [
        ("choice", "source:blue", "blue"),
        ("text", "哎，我是说蓝色的那个", "blue"),
        ("cancel", "", "pending"),
    ],
)
def test_browser_reply_reaches_real_grounding_flow(kind, value, expected):
    graph = HomeSceneGraph(
        scene_id="dialogue",
        nodes=[
            SceneNode(node_id=id, node_type="object", name=id)
            for id in ("white", "blue", "sink")
        ],
    )
    with BrowserDialogue(0) as dialogue:
        with urlopen(dialogue.url, timeout=3) as page:
            assert "自己填写" in page.read().decode()
        agent = LLMHomePlanOrchestrator(
            MockLLMClient(), scene_graph=graph, human_dialogue=dialogue
        )
        commands = []

        def ground(scene_graph, user_command, task_type):
            commands.append(user_command)
            resolved = "蓝色" in user_command
            return SimpleNamespace(
                status="SUCCESS",
                output_payload={
                    "selected_source": {
                        "object_id": "blue" if resolved else "white",
                        "name": "杯子",
                    },
                    "alternative_sources": []
                    if resolved
                    else [{"object_id": "blue", "name": "蓝杯"}],
                    "selected_target": {"object_id": "sink", "name": "水槽"},
                    "needs_human": not resolved,
                    "human_question": "你指的是哪个杯子？",
                },
            )

        agent.object_grounder.run = ground
        output = Queue()
        thread = Thread(
            target=lambda: output.put(
                agent._run_llm_object_grounding("把杯子放到水槽", "pick_and_place")
            ),
            daemon=True,
        )
        thread.start()
        question = wait_for_question(dialogue)
        with pytest.raises(HTTPError) as stale:
            send(dialogue, {"id": "stale"}, "choice", "source:blue")
        assert stale.value.code == 409
        assert send(dialogue, question, kind, value)["accepted"]
        result = output.get(timeout=4)
        actual = "pending" if result.needs_human else result.selected_source.object_id
        assert actual == expected
        if kind == "text":
            assert value in commands[-1]
            assert len(commands) == 2
        with pytest.raises(HTTPError) as replay:
            send(dialogue, question, kind, value)
        assert replay.value.code == 409
        assert len(load(dialogue.url + "state")["history"]) == 1


def test_browser_recovery_reply_reaches_replanner(monkeypatch):
    from homeplan_agent.runtime.embodied_executor import EmbodiedExecutor
    from homeplan_agent.schemas.ai2thor_execution_report import (
        AI2ThorExecutionReport,
        AI2ThorStepResult,
    )
    from homeplan_agent.simulators import (
        ai2thor_scene_graph_builder,
        ai2thor_skill_executor,
    )

    graph = HomeSceneGraph(scene_id="dialogue")
    monkeypatch.setattr(
        ai2thor_scene_graph_builder,
        "AI2ThorSceneGraphBuilder",
        lambda controller: SimpleNamespace(build=lambda scene_id: graph),
    )
    failed = AI2ThorExecutionReport(
        task_id="trial",
        scene_id="dialogue",
        status="FAILED",
        failed_step_id="place",
        failure_reason="Target has changed",
        executed_steps=1,
        step_results=[
            AI2ThorStepResult(
                step_id="place", skill="place", error_type="target_not_receptacle"
            )
        ],
    )
    completed = AI2ThorExecutionReport(
        task_id="trial",
        scene_id="dialogue",
        status="SUCCESS",
        success=True,
        goal_success=True,
    )
    reports = iter([failed, completed])
    monkeypatch.setattr(
        ai2thor_skill_executor,
        "AI2ThorSkillExecutor",
        lambda *args: SimpleNamespace(
            execute_plan=lambda *a, **kw: next(reports), current_graph=graph
        ),
    )
    received = []

    def replan(result, context, *paths):
        received.append(context["human_feedback"])
        return result

    with BrowserDialogue(0) as dialogue:
        executor = EmbodiedExecutor(
            None, replan_callback=replan, human_dialogue=dialogue
        )
        output = Queue()
        Thread(
            target=lambda: output.put(
                executor.run_with_recovery({"status": "SUCCESS"})
            ),
            daemon=True,
        ).start()
        question = wait_for_question(dialogue)
        assert "重新规划" in question["choices"]["replan"]
        reply = "先看看左边那个空台面，原来的任务要求保留。"
        assert send(dialogue, question, "text", reply)["accepted"]
        _, report = output.get(timeout=4)
        assert received == [reply]
        assert report.goal_success


@pytest.mark.parametrize(
    "decision,expected_halt,expects_validation",
    [
        ("deny", "high_risk_not_approved", False),
        ("allow", "verification_halt", True),
    ],
)
def test_routed_high_risk_dialogue_pauses_and_does_not_bypass_validation(
    monkeypatch, decision, expected_halt, expects_validation
):
    from homeplan_agent.schemas.agent_protocol import AgentMessage

    with BrowserDialogue(0) as dialogue:
        agent = LLMHomePlanOrchestrator(MockLLMClient(), human_dialogue=dialogue)
        monkeypatch.setattr(
            agent.router,
            "run",
            lambda **kwargs: AgentMessage(
                agent_id="test_router",
                status="SUCCESS",
                task_type="pick_and_place",
                risk_level="high",
                confidence=1.0,
            ),
        )
        calls = []

        def validate(*args, **kwargs):
            calls.append(True)
            return {
                "status": "HALT_FOR_HUMAN",
                "success": False,
                "errors": [
                    {
                        "type": "blocked_for_test",
                        "message": "Test deliberately rejects all plans",
                    }
                ],
                "warnings": [],
            }

        monkeypatch.setattr(agent, "_validate_task_graph", validate)
        output = Queue()

        def run():
            output.put(
                agent.run(
                    "把杯子放到水槽里",
                    "homeplan_agent/data/home_scene.sample.json",
                    "homeplan_agent/data/skill_library.sample.json",
                    "homeplan_agent/data/safety_rules.sample.json",
                )
            )

        Thread(target=run, daemon=True).start()
        prompt = wait_for_question(dialogue)
        assert list(prompt["choices"]) == ["allow", "deny", "revise"]
        assert not calls
        assert send(dialogue, prompt, "choice", decision)["accepted"]
        result = output.get(timeout=6)
        assert result["status"] == "HALT_FOR_HUMAN"
        assert result["halt_reason"] == expected_halt
        assert bool(calls) is expects_validation


def test_unsafe_task_is_not_approved_by_the_browser(monkeypatch):
    from homeplan_agent.schemas.agent_protocol import AgentMessage

    with BrowserDialogue(0) as dialogue:
        agent = LLMHomePlanOrchestrator(MockLLMClient(), human_dialogue=dialogue)
        monkeypatch.setattr(
            agent.router,
            "run",
            lambda **kwargs: AgentMessage(
                agent_id="test_router",
                status="SUCCESS",
                task_type="unsafe_task",
                risk_level="high",
                confidence=1.0,
            ),
        )
        result = agent.run(
            "测试不安全分类",
            "homeplan_agent/data/home_scene.sample.json",
            "homeplan_agent/data/skill_library.sample.json",
            "homeplan_agent/data/safety_rules.sample.json",
        )
        assert result["status"] == "HALT_FOR_HUMAN"
        assert result["human_request"]["options"] == []
        assert load(dialogue.url + "state")["request"] is None


@pytest.mark.parametrize("decision", ["execute", "stop", "revise"])
def test_plan_review_blocks_actions_and_rechecks_edits(monkeypatch, decision):
    from homeplan_agent.runtime.embodied_executor import EmbodiedExecutor
    from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorExecutionReport
    from homeplan_agent.simulators import (
        ai2thor_scene_graph_builder,
        ai2thor_skill_executor,
    )

    graph = HomeSceneGraph(scene_id="dialogue")
    monkeypatch.setattr(
        ai2thor_scene_graph_builder,
        "AI2ThorSceneGraphBuilder",
        lambda controller: SimpleNamespace(build=lambda scene: graph),
    )
    executed = []
    edits = []

    def plan(target):
        return {
            "task_id": "review",
            "status": "SUCCESS",
            "user_command": "整理杯子",
            "task_graph": {
                "steps": [
                    {"skill": "place", "args": {"object_id": "cup", "target": "alias"}}
                ]
            },
            "validation_report": {
                "rule_validation": {
                    "success": True,
                    "bound_task_graph": {
                        "steps": [
                            {
                                "skill": "place",
                                "args": {"object_id": "cup", "target": target},
                            }
                        ]
                    },
                }
            },
        }

    def execute(result, **kwargs):
        executed.append(result["task_graph"]["steps"][0]["args"]["target"])
        return AI2ThorExecutionReport(
            task_id="review",
            scene_id="dialogue",
            status="SUCCESS",
            success=True,
            goal_success=True,
        )

    def replan(result, context, *paths):
        edits.append(context["human_feedback"])
        return plan("right_counter")

    monkeypatch.setattr(
        ai2thor_skill_executor,
        "AI2ThorSkillExecutor",
        lambda *args: SimpleNamespace(execute_plan=execute, current_graph=graph),
    )
    with BrowserDialogue(0) as dialogue:
        executor = EmbodiedExecutor(
            None,
            replan_callback=replan,
            human_dialogue=dialogue,
            require_plan_confirmation=True,
        )
        output = Queue()
        Thread(
            target=lambda: output.put(executor.run_with_recovery(plan("left_counter"))),
            daemon=True,
        ).start()
        prompt = wait_for_question(dialogue)
        assert "left_counter" in prompt["detail"]
        assert not executed
        assert send(dialogue, prompt, "choice", decision)["accepted"]
        if decision == "revise":
            note = wait_for_question(dialogue)
            assert send(dialogue, note, "text", "换到右侧台面")["accepted"]
            revised = wait_for_question(dialogue)
            assert revised["id"] != prompt["id"]
            assert "right_counter" in revised["detail"]
            assert edits == ["换到右侧台面"]
            assert not executed
            assert send(dialogue, revised, "choice", "execute")["accepted"]
        result, _ = output.get(timeout=4)
        assert (
            executed
            == {"execute": ["left_counter"], "revise": ["right_counter"], "stop": []}[
                decision
            ]
        )
        assert len(result["execution_approvals"]) == int(decision != "stop")


@pytest.mark.parametrize("valid_options", [True, False])
def test_grounding_buttons_bind_exactly_the_question_options(valid_options):
    from homeplan_agent.runtime.grounding_dialogue import ask_grounding
    from homeplan_agent.runtime.human_dialogue import HumanReply
    from homeplan_agent.schemas.llm_agent_outputs import ObjectGroundingOutput

    items = {
        id: {"object_id": id, "name": id}
        for id in ("egg_a", "egg_b", "plate_a", "plate_b")
    }
    scene = HomeSceneGraph(
        scene_id="dialogue",
        nodes=[SceneNode(node_id=id, node_type="object", name=id) for id in items],
    )
    output = ObjectGroundingOutput(
        selected_source=items["egg_a"],
        selected_target=items["plate_a"],
        alternative_sources=[items["egg_b"]],
        alternative_targets=[items["plate_b"]],
        needs_human=True,
        human_question="你想选哪一组？",
        human_options=[
            {
                "label": "冰箱旁的蛋和左盘",
                "source_object_id": "egg_a",
                "target_object_id": "plate_a",
            },
            {
                "label": "架子上的蛋和右盘",
                "source_object_id": "egg_b",
                "target_object_id": "plate_b" if valid_options else "nonexistent",
            },
        ],
    )
    prompts = []

    def ask(question, choices, detail=""):
        prompts.append((question, choices))
        key = (
            "option:2"
            if valid_options
            else ("source:egg_b" if len(prompts) == 1 else "target:plate_b")
        )
        assert key in choices
        return HumanReply("choice", key)

    resolved, _, _ = ask_grounding(
        SimpleNamespace(ask=ask), output, scene, "选蛋和盘子"
    )
    assert resolved.selected_source.object_id == "egg_b"
    assert resolved.selected_target.object_id == "plate_b"
    if valid_options:
        assert prompts == [
            (
                "你想选哪一组？",
                {"option:1": "操作对象：egg_a；目的地：plate_a",
                 "option:2": "操作对象：egg_b；目的地：plate_b"},
            )
        ]
    else:
        assert [question for question, _ in prompts] == [
            "你要操作哪个物体？",
            "物体要放到哪里？",
        ]


def test_stop_request_is_scoped_to_one_execution():
    from homeplan_agent.runtime.human_dialogue import BrowserDialogue

    with BrowserDialogue(port=0) as dialogue:
        with dialogue.execution_scope() as should_stop:
            execution_id = dialogue.state()["execution"]
            assert not dialogue.submit({"kind": "stop_execution", "id": "stale"})
            assert not should_stop()
            assert dialogue.submit({"kind": "stop_execution", "id": execution_id})
            assert should_stop()
        with dialogue.execution_scope() as should_stop:
            assert not dialogue.submit({"kind": "stop_execution", "id": execution_id})
            assert not should_stop()
